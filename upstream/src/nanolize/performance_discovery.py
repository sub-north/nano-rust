# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find where a project speaks of its own performance, and where it measures it.

A job with performance acceptance on holds a rewrite to what the project itself declares
(performance_claims). Finding that is a program's work and choosing is an agent's: this module
lists **candidates** in a repository, and the host agent reads them, and the files they point to,
and writes the claims. A candidate is one of three kinds:

- ``statement``: a line of a README or of the documentation that speaks of performance (a
  comparison of speeds, a word such as throughput or overhead, a number with a unit);
- ``benchmark``: code that measures: a file or a directory whose name says so, the configuration
  of airspeed velocity, a function named ``benchmark_*`` or ``bench_*``, a class of asv's form
  (methods ``time_*``, ``track_*``, ``mem_*``, ``peakmem_*``), a use of pytest-benchmark, timeit
  or pyperf; and in a file of another language a line written in one of the ways the table of
  idioms holds (benchmark_idioms.json, beside this file: Google Benchmark's ``BENCHMARK``,
  ``#[bench]``, ``func BenchmarkXxx(b *testing.B)``, ``bench("name", ...)`` and so on). Such a
  candidate says which idiom it is (``idiom``) and, where the line gives it, the task's name
  (``task``);
- ``automation``: a line of the project's CI or task configuration that names one of these, a
  line of its build that does (a target or a test of CMake, a script of package.json, a
  benchmark target of Cargo, a Gradle or Maven build), and the line of a shell script that
  starts one (a program, a script or a tool's task named for measuring).

Nothing of the repository is imported or executed, and Git is asked in a way that starts no
program its configuration names (performance_claims.run_git). The files are those Git tracks (in a directory
that is no Git working tree: those found below it), as the working tree has them; they are opened
as plain data, a link is not followed, and what is no regular file is not opened. Below a
directory of what is built, installed or taken from elsewhere (build, dist, vendor) nothing is
looked at, but for a file of the build that Git tracks below build/, which is read for the
build's idioms alone. A claim is held
against the commit, so where a file that gave a candidate differs from the commit the result says so. Python is parsed (``ast``) where it parses
and read as text where it does not. No other language is parsed: its files are read line by
line, and only those that hold one of an idiom's needles. No file name or place is assumed:
projects keep their benchmarks where they like.

Everything is bounded: the files looked at by name, the files read, the size of a file, the
candidates of a file and of a kind, the length of a candidate's text, and the time (asked
before a file is opened and while one is read by its lines). Whatever was
cut is said in the result (``warnings``), and ``complete`` is then false: a limit was reached, or
a file was too large or could not be read. The files are opened in an order, so that reading
stops among the many and not before the few that say the most: the documents and the
configuration, then the Python files, then the source files of the other languages (those whose
path is named for measuring, then those of and below the tests, then the rest). The order of the
result is the same on every machine: by kind, then
the documents nearest the root first (of those equally near, the ones whose path is named for
measuring), then path and line, compared character by character. Where the bound of a kind cuts,
one warning names the file the list ends in and the files it holds nothing of. What the table
of idioms gave takes the places of a kind that the others leave, so that a name, a document,
Python's forms and the task configuration are listed as they are without it, and a warning of
its own says how many of the table's candidates are not listed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import subprocess
import time
import warnings as parser_warnings
from dataclasses import dataclass
from pathlib import Path

from .performance_claims import run_git, split_lines  # Git that reads and never fetches
from .repository import TEST_DIRECTORIES, classify, is_skipped_dir

MAX_LISTED = 50_000            # files looked at by name
MAX_READ = 5_000               # files opened
MAX_FILE_BYTES = 1024 * 1024   # a larger file is not read
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SECONDS = 60.0             # after this no further file is opened
MAX_TEXT = 200                 # characters of a candidate's text, and of its task
MAX_WORD = 60                  # characters of the word that a reason quotes from a line of the build
MAX_LINE = 4000                # characters of a line that is read: a longer one is no sentence (a table of data, an image)
MAX_OF_KIND = {"statement": 150, "benchmark": 120, "automation": 40}
MAX_OF_FILE = {"statement": 20, "benchmark": 20, "automation": 15}
MAX_OF_DIRECTORY = 12          # files listed for one directory whose name says benchmark
MAX_WARNINGS = 30
KINDS = tuple(MAX_OF_KIND)

_TEXT_SUFFIXES = frozenset({".md", ".markdown", ".mdx", ".rst", ".txt", ".adoc"})
_DOCUMENT_DIRECTORIES = frozenset({"docs", "doc", "documentation"})
# Documents that record history or terms: what they say of speed is no statement about the project as it is.
_HISTORY = ("changelog", "changes", "history", "news", "release", "whatsnew")  # a file's or a directory's name starts so
_NOT_STATEMENTS = (*_HISTORY, "licen", "copying", "notice", "authors", "contributors", "code_of_conduct", "security",
                   "requirements")
_NAMES = ("benchmark", "bench", "perf", "profil", "speed", "timing")  # what a path component that measures contains
# "perf" where no other word starts with it: performance and performant measure; perform, performs and
# performed, perfect, perforate and Perforce do not.
_PERF = r"perf(?!orm(?!an)|ect|orat|orce)"
_PERF_WORD = re.compile(_PERF)
_MEASURES = "(?:bench|" + _PERF + ")"  # what {measures} stands for in a pattern of the table of idioms
_ASV = ("time_", "track_", "mem_", "peakmem_")
_FUNCTIONS = ("benchmark_", "bench_")
# What a Python file that measures holds somewhere: a file with none of these is not parsed.
_NEEDLES = (b"bench", b"timeit", b"pyperf", *(b"def " + prefix.encode() for prefix in _ASV))
# pyproject.toml and setup.cfg hold the settings of tox, hatch, pytest and others: a project's tasks stand there too.
_AUTOMATION_FILES = frozenset({"tox.ini", "makefile", "gnumakefile", "noxfile.py", "justfile", "taskfile.yml",
                               "taskfile.yaml", ".gitlab-ci.yml", ".travis.yml", "appveyor.yml", ".appveyor.yml",
                               "azure-pipelines.yml", "jenkinsfile", "bitbucket-pipelines.yml", "pyproject.toml",
                               "setup.cfg"})
_AUTOMATION = re.compile(r"(?i)bench|" + _PERF + r"|timeit|(?<![a-z0-9_])asv(?![a-z0-9_])")
_LABEL = re.compile(r"^\s*-?\s*runs-on\s*:")  # a line of a workflow that names the machine a job runs on, and no task
_COMMENT = re.compile(r"^\s*#")  # a line of the automation that is a comment: what it names is not run
BELOW = 4                      # lines below a match in which its name is looked for, where the idiom says no other number
ASK = 256                      # while a file is read by its lines the clock is asked every so many lines, and before a longer line
# A file of the build that Git tracks below a directory of this name is read for the build's idioms and for
# nothing else: some projects keep their CMake build there, and everything else below it stays unread.
_BUILD_DIRECTORY = "build"
# A string of a JSON file, with the colon that makes it a member's name, or a bracket: what tells where a member stands.
_TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"(\s*:)?|[{}\[\]]')

_NUMBER = r"(?<![\w.])\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?\s?"  # 60, 1.5, 50,000, 2e5
_MEASURED = r"(?:ns|µs|μs|us|ms|s|sec|secs|seconds?|min|mins|minutes?|h|hrs?|hours?|[kKMGT]i?B|fps|qps)"  # a time, a size, a rate
# What makes a line of a document speak of performance, in the order a reason is given.
_STATEMENTS = (
    ("compares speeds", re.compile(
        # A word in lower case always. One with a capital only where no capitalised word follows it: there
        # it is part of a name ("Faster R-CNN"), and in a sentence that starts with it ("Faster training") it is not.
        r"\b(?:fast(?:er|est)?|slower|quicker)\b|\b(?:Fast(?:er|est)?|Slower|Quicker)\b(?!\s+[A-Z])"
        r"|(?i:\bspeed-?ups?\b|\bsped up\b|\btwice as (?:fast|quick)\b"
        r"|\borders? of magnitude\b|\b\d+(?:\.\d+)?\s?(?:x|×|times)\s+(?:as fast|faster|slower|quicker|the speed)\b)")),
    ("names a measure", re.compile(
        r"(?i)\b(?:speed|throughput|latency|overhead|benchmarks?|benchmarked|benchmarking|performance|performant"
        r"|memory (?:usage|footprint|consumption)|peak memory|memory[- ]efficient"
        r"|(?:less|lower|reduced|half the|twice the) memory)\b")),
    ("gives a number with a unit", re.compile(
        _NUMBER + r"(?:ns|µs|μs|us|ms|s|sec|secs|seconds?|min|minutes?)\s?(?:/|\sper\s)\s?"
                  r"(?:it|iter|iteration|im|img|image|step|batch|sample|call|op|request|query|epoch|frame|token)s?\b"
        r"|" + _NUMBER + r"(?:it|iter|iters|iterations|img|imgs|images|frames|samples|tokens|req|requests|ops|steps"
                         r"|batches|[kMG]i?B)\s?(?:/|\sper\s)\s?(?:s|sec|second|min|minute|h|hr|hour)\b"
        r"|" + _NUMBER + r"(?:ns|µs|μs|ms|fps|FPS|qps|QPS|[MG]i?B)\b"
        # A rate of anything: 1.5M rows/s, 300 queries per second.
        r"|" + _NUMBER + r"[kKMGB]?\s?[A-Za-z][A-Za-z-]{0,14}(?:\s?/\s?(?:s|sec|second|min|minute|h|hr|hour)"
                         r"|\sper\s(?:second|sec|minute|min|hour))\b"
        # A change of a measured quantity: from 1.2s to 0.3s.
        r"|(?i:\bfrom)\s+" + _NUMBER + _MEASURED + r"\s+to\s+" + _NUMBER + _MEASURED + r"\b")),
    ("states a complexity", re.compile(r"\bO\([^()\n]{1,20}\)")),
)


def _clip(text):
    text = " ".join(text.split())
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1] + "…"


def _says_benchmark(part):
    """The word that makes a path component one that measures (_NAMES), or None. "profil" does so
    only where the component starts with it (profile_parse.py, profiling/): inside a name it is
    someone's profile (user_profile.py), and a directory of such files is no benchmark code."""
    lowered = part.lower()
    return next((name for name in _NAMES if (lowered.startswith(name) if name == "profil"
                                             else _PERF_WORD.search(lowered) if name == "perf" else name in lowered)), None)


def _speaks(line):
    """Whether ``line`` of a document or of the automation speaks of measuring: it holds a word that
    the automation is searched for, or one that a path named for measuring holds."""
    return bool(_AUTOMATION.search(line)) or any(word in line.lower() for word in ("profil", "speed", "timing"))


@dataclass(frozen=True)
class _Idiom:
    """One entry of the table of idioms (benchmark_idioms.json says what each field is)."""
    name: str
    kind: str
    needles: tuple
    beside: tuple
    pattern: re.Pattern
    task: tuple
    below: re.Pattern | None
    reach: int
    until: re.Pattern | None
    within: tuple | None
    members: tuple
    reason: str
    most: int
    runner: bool


def _table(tables):
    """The table of idioms as the finder asks it: (language by suffix, idioms by suffix, idioms by file
    name, the suffixes of result data, the names of configuration among them). A table that says
    something this module cannot read is refused with what is wrong, when the module is loaded."""
    def refuse(message):
        raise ValueError("benchmark_idioms.json: " + message)

    def words(value, what, least=1):
        if not isinstance(value, list) or len(value) < least or not all(isinstance(item, str) and item for item in value):
            refuse(what + " must be a list of words")
        return value

    languages, by_suffix, by_name, seen = {}, {}, {}, set()
    for language, suffixes in (tables.get("languages") or {}).items():
        for suffix in words(suffixes, f"the suffixes of {language}"):
            if not suffix.startswith(".") or suffix != suffix.lower() or languages.setdefault(suffix, language) != language:
                refuse(f"the suffix {suffix} of {language} must be lower case, start with a dot and be one language's")
    results = tables.get("results") or {}
    data = tuple(words(results.get("suffixes"), "the suffixes of results"))
    for entry in tables.get("idioms") or refuse("idioms must be a list of entries"):
        name, kind = entry.get("name"), entry.get("kind", "benchmark")
        unknown = set(entry) - {"name", "kind", "languages", "files", "needles", "beside", "pattern", "task", "below",
                                "reach", "until", "within", "members", "reason", "most", "runner"}
        if not isinstance(name, str) or not name or name in seen or unknown or kind not in ("benchmark", "automation"):
            refuse(f"the idiom {name!r} needs a name of its own, a kind (benchmark or automation) and no field but "
                   "those the table's text names" + (": " + ", ".join(sorted(unknown)) if unknown else ""))
        seen.add(name)
        try:
            pattern, below, until, *within = (
                None if text is None else re.compile(text.replace("{measures}", _MEASURES))
                for text in (entry["pattern"], entry.get("below"), entry.get("until"), *entry.get("within", ())))
        except (KeyError, TypeError, re.error) as error:
            refuse(f"the idiom {name} has no pattern that can be read: {error}")
        within = tuple(within) if "within" in entry else None
        task, most, reason = tuple(entry.get("task", ())), entry.get("most", 0), entry.get("reason")
        reach = entry.get("reach", BELOW)
        if (not all(isinstance(group, int) and 0 < group <= pattern.groups for group in task)
                or below is not None and "task" not in below.groupindex
                or below is None and ("reach" in entry or "until" in entry)
                or not isinstance(reach, int) or reach < 1
                or within is not None and len(within) != 2
                or not isinstance(most, int) or most < 0 or not isinstance(reason, str) or not reason
                or "{word}" in reason and "word" not in pattern.groupindex
                or not isinstance(entry.get("runner", True), bool)):
            refuse(f"the idiom {name} names a group its pattern has not, or a reason, a bound or a mark that cannot be read")
        needles, beside = (tuple(needle.encode("utf-8") for needle in words(entry.get(key, default), f"the {key} of {name}", least))
                           for key, default, least in (("needles", None, 1), ("beside", [], 0)))
        members = tuple(words(entry.get("members", []), f"the members of {name}", 0))
        idiom = _Idiom(name, kind, needles, beside, pattern, task, below, reach, until, within, members, reason, most,
                       entry.get("runner", True))
        files = entry.get("files") or {}
        if ("languages" in entry) == ("files" in entry) or set(files) - {"names", "suffixes"}:
            refuse(f"the idiom {name} stands either in the files of languages or in files named by names and suffixes")
        suffixes = list(words(files.get("suffixes", []), f"the suffixes of {name}", 0))
        for language in words(entry.get("languages", []), f"the languages of {name}", 0):
            own = [suffix for suffix, of in languages.items() if of == language]
            suffixes += own or refuse(f"the idiom {name} names the language {language}, which the table has not")
        for where, keys in ((by_suffix, suffixes), (by_name, words(files.get("names", []), f"the names of {name}", 0))):
            for key in keys:
                if key != key.lower():
                    refuse(f"the idiom {name} names {key}: names and suffixes are lower case")
                where.setdefault(key, []).append(idiom)
    return (languages, {key: tuple(found) for key, found in by_suffix.items()},
            {key: tuple(found) for key, found in by_name.items()}, data,
            frozenset(words(results.get("configuration", []), "the configuration among the results", 0)))


_LANGUAGES, _BY_SUFFIX, _BY_NAME, _RESULTS, _CONFIGURATION = _table(
    json.loads(Path(__file__).with_name("benchmark_idioms.json").read_text(encoding="utf-8")))
# The languages whose files are scripts that the automation may name: those with an idiom of the automation.
_SCRIPTS = frozenset(language for suffix, language in _LANGUAGES.items()
                     if any(idiom.kind == "automation" for idiom in _BY_SUFFIX.get(suffix, ())))


def _last(path):
    """(the file's name in lower case, its suffix): what the table of idioms is asked with."""
    name = path.rsplit("/", 1)[-1].lower()
    return name, os.path.splitext(name)[1]


def _language(path):
    """The language of the table whose source file ``path`` is by its suffix, or None."""
    return _LANGUAGES.get(_last(path)[1])


def _idioms(path):
    """The idioms of the table that may stand in the file ``path``, by its name and by its suffix."""
    name, suffix = _last(path)
    return _BY_NAME.get(name, ()) + _BY_SUFFIX.get(suffix, ())


def _build_file(path):
    """Whether ``path`` is a file of the project's build that the table names (CMakeLists.txt,
    package.json, Cargo.toml): no source file of a language."""
    name, suffix = _last(path)
    return name in _BY_NAME or suffix in _BY_SUFFIX and suffix not in _LANGUAGES


def _result(path):
    """Whether ``path`` is data by its suffix (a page, a table, a JSON file) and no configuration that is
    read: in a directory named for measuring such a file is a result, not benchmark code."""
    name, suffix = _last(path)
    return suffix in _RESULTS and name not in _CONFIGURATION


def _members(sections, data, lines):
    """What a file that parses as JSON holds in the members ``sections`` of its top object (the
    scripts of a package.json), whatever its layout: [(index of its line, what is shown of that
    line, the member as a line of its own)], in the file's order; None where the file does not
    parse as an object, and is then read by its lines. A member is a name with its command (a
    text, or the ``command`` of an object, as a task of deno.json may be); written as a line of
    its own it is ``"name": "command"``, which is what the idiom's pattern is searched in. Its
    line is the one that holds its name inside its section (the last such line where the name
    stands twice, as the last command is the one that counts), shown from the name on; where
    the name is not found there (its colon stands on the next line, or it is written with
    escapes that its text does not need) the line is the file's first and the member itself is
    shown."""
    def spelled(name):  # as a file writes a name: as it is, or with what is no ASCII escaped
        return [json.dumps(name, ensure_ascii=escaped)[1:-1] for escaped in (False, True)]

    try:
        whole = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(whole, dict):
        return None
    wanted = {spelling: name for name in sections if isinstance(whole.get(name), dict) for spelling in spelled(name)}
    places, depth, section = {}, 0, None  # (section, name as it is written) -> (index of the line, where the name starts in it)
    for index, line in enumerate(lines if wanted else ()):
        for token in _TOKEN.finditer(line):
            if token.group(1) is None:
                depth += 1 if token.group(0) in "{[" else -1
            elif token.group(2) and depth == 1:
                section = wanted.get(token.group(1))  # the member of the top object that what follows belongs to
            elif token.group(2) and depth == 2 and section is not None:
                places[section, token.group(1)] = index, token.start()  # of a name that stands twice: the last, whose command it is
    found = []
    for section in dict.fromkeys(wanted.values()):
        for name, value in whole[section].items():
            command = value.get("command") if isinstance(value, dict) else value
            member = (json.dumps(name, ensure_ascii=False) + ": "
                      + json.dumps(command if isinstance(command, str) else "", ensure_ascii=False))
            member = member.encode("utf-8", "replace").decode("utf-8")[:MAX_LINE]  # half a pair of surrogates is no text
            index, start = next((places[section, spelling] for spelling in spelled(name) if (section, spelling) in places),
                                (0, None))
            found.append((index, member if start is None else lines[index][start:start + MAX_LINE], member))
    return found


def _idiomatic(idioms, data, lines, late=None):
    """What the file with the bytes ``data`` and the ``lines`` holds of ``idioms``:
    ({kind: [(line, reason, text, idiom, task)]}, {kind: how many more candidates the file has
    that are not kept}, whether a benchmark runner's own form is among them, whether the file was
    read by its lines). An idiom is looked for only where the file holds one of its needles (and,
    where it names a second list of them, one of those too). A line gives one candidate of a
    kind, by the first idiom of the table that it matches. The task's name is the first of the
    idiom's groups that matched, or what the idiom's second pattern finds after the match on its
    line and in the lines below it: as many as the idiom reaches, and no further than a line
    that the idiom's own pattern matches (the next annotation has a name of its own) or that
    ends what the match began (the next table of a Cargo file). Where an idiom lists at most so
    many lines of a file, each reason says how many there are.

    An idiom that names members of a JSON file is searched in those members where the file
    parses (_members), each of them a candidate of its own, and in the file's lines where it
    does not. Of a kind the first candidates of the file are kept, as many as a file may list
    (MAX_OF_FILE), and the others are counted: a file of a megabyte of matching lines is held as
    a number. ``late`` says whether the time is over. It is asked every ASK lines and before a
    line longer than that, so that no pattern of the table and no file can take the reading
    past its bound by more than one line's search; when it says so, the file's lines are read
    no further, and what was found until then is given."""
    found, counts, taken, suite, read, over = {}, {}, {}, False, False, False
    for idiom in idioms:
        if over or not any(needle in data for needle in idiom.needles) \
                or idiom.beside and not any(needle in data for needle in idiom.beside):
            continue
        members = _members(idiom.members, data, lines) if idiom.members else None
        read = read or members is None
        bound = min(idiom.most or MAX_OF_FILE[idiom.kind], MAX_OF_FILE[idiom.kind])
        hits, count, inside = [], 0, idiom.within is None
        for index, line, *member in enumerate(lines) if members is None else members:
            if member:
                part = member[0]
            else:
                if len(line) > MAX_LINE:
                    continue  # counted and said by the caller
                if late is not None and (index % ASK == 0 or len(line) > ASK) and late():
                    over = True
                    break
                part = line
                if idiom.within:
                    if not inside:
                        opened = idiom.within[0].search(line)
                        if not opened:
                            continue
                        part = line[opened.end():]
                    inside = not idiom.within[1].search(part)  # of the lines after this one
            match = idiom.pattern.search(part)
            if not match or taken.get((idiom.kind, index), idiom.name) != idiom.name:
                continue
            taken[idiom.kind, index] = idiom.name
            count += 1
            if len(hits) >= bound:
                continue  # counted, and not kept
            task = next((match.group(group) for group in idiom.task if match.group(group)), "")
            if not task and idiom.below:
                named = idiom.below.search(part[match.end():])
                for later in () if named else lines[index + 1:index + 1 + idiom.reach]:
                    if len(later) > MAX_LINE:
                        continue
                    if idiom.pattern.search(later) or idiom.until and idiom.until.search(later):
                        break
                    named = idiom.below.search(later)
                    if named:
                        break
                task = named.group("task") if named else ""
            groups = match.groupdict()
            word = " ".join((groups.get("word") or groups.get("other") or "").lower().split())
            word = word if len(word) <= MAX_WORD else word[:MAX_WORD - 1] + "…"
            hits.append((index + 1, idiom.reason.replace("{word}", word), line, idiom.name, task))
        if idiom.most and count > idiom.most:
            note = f" ({idiom.most} of {count} such lines of the file are listed)"
            hits, count = [(number, reason + note, *more) for number, reason, *more in hits], idiom.most
        if hits:
            # In the order a file's candidates are listed in: by line.
            found[idiom.kind] = sorted(found.get(idiom.kind, []) + hits)[:MAX_OF_FILE[idiom.kind]]
            counts[idiom.kind] = counts.get(idiom.kind, 0) + count
            suite = suite or idiom.runner and idiom.kind == "benchmark"
    return found, {kind: counts[kind] - len(kept) for kind, kept in found.items()}, suite, read


def _document(path):
    """Where ``path`` stands among the documents statements are looked for in: 0 a README at the
    root, 1 another text at the root, 2 a README elsewhere, 3 a text below a documentation
    directory; None for any other file, for one that records history or terms, and for a file of
    the build that the table of idioms names (CMakeLists.txt)."""
    parts = path.split("/")
    name = parts[-1].lower()
    stem, suffix = name.split(".", 1)[0], os.path.splitext(name)[1]
    if stem.startswith(_NOT_STATEMENTS) or name in _BY_NAME or any(part.lower().startswith(_HISTORY) for part in parts[:-1]):
        return None  # CMakeLists.txt is a file of the build, whatever its suffix
    readme = stem.startswith("readme") and (suffix in _TEXT_SUFFIXES or "." not in name)
    if len(parts) == 1:
        return 0 if readme else 1 if suffix in _TEXT_SUFFIXES else None
    if readme:
        return 2
    return 3 if suffix in _TEXT_SUFFIXES and any(part.lower() in _DOCUMENT_DIRECTORIES for part in parts[:-1]) else None


def _automation(path):
    """Whether ``path`` is configuration of the project's CI or of its task runner."""
    parts = path.split("/")
    name = parts[-1].lower()
    workflow = len(parts) >= 3 and parts[-3] == ".github" and parts[-2] == "workflows" and name.endswith((".yml", ".yaml"))
    circle = len(parts) >= 2 and parts[-2] == ".circleci" and name.endswith((".yml", ".yaml"))
    return workflow or circle or name in _AUTOMATION_FILES


EXAMPLE = " (in a block of code or of example output)"  # the end of such a line's reason
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_CODE_DIRECTIVE = re.compile(r"^\s*\.\. (?:code|code-block|sourcecode|parsed-literal|doctest|testcode|testoutput|ipython)::")
_UNDERLINE = re.compile(r"^\s*([=\-~^\"'`#*+.:_])\1{2,}\s*$")


def _form(name):
    """How the document ``name`` marks its blocks and its headings, by its suffix: "markdown",
    "rest" (reStructuredText) or "" for a text whose name says neither (README, notes.txt), in
    which the marks of both are looked for."""
    suffix = os.path.splitext(name.lower())[1]
    return "markdown" if suffix in (".md", ".markdown", ".mdx") else "rest" if suffix == ".rst" else ""


def _fences(lines, form=""):
    """What each of the ``lines`` of a document is to the fences of Markdown: None outside them,
    "fence" for a line that opens or closes a block, True between the fences of a block of code,
    False between those of a directive that holds text of the document itself (```eval_rst,
    ```{note}).

    A fence is three or more backquotes or tildes at the start of a line, and what it opens is
    closed by a line of the same character, at least as many of them, and nothing after them.
    Backquotes with another backquote behind them on their line are a span of code within the
    line and open nothing (```pip install x```). reStructuredText (``form`` "rest") has no
    fences: a line of tildes or of backquotes underlines a heading there. In a text whose name
    says neither form, a line of tildes or of more than three backquotes is a heading's and no
    fence where it follows a line of text and is no shorter than it (an underline), or where
    the line after the next is the same and the line between them is text no longer than it
    (the line above a heading that has one above and one below). Three backquotes are a fence
    there too: a block below a line of three letters ("Use") is commoner than a heading
    underlined with them."""
    states, opened, previous = [], None, ""  # opened: the fence's character, how many of them, whether it holds code
    for index, line in enumerate(lines):
        fence, state = None if form == "rest" else _FENCE.match(line), None
        if opened is not None:
            state = opened[2]
            if fence and fence.group(1)[0] == opened[0] and len(fence.group(1)) >= opened[1] and not fence.group(2).strip():
                state, opened = "fence", None
        elif fence:
            run, word = fence.group(1), fence.group(2).strip().lower()
            between = lines[index + 1].strip() if index + 2 < len(lines) and lines[index + 2].strip() == line.strip() else ""
            headings = not form and not word and (run[0] == "~" or len(run) > 3) and (
                previous.strip() and not _UNDERLINE.match(previous) and len(previous.strip()) <= len(line.strip())
                or between and len(between) <= len(line.strip()))
            if not headings and not (run[0] == "`" and "`" in word):
                state, opened = "fence", (run[0], len(run), not (word == "eval_rst" or word.startswith("{") and "code" not in word))
        states.append(state)
        previous = line
    return states


def _examples(lines, form=""):
    """The numbers (from 1) of the ``lines`` of a document that stand in a block of code or of
    example output, where a number with a unit is what a program printed and no statement of
    the project: between the fences of Markdown (_fences; not those of a directive that holds
    text of the document itself); in a literal block of reStructuredText (after a paragraph
    that ends in "::" or a code directive, as far as the lines are indented deeper than it; a
    note or another directive of prose opens none); a line of an interpreter session (">>> ");
    and a line drawn with block characters, as a progress bar is, wherever it stands."""
    found, opened = set(), None  # opened: a literal block's indentation
    for number, (line, fenced) in enumerate(zip(lines, _fences(lines, form)), 1):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if fenced is not None:
            if fenced is True:
                found.add(number)
            continue
        if opened is not None:
            if not stripped or indent > opened:
                if stripped:
                    found.add(number)
                continue
            opened = None  # a line that is not indented deeper ends the block, and is read as any other
        if _CODE_DIRECTIVE.match(line) or stripped.endswith("::") and not stripped.startswith(".. "):
            opened = indent
        if stripped.startswith((">>> ", "... ")) or any("▀" <= character <= "▟" for character in line):
            found.add(number)
    return found


HEADED = " (under a heading on performance)"  # the end of such a line's reason
_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(\S.*)$")
# A heading whose subject is performance. Not one that only calls the project fast ("# A fast JSON library"):
# that is a title, and everything would stand under it.
_ON_PERFORMANCE = re.compile(r"(?i)\b(?:performance|benchmarks?|benchmarking|speed|latency|throughput|overhead|memory"
                             r"|timings?|efficiency)\b")


def _headed(lines, form="", examples=frozenset()):
    """The numbers (from 1) of the ``lines`` of a document that stand under a heading that speaks
    of performance ("## Performance", "Benchmarks" underlined), or under a heading below such a
    one: there the document says what it has to say about its speed. A heading is a line of
    Markdown that starts with # (by its number of signs; reStructuredText has none such: there
    it is a line of text) or a line that the next line underlines: in Markdown with = or -
    (the first and the second level), in reStructuredText and in a text whose name says neither
    form with any character that underlines there (by the order in which the characters first
    appear), where the underline is as long as the line above it or has four characters at
    least. No heading is looked for on a fence, between the fences of a block of code, or on a
    line of ``examples`` (_examples: a comment of a shell block is no heading)."""
    found, open_, levels, previous = set(), [], {}, ""
    for number, (line, fenced) in enumerate(zip(lines, _fences(lines, form)), 1):
        if fenced == "fence":
            previous = ""  # a fence is no heading and underlines none
            continue
        heading = None
        if fenced is None and number not in examples:
            signs, under = None if form == "rest" else _HEADING.match(line), _UNDERLINE.match(line)
            if signs:
                heading = len(signs.group(1)), signs.group(2)
            elif under and previous.strip() and not _UNDERLINE.match(previous):
                if form != "markdown":
                    if len(line.strip()) >= min(4, len(previous.strip())):  # shorter, it is text in reStructuredText too
                        heading = levels.setdefault(under.group(1), 100 + len(levels)), previous
                elif under.group(1) in "=-":
                    heading = "=-".index(under.group(1)) + 1, previous
        if heading:
            while open_ and open_[-1][0] >= heading[0]:
                open_.pop()
            open_.append((heading[0], bool(_ON_PERFORMANCE.search(heading[1])) or bool(open_ and open_[-1][1])))
        elif open_ and open_[-1][1]:
            found.add(number)
        previous = "" if fenced is not None or number in examples else line  # a line of code is no heading's text
    return found


def _statements(text, name=""):
    """(line, reason, text) for each line of the document ``name`` that speaks of performance.
    The reason of a line that stands in a block of code or of example output (_examples) ends
    in EXAMPLE, that of another line under a heading on performance (_headed) in HEADED: where
    a file's list is cut, the lines under such headings are kept first and those of examples
    last. The name says which marks the document uses (_form)."""
    lines = split_lines(text)
    found, examples, headed = [], None, None
    for number, line in enumerate(lines, 1):
        if len(line) > MAX_LINE:
            continue  # counted and said by the caller (_long)
        for reason, pattern in _STATEMENTS:
            match = pattern.search(line)
            if match:
                if examples is None:
                    examples = _examples(lines, _form(name))
                    headed = _headed(lines, _form(name), examples)
                found.append((number, reason + ": " + _clip(match.group(0))
                              + (EXAMPLE if number in examples else HEADED if number in headed else ""), _clip(line)))
                break
    return found


_EXAMPLE_DIRECTORIES = frozenset({"examples", "example", "demo", "demos", "samples", "sample", "tutorials", "tutorial"})
_SUITES = ("uses pytest-benchmark",)  # how the reason starts of what only a benchmark runner's suite holds
_PATHS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")  # what may spell a path or a module in a line


def _test_file(path):
    """Whether ``path`` is a file of tests or lies below a directory of tests: what a benchmark
    candidate's place is asked for (_sits) and what a document may name (_spellings)."""
    return classify(path) == "test" or path.rsplit("/", 1)[-1].lower().startswith("tests_")


def _spellings(path):
    """What a line of a document or of the project's automation holds when it names the file
    ``path``: its path, its path as a module (tests.benchmark_list), or the path of a directory
    above it whose own name says benchmark (tests/prof/perf: who runs that directory runs the
    file)."""
    parts = path.split("/")
    return [path, *([".".join(parts)[:-3]] if path.endswith(".py") and len(parts) > 1 else []),
            *("/".join(parts[:depth + 1]) for depth in range(len(parts) - 1) if _says_benchmark(parts[depth]))]


def _named(word, directory, existing):
    """The path that ``word`` of a document in ``directory`` names. It is read from the document's
    own directory where that gives a file or a directory of the repository (``existing``): a
    sub-project's README that says "see tests/benchmarks/" speaks of its own tree, not of the
    root's. Only where it gives none is the word read from the root, as a command of the root's
    documents and of the automation is. A dotted name is read as a module in both places
    (tests.bench_list)."""
    if directory:
        own = directory + "/" + word
        if own in existing:
            return own
        module = directory + "/" + word.replace(".", "/") + ".py"
        if "/" not in word and "." in word and module in existing:
            return module
    return word


def _sits(path, suite=False, named=None):
    """What a benchmark candidate's reason says of where its file sits, so that who reads the list
    need not work it out. Code that a benchmark runner or a command of the project runs in order
    to measure is the project's benchmark code wherever it lies; a timing helper inside an
    ordinary test, and the timing statements of an example, are not.

    - " (in an example)": below a directory of examples, or a file named example* or demo*;
    - " (in a test file)": a file of tests, or one below a directory of tests, that nothing
      shows to be more than that;
    - " (named in <file>)": such a file that a document or the project's automation names in
      a line that speaks of measuring (``named``: the first such document, else the first such
      file of the automation; _spellings; a path is read from the document's own directory
      first, _named): who reads there sees what runs it, and what for;
    - "": everything else, and of the files of or below the tests: one that only a benchmark
      runner's suite holds (``suite``: pytest-benchmark's fixture or marker; asv's forms in a
      file no test runner collects), and one that is no test file by its name and is named for
      measuring, or lies in a directory below the tests that is (tests/benchmark_list.py,
      tests/benchmarks/bench_json.py).

    A directory named for measuring with no directory of tests on the path says what is below
    it: benchmarks/test_bench.py is no test file (pytest-benchmark collects files so named),
    and benchmarks/examples/large.py is no example."""
    parts = path.lower().split("/")
    directories, collected = parts[:-1], classify(parts[-1]) == "test" or parts[-1].startswith("tests_")
    tests = next((index for index, part in enumerate(directories) if part in TEST_DIRECTORIES), None)
    if tests is None:
        for part in directories:  # the outermost directory that says what is below it
            if _says_benchmark(part):
                return ""
            if part in _EXAMPLE_DIRECTORIES:
                return " (in an example)"
        if parts[-1].startswith(("example", "demo")):
            return " (in an example)"
        if not collected:
            return ""
    if named:
        return f" (named in {named})"
    below = parts[tests + 1:] if tests is not None else []  # the directories below the tests, and the file
    if suite or not collected and any(_says_benchmark(part) for part in below):
        return ""
    return " (in a test file)"


def _parameters(node):
    arguments = node.args
    return [item.arg for item in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]


def _dotted(node):
    """The dotted name ``node`` spells (pytest.mark.benchmark), or ""."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _measured(tree, named):
    """(line, reason, text, idiom, task) for what a parsed Python module holds that measures.
    ``named``: the file's path says benchmark, so its module-level functions of asv's form count
    too (elsewhere ``time_zone`` is an ordinary function). The task is the function's name; a
    class of asv's form holds several and names none."""
    found, imported = [], set()

    def visit(body, owner):
        for node in body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                           else [node.module or ""])
                for module in modules:
                    top = module.split(".")[0]
                    if top in ("timeit", "pyperf", "pyperformance", "pytest_benchmark") and top not in imported:
                        imported.add(top)
                        found.append((node.lineno, "uses " + top.replace("_", "-"), "import " + module,
                                      top.replace("_", "-"), ""))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = owner + node.name
                marked = any("mark.benchmark" in _dotted(item.func if isinstance(item, ast.Call) else item)
                             for item in node.decorator_list)
                if node.name.startswith(_FUNCTIONS):
                    found.append((node.lineno, "a function named " + node.name.split("_")[0] + "_*", name,
                                  "function-name", name))
                elif marked or node.name.startswith("test") and "benchmark" in _parameters(node):
                    found.append((node.lineno, "uses pytest-benchmark (its fixture or its marker)", name,
                                  "pytest-benchmark", name))
                elif named and not owner and node.name.startswith(_ASV):
                    found.append((node.lineno, "a function of asv's form in a benchmark file", name, "asv", name))
                visit(node.body, name + ".")
            elif isinstance(node, ast.ClassDef):
                methods = [item.name for item in node.body
                           if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith(_ASV)]
                if methods:
                    found.append((node.lineno, "a class of asv's form (time_*, track_*, mem_*, peakmem_*)",
                                  owner + node.name + ": " + ", ".join(methods), "asv", ""))
                visit(node.body, owner + node.name + ".")
            else:
                # An import or a definition under an if, a try or a with is one of the module all the same.
                for field in ("body", "orelse", "finalbody", "handlers"):
                    inner = getattr(node, field, None)
                    if isinstance(inner, list):
                        visit([item for item in inner if isinstance(item, ast.AST)], owner)

    visit(tree.body, "")
    return found


_DEFINED = re.compile(r"^\s*(?:async\s+)?def\s+(bench(?:mark)?_\w+)\s*\(")
_IMPORTED = re.compile(r"^\s*(?:import|from)\s+(timeit|pyperf|pyperformance|pytest_benchmark)\b")


def _measured_text(text):
    """What _measured finds, as far as lines alone say it: for a Python file that does not parse."""
    found, imported = [], set()
    for number, line in enumerate(split_lines(text), 1):
        if len(line) > MAX_LINE:
            continue
        defined, used = _DEFINED.match(line), _IMPORTED.match(line)
        if defined:
            found.append((number, "a function named " + defined.group(1).split("_")[0] + "_* (the file does not parse)",
                          defined.group(1), "function-name", defined.group(1)))
        elif used and used.group(1) not in imported:
            imported.add(used.group(1))
            found.append((number, "uses " + used.group(1).replace("_", "-") + " (the file does not parse)", _clip(line),
                          used.group(1).replace("_", "-"), ""))
    return found


def _listed(root, started, warn):
    """The files to look at and the commit they are of: those Git tracks where ``root`` is in a Git
    working tree, else those below it. (names, commit, unnamed, tracked): the paths relative to
    ``root`` in forward slashes, sorted character by character; the commit or None; how many
    files were left out because their names are no UTF-8; whether the names are Git's. A name is
    read as UTF-8 whatever this machine's locale says, so the list is the same everywhere.

    Where Git does not say what it tracks, ``warn`` is told why, and the result is not complete:

    - Git tracks no file below the directory (it is untracked or ignored in the repository
      around it, or nothing was added yet): nothing is looked at, and an empty list would
      otherwise read as "the project declares nothing";
    - a repository stands at the directory or above it and Git could not be asked (it refuses a
      repository of another owner; the repository is damaged), or the directory lies inside a
      Git directory: the files below it are walked, tracked or not.

    A directory with no repository at or above it is walked without a word (the commit is None).
    A walk ends after MAX_LISTED files or MAX_SECONDS, and says which it was; a directory that
    cannot be listed is counted and said."""
    def text(names):
        found, unnamed = set(), 0
        for name in names:
            try:
                found.add(name.decode("utf-8"))
            except UnicodeDecodeError:
                unnamed += 1  # it names nothing a claim could quote
        return sorted(found), unnamed

    try:
        inside = run_git(root, "rev-parse", "--is-inside-work-tree", timeout=20)
        if inside.returncode == 0 and inside.stdout.strip() == b"true":
            listed = run_git(root, "ls-files", "-z", "--cached", timeout=60)
            if listed.returncode:
                raise ValueError("Cannot list the files Git tracks")
            head = run_git(root, "rev-parse", "--verify", "--quiet", "HEAD", timeout=20)
            names, unnamed = text(name for name in listed.stdout.split(b"\0") if name)
            if not names and not unnamed:
                warn("Git tracks no file below this directory (it is untracked or ignored in the repository around "
                     "it, or nothing was added yet): nothing was looked at")
            return names, head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else None, unnamed, True
    except subprocess.TimeoutExpired:
        raise ValueError("Git did not list the tracked files in time") from None
    if inside.returncode == 0:
        warn("Git says that this directory is no working tree (it lies inside a Git directory): the files below "
             "it were looked at as plain files")
    elif any(os.path.lexists(directory / ".git") for directory in (root, *root.parents)):
        warn("A Git repository stands here and Git could not be asked which files it tracks (it refused the "
             "repository, or could not read it): the files below the directory were looked at instead, tracked or not")
    names, top, unlisted = [], os.fsencode(root), []
    for directory, directories, files in os.walk(top, followlinks=False, onerror=unlisted.append):
        directories[:] = sorted(name for name in directories
                                if not is_skipped_dir(os.fsdecode(name)) and not os.path.islink(os.path.join(directory, name)))
        for name in sorted(files):
            names.append(os.path.relpath(os.path.join(directory, name), top).replace(os.sep.encode(), b"/"))
        if len(names) > MAX_LISTED:
            # Said here, where the walk stops: a name that is dropped afterwards must not hide the stop.
            warn(f"The directory was not walked to its end: it holds more than {MAX_LISTED} files")
            del names[MAX_LISTED:]
            break
        if time.monotonic() - started > MAX_SECONDS:
            warn(f"The directory was not walked to its end: {MAX_SECONDS:g} seconds had passed")
            break
    if unlisted:
        warn(f"{len(unlisted)} " + ("directory" if len(unlisted) == 1 else "directories") + " could not be listed")
    found, unnamed = text(names)
    return found, None, unnamed, False


def _read(root, path):
    """The bytes of the regular file ``path`` of the repository at ``root`` (its real path, as
    bytes), or the word that says why it is not read: ``link`` (the file, or a directory on the
    way to it, is a link: nothing is followed), ``other`` (no regular file, or gone), ``large``."""
    parts = path.encode("utf-8").split(b"/")
    if any(part in (b"", b".", b"..") for part in parts):
        return "other"  # no path below the root: never opened, whoever lists it
    full = os.path.join(root, *parts)
    try:
        facts = os.lstat(full)
        # The directory as it really is against the one the path spells below the real root, step for step
        # and not normalised: a step that is a link, or that leaves the root, makes the two differ.
        if stat.S_ISLNK(facts.st_mode) or os.path.realpath(os.path.dirname(full)) != os.path.join(root, *parts[:-1]):
            return "link"
        if not stat.S_ISREG(facts.st_mode):
            return "other"
        if facts.st_size > MAX_FILE_BYTES:
            return "large"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(full, flags), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return "other"
            data = stream.read(MAX_FILE_BYTES + 1)
    except OSError:
        return "other"
    return "large" if len(data) > MAX_FILE_BYTES else data


def _blob_ids(data):
    """The ids Git gives ``data`` as a file's content, under either of its object formats, as it is
    and with CRLF line ends read as LF (a checkout may convert them): what a commit holds of the
    file is one of them exactly when the file is as committed."""
    return {hashlib.new(kind, b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()
            for content in {data, data.replace(b"\r\n", b"\n")} for kind in ("sha1", "sha256")}


def _uncommitted(root, commit, digests):
    """Which files of ``digests`` (path -> _blob_ids of what was read) ``commit`` does not hold
    with that content: changed since, or added and not committed. None when Git does not say.

    The comparison is made here, from what was read and the ids Git lists for the commit. Git
    is not asked to compare the working tree itself: that would run the filters the
    repository's own configuration names for its files."""
    names, held = sorted(digests), {}
    try:
        for start in range(0, len(names), 100):
            # The names as UTF-8 bytes, as Git has them: not through this machine's locale.
            listed = run_git(root, "--literal-pathspecs", "ls-tree", "-z", commit, "--",
                             *(name.encode("utf-8") for name in names[start:start + 100]), timeout=30)
            if listed.returncode:
                return None
            for entry in listed.stdout.split(b"\0"):
                facts, _, name = entry.partition(b"\t")
                if len(facts.split()) == 3 and facts.split()[1] == b"blob":
                    held[name.decode("utf-8", "replace")] = facts.split()[2].decode("ascii", "replace")
    except subprocess.TimeoutExpired:
        return None
    return [name for name in names if held.get(name) not in digests[name]]


def _destination(output, root):
    """Where the whole result is written when a caller names a file for it: a new .json file
    outside the repository that is read, or under a .nanolize directory of it, as a plan's file
    is. The repository is more than the reviewed directory where that lies below a repository's
    top: its whole working tree and its Git directory, so that the file is neither a new file of
    the repository nor one among Git's own. Asked before anything of the repository's files is
    read, and with the place tried, so that a place that will not do leaves nothing done."""
    destination = Path(output).expanduser().absolute()
    if destination.suffix.lower() != ".json":
        raise ValueError("The output must be a new .json file")
    if destination.exists() or destination.is_symlink():
        raise ValueError("The output already exists; choose a new path")
    resolved, closed, top = destination.resolve(), [root], root
    for question in ("--show-toplevel", "--absolute-git-dir", "--git-common-dir"):
        try:
            answer = run_git(root, "rev-parse", question, timeout=20)
        except subprocess.TimeoutExpired:
            continue
        if answer.returncode == 0 and answer.stdout.strip():
            place = (root / os.fsdecode(answer.stdout.strip())).resolve()  # the common directory may be relative
            closed.append(place)
            top = place if question == "--show-toplevel" else top
    if any(resolved.is_relative_to(place) for place in closed) and not any(
            resolved.is_relative_to(place / ".nanolize") for place in (root, top)):
        raise ValueError("Write the candidates outside the repository that is read (its working tree and its Git "
                         "directory), or inside its .nanolize directory")
    above = destination.parent
    while not above.exists() and not above.is_symlink() and above != above.parent:
        above = above.parent  # the directories that are still to be made stand below this one
    if not above.is_dir() or not os.access(above, os.W_OK | os.X_OK):
        raise ValueError("The output cannot be written there: its directory cannot be made or written")
    return destination


def discover_performance_claims(path, output=None):
    """List the candidates for a project's performance claims in the repository at ``path``.

    {"schema_version": 1, "operation": "performance_claim_candidates", "root", "git_head",
     "candidates": [{"kind": "statement" | "benchmark" | "automation", "file", "line", "reason", "text",
                     "idiom", "task"}],
     "summary": {"files", "files_read", "files_read_by_language", "statement", "benchmark", "automation"},
     "complete", "warnings"}

    ``file`` is relative to the root (a directory ends in "/"), ``line`` starts at 1 (a file or a
    directory named for what it does has line 1), ``reason`` says in a few words why it matched,
    and ``text`` is the line, or the name of the function or class (of a script of a package
    file: its line from the script's name on). ``idiom`` is there where the
    file's content gave the candidate and not its name alone: the way of writing that was found
    (the name of an entry of the table of idioms; for Python "asv", "pytest-benchmark", "timeit",
    "pyperf", "pyperformance" or "function-name"). ``task`` is there where the line names what is
    timed (a function, a registered name, a target, a script). ``files_read_by_language`` counts
    the opened files that are source of a language of the table ({"python": 12, "cpp": 240}).
    A candidate is a place to read, not a claim: the claims are written by who reads them
    (performance_claims). Nothing of the repository is imported or executed.

    ``output`` names a new .json file (_destination). The whole result is then written there and
    what is returned leaves the candidates out: it holds ``output_path`` and ``left_out``
    (["candidates"]) in their place. The list of a large project is tens of kilobytes, more
    than a host that limits a tool's answer takes. Without ``output`` nothing is written."""
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Repository path must be a directory")
    destination = None if output is None else _destination(output, root)
    started, warnings, complete = time.monotonic(), [], True
    real_root = os.fsencode(os.path.realpath(root))

    def warn(message):
        nonlocal complete
        complete = False
        if len(warnings) < MAX_WARNINGS:
            warnings.append(message)

    names, head, unnamed, tracked = _listed(root, started, warn)
    if unnamed:
        warn(f"{unnamed} " + ("file was" if unnamed == 1 else "files were") + " not looked at: the name is no UTF-8")
    usable, outside, built = [], 0, set()
    for name in names:
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            # Git's index is a file of the repository, and one made by hand can list "../README.md". Such a
            # name is no path below this directory, and nothing is opened for it.
            outside += 1
            continue
        if ".git" in parts or any(ord(character) < 32 or ord(character) == 127 for character in name):
            continue
        skipped = {part for part in parts[:-1] if is_skipped_dir(part)}
        if skipped:
            # Below a directory of what was built, installed or taken from elsewhere nothing is looked at, but
            # for a file of the build that Git tracks below build/: it is read for the build's idioms alone.
            if skipped != {_BUILD_DIRECTORY} or not _build_file(name):
                continue
            built.add(name)
        usable.append(name)
    if outside:
        warn(f"{outside} " + ("name that Git lists is" if outside == 1 else "names that Git lists are")
             + " no path below this directory (a step of it is empty, . or ..): not looked at")
    if len(usable) > MAX_LISTED:
        warn(f"{len(usable)} files: only the first {MAX_LISTED} by path were looked at")
        usable = usable[:MAX_LISTED]

    found = {kind: {} for kind in KINDS}  # kind -> file -> [(line, reason, text)]
    # What the table of idioms gave, apart: kind -> file -> (its first candidates, how many more it has). Under
    # the bound of a kind it takes the places that the others leave.
    idiomatic = {kind: {} for kind in KINDS}
    skipped = {"link": 0, "large": 0, "other": 0}
    large = []  # the source files of other languages that are larger than MAX_FILE_BYTES: named, they are new to the list
    long = {}  # file -> its lines that are longer than MAX_LINE, which are not read
    digests = {}  # file whose content gave a candidate -> the ids Git would give that content (_blob_ids)
    # What a document or the automation may name of the files of and below the tests (_spellings), which of it
    # one does name in a line that speaks of measuring (the document nearest the root, else the first file of
    # the automation), and the files a benchmark runner's own forms show to be its suite: what _sits says of a
    # benchmark candidate's file.
    watched = {spelling for name in usable if _test_file(name) for spelling in _spellings(name)}
    cited, suites = {}, set()
    existing = set(usable) if watched else set()  # the files and the directories: what a document's own tree holds (_named)
    for name in usable if watched else ():
        while "/" in name:
            name = name.rpartition("/")[0]
            if name in existing:
                break
            existing.add(name)
    # The scripts of the repository (shell scripts) by their paths and by their names, and for each that a
    # file of the automation names in any line, the first such file: what the reason of its candidates says.
    scripts = {name for name in usable if _language(name) in _SCRIPTS}
    named_scripts, ran = {}, {}
    for name in scripts:
        named_scripts.setdefault(name.rsplit("/", 1)[-1], []).append(name)
    opened = total = 0
    stopped = None
    read_by = {}  # language -> the opened files that are its source

    def late():
        """Whether the time is over: asked before a file is opened and while one is read by its lines
        (_idiomatic), and said once at the end."""
        nonlocal stopped
        if stopped is None and time.monotonic() - started > MAX_SECONDS:
            stopped = f"{MAX_SECONDS:g} seconds had passed"
        return stopped is not None

    def content(name, source=False):
        """The file's bytes, or None when it is not read (counted, and said once at the end; a source file of
        another language (``source``) that is too large is named there)."""
        nonlocal opened, total, stopped
        if stopped is None:
            if opened >= MAX_READ:
                stopped = f"{MAX_READ} files were read"
            elif total >= MAX_TOTAL_BYTES:
                stopped = f"{MAX_TOTAL_BYTES} bytes were read"
        if stopped is not None or late():
            return None
        data = _read(real_root, name)
        if isinstance(data, str):
            if data == "large" and source:
                large.append(name)
            else:
                skipped[data] += 1
            return None
        opened, total = opened + 1, total + len(data)
        language = _language(name)
        if language:
            read_by[language] = read_by.get(language, 0) + 1
        return None if b"\0" in data[:8192] else data  # no text

    # Named for what they do: a file whose own name says benchmark, and the files of a directory whose name does.
    # In such a directory a file of data (a page, a table, a JSON file that is no configuration) is a result
    # and no benchmark code: it is not listed for its own name, and the directory's line counts it apart.
    directories = {}
    for name in usable:
        if name in built:
            continue  # read for the build's idioms, and no file of the project by its name
        parts = name.split("/")
        # The outermost directory that says so stands for what is below it.
        depth = next((depth for depth, part in enumerate(parts[:-1]) if _says_benchmark(part)), None)
        result = depth is not None and _result(name)
        word = _says_benchmark(parts[-1])
        if word and not result:
            found["benchmark"].setdefault(name, []).append((1, "its name says " + word, name))
        if depth is not None:
            directories.setdefault("/".join(parts[:depth + 1]) + "/", (_says_benchmark(parts[depth]), [], []))[
                2 if result else 1].append(name)
    def count(items):
        return f"{len(items)} " + ("file" if len(items) == 1 else "files")

    for directory, (word, files, results) in sorted(directories.items()):
        kinds = ", ".join(sorted({_last(item)[1] for item in results}))
        shown = ", ".join(item[len(directory):] for item in (files or results)[:MAX_OF_DIRECTORY])
        found["benchmark"].setdefault(directory, []).append(
            (1, f"a directory whose name says {word}: "
                + (count(files) + (f", and {count(results)} of data (results or inputs) that is no code ({kinds})"
                                   if results else "")
                   if files else f"it holds data (results or inputs) and no code ({count(results)}: {kinds})"),
             shown + (", ..." if len(files or results) > MAX_OF_DIRECTORY else "")))

    def look(name, rank=None, automated=False, configured=False, idioms=(), source=False):
        data = content(name, source)
        if data is None:
            return
        text = data.decode("utf-8", "replace")
        by_lines = rank is not None or automated  # read line by line: a line too long for that is said
        if by_lines and watched:
            for line in split_lines(text):
                # A line that speaks of measuring: one that runs the tests names a test file too.
                if len(line) <= MAX_LINE and _speaks(line):
                    for word in _PATHS.findall(line):
                        word = _named(word.rstrip("./"), name.rpartition("/")[0], existing)
                        if word in watched:
                            cited[word] = min(cited.get(word, (2,)), (0, rank, name) if rank is not None else (1, 0, name))
        if automated and scripts:
            for line in split_lines(text):
                # A script that the automation runs, whatever the line says else. Its path is read from the
                # root, or is the end of the path of one script alone (a step that runs in a directory). A
                # comment runs nothing.
                for word in _PATHS.findall(line) if len(line) <= MAX_LINE and not _COMMENT.match(line) else ():
                    word = word.rstrip("./")
                    if _language(word) in _SCRIPTS:
                        ends = [word] if word in scripts else [
                            script for script in named_scripts.get(word.rsplit("/", 1)[-1], ())
                            if script.endswith("/" + word)]
                        if len(ends) == 1:
                            ran.setdefault(ends[0], name)
        if rank is not None:
            lines = _statements(text, name)
            if lines:
                found["statement"][name] = lines
        if configured:
            place = re.search(r'"benchmark_dir"\s*:\s*"([^"\n]{0,300})"', text)
            found["benchmark"].setdefault(name, []).append(
                (1, "the configuration of airspeed velocity (asv)",
                 "benchmark_dir: " + place.group(1) if place else name, "asv", ""))
        measured, written = [], {}
        if name.endswith(".py") and any(needle in data for needle in _NEEDLES):
            named = any(_says_benchmark(part) for part in name.split("/"))
            try:
                with parser_warnings.catch_warnings():
                    parser_warnings.simplefilter("ignore")  # the file's own, about its escapes: not this tool's to tell
                    tree = ast.parse(data)
                measured = _measured(tree, named)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                measured, by_lines = _measured_text(text), True
            if measured:
                found["benchmark"].setdefault(name, []).extend(measured)
                collected = _test_file(name.rsplit("/", 1)[-1])
                if any(reason.startswith(_SUITES) or not collected and "of asv's form" in reason for _, reason, *_ in measured):
                    suites.add(name)
        elif idioms:
            # Another language's source, or a file of the build: the ways of writing that the table holds.
            written, more, suite, read = _idiomatic(idioms, data, split_lines(text), late)
            for kind, lines in written.items():
                idiomatic[kind][name] = lines, more[kind]
            by_lines = by_lines or read
            if suite:
                suites.add(name)
        if automated:
            lines = [(number, "the project's automation names " + _AUTOMATION.search(line).group(0).lower(), line)
                     for number, line in enumerate(split_lines(text), 1)
                     if len(line) <= MAX_LINE and _AUTOMATION.search(line) and not _LABEL.match(line)]
            if lines:
                found["automation"].setdefault(name, []).extend(lines)
        if by_lines:
            unread = sum(len(line) > MAX_LINE for line in split_lines(text))
            if unread:
                long[name] = unread
        if head and (configured or measured or written or any(name in found[kind] for kind in ("statement", "automation"))):
            digests[name] = _blob_ids(data)

    # The documents and the configuration first, nearest the root first (the files of the build that the table
    # names among them), then the Python files, then the source files of the other languages: where reading
    # has to stop, it stops among the many files and not before the few that say the most.
    roles = {name: (_document(name), _automation(name), name.rsplit("/", 1)[-1] == "asv.conf.json") for name in usable}
    first = sorted((name for name, role in roles.items() if role != (None, False, False) or _build_file(name)),
                   key=lambda name: (3 if roles[name][0] is None else roles[name][0], name))
    for name in first:
        look(name, *roles[name], _idioms(name) if _build_file(name) else ())
    for name in usable:
        if name.endswith(".py") and roles[name] == (None, False, False):
            look(name)
    # Of the other languages: the files whose path is named for measuring and the scripts that the automation
    # names, then those of and below the tests, then the rest.
    others = [name for name in usable if roles[name] == (None, False, False) and not name.endswith(".py")
              and _language(name) and not _build_file(name)]
    for name in sorted(others, key=lambda name: (
            0 if name in ran or any(_says_benchmark(part) for part in name.split("/")) else 1 if _test_file(name) else 2,
            name)):
        look(name, idioms=_idioms(name), source=True)

    if stopped is not None:
        warn("Not every file was read: reading stopped after " + stopped)
    # What is read is the working tree; what a claim is held against is the commit.
    if tracked and head is None and usable:
        warn("The repository has no commit yet: what is listed is the working tree's, and a claim is held against a "
             "commit")
    elif digests:
        changed = _uncommitted(root, head, digests)
        if changed is None:
            warn("The files that gave candidates could not be compared with the commit " + head[:12])
        elif changed:
            warn(f"{len(changed)} " + ("file that gave candidates differs" if len(changed) == 1
                                       else "files that gave candidates differ")
                 + f" from the commit {head[:12]} (changed or added, and not committed): " + ", ".join(changed[:5])
                 + (f" and {len(changed) - 5} more" if len(changed) > 5 else "")
                 + ". What is listed of them is the working tree's, and a claim is held against the commit")
    for word, sentence in (("large", f"larger than {MAX_FILE_BYTES} bytes"),
                           ("other", "no regular files, or could not be read")):
        if skipped[word]:
            warn(f"{skipped[word]} " + ("file was" if skipped[word] == 1 else "files were") + " not read: " + sentence)
    if large:
        warn(f"{len(large)} " + ("source file of another language was" if len(large) == 1
                                 else "source files of other languages were")
             + f" not read: larger than {MAX_FILE_BYTES} bytes: " + ", ".join(sorted(large)[:5])
             + (f" and {len(large) - 5} more" if len(large) > 5 else ""))
    if long:
        # One warning, however many files: a warning for each would push the others out of those that are kept.
        names = sorted(long)
        warn(f"{len(long)} " + ("file holds" if len(long) == 1 else "files hold") + f" lines longer than {MAX_LINE} "
             "characters, which were not read: "
             + ", ".join(f"{name} ({long[name]} " + ("line" if long[name] == 1 else "lines") + ")" for name in names[:5])
             + (f" and {len(long) - 5} more" if len(long) > 5 else ""))
    if skipped["link"] and len(warnings) < MAX_WARNINGS:
        # By design, and no gap: what a link leads to inside the repository is read at its own place.
        warnings.append(f"{skipped['link']} " + ("link was" if skipped["link"] == 1 else "links were")
                        + " not followed")

    candidates, summary = [], {"files": len(usable), "files_read": opened,
                               "files_read_by_language": dict(sorted(read_by.items()))}
    for kind in KINDS:
        def order(name):
            # Statements: the documents nearest the root first and, of those equally near, the ones whose path is
            # named for measuring (docs/performance.rst): where the kind's bound cuts, it cuts after them. Then by
            # path, character by character.
            if kind != "statement":
                return 0, 0, name
            return _document(name) or 0, 0 if any(_says_benchmark(part) for part in name.split("/")) else 1, name

        def first(item):
            # Where a file's list is cut: first what stands under its headings on performance, then its other
            # sentences of prose, last the lines of its blocks of code and example output (a README's progress lines).
            return 2 if item[1].endswith(EXAMPLE) else 0 if item[1].endswith(HEADED) else 1, item

        # What the table of idioms gave takes the places of the kind that the others leave: what a name, a
        # document, Python's forms and the task configuration gave is listed as it is without the table.
        spare = max(0, MAX_OF_KIND[kind] - sum(min(len(lines), MAX_OF_FILE[kind]) for lines in found[kind].values()))
        # beyond: (file, its candidates, those of them listed) from where the kind's bound falls; behind: the same
        # of what the table gave, from where its places end.
        listed, beyond, behind = [], [], []
        for name in sorted({*found[kind], *idiomatic[kind]}, key=order):
            lines = kept = sorted(found[kind].get(name, ()))
            table, rest = idiomatic[kind].get(name, ([], 0))  # its first candidates, how many more it has
            room, cut = MAX_OF_KIND[kind] - len(listed), False  # cut: by the bound of the kind, which is said once, below
            if len(lines) > min(MAX_OF_FILE[kind], room):
                kept = sorted(sorted(lines, key=first)[:min(MAX_OF_FILE[kind], room)])  # in the file's order
                if room < min(len(lines), MAX_OF_FILE[kind]):
                    beyond.append((name, len(lines), len(kept)))
                    cut = True
            places = min(len(table), MAX_OF_FILE[kind] - len(kept))  # the file's bound holds for both together
            if spare < places:
                behind.append((name, len(table) + rest, spare))
                places, cut = spare, True
            spare -= places
            if not cut and len(kept) + places < len(lines) + len(table) + rest:
                warn(f"{name}: {len(kept) + places} of {len(lines) + len(table) + rest} {kind} candidates are listed"
                     + (": those left out stand in blocks of code or of example output"
                        if not table and all(item[1].endswith(EXAMPLE) for item in lines if item not in kept) else ""))
            lines = sorted(kept + table[:places])
            sits = ""
            if kind == "benchmark" and not name.endswith("/"):
                by = min((cited[spelling] for spelling in _spellings(name) if spelling in cited), default=None)
                sits = _sits(name, name in suites, by and by[-1])
            elif kind == "automation" and name in ran:
                sits = f" (named in {ran[name]})"  # a script that the automation runs
            for line, reason, text, *more in lines:
                # What the file's content gave says its idiom, and its task where the line names one.
                listed.append({"kind": kind, "file": name, "line": line, "reason": reason + sits, "text": _clip(text),
                               **{key: _clip(value) for key, value in zip(("idiom", "task"), more) if value}})
        if beyond:
            # The bound of the kind: which file the list ends in and which files it holds nothing of, so that who
            # reads the list knows what to read for themselves.
            (name, held, shown), others = beyond[0], beyond[1:] if beyond[0][2] else beyond
            names = ", ".join(f"{file}: {count}" for file, count, _ in others[:5]) + (
                f" and {len(others) - 5} more" if len(others) > 5 else "")
            files = "1 file" if len(others) == 1 else f"{len(others)} files"
            warn(f"At most {MAX_OF_KIND[kind]} {kind} candidates are listed: the list "
                 + (f"ends in {name}, with {shown} of its {held}" + (f", and holds nothing of the {files} after it ({names})"
                                                                     if others else "")
                    if shown else f"holds nothing of {files} ({names})"))
        if behind:
            # The same of what the table gave, with how many of its candidates are not listed.
            (name, held, shown), others = behind[0], behind[1:] if behind[0][2] else behind
            names = ", ".join(f"{file}: {number}" for file, number, _ in others[:5]) + (
                f" and {len(others) - 5} more" if len(others) > 5 else "")
            warn(f"At most {MAX_OF_KIND[kind]} {kind} candidates are listed, and those that the table of idioms gave "
                 "(other languages, the build, shell scripts) take the places that the others leave: "
                 f"{sum(number - some for _, number, some in behind)} of them, of {count(behind)}, are not listed"
                 + (f": the list of them ends in {name}, with {shown} of its {held}"
                    + (f", and holds nothing of the {count(others)} after it ({names})" if others else "")
                    if shown else f" ({names})"))
        candidates += listed
        summary[kind] = len(listed)
    result = {"schema_version": 1, "operation": "performance_claim_candidates", "root": str(root), "git_head": head,
              "candidates": candidates, "summary": summary, "complete": complete, "warnings": warnings}
    if destination is None:
        return result
    from .verification import _write_json
    try:
        _write_json(destination, result)
    except ValueError:
        raise ValueError("The output already exists; choose a new path") from None
    return {**{key: value for key, value in result.items() if key != "candidates"},
            "output_path": str(destination), "left_out": ["candidates"]}
