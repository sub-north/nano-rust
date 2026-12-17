# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a project declares about its own performance: the claims a job holds it to.

A job with performance acceptance on measures what the project itself reports or measures, and
nothing else (performance, scope "declared"). That is a list of **claims** in the owner's
``performance`` setting. A claim is one of two things: a statement of the project's README or
documentation about its performance, or a task its own benchmark code measures. Each carries where
it stands (file, line, the quoted words), so that it can be checked and shown.

    {"id": "claim-1", "source": {"file": "README.md", "line": 21, "quote": "It trains much faster"},
     "kind": "statement" | "benchmark", "measures": "one sentence: what work is measured",
     "run": "how the project itself runs it" (optional), "capability": "<id of a capability of the plan>",
     "device": "cpu" | "gpu", "claimed_gpus": 8 (optional),
     "command": "<id of a command claim of the manifest>" (optional)}

The capability is where the claim's benchmark belongs: the leaf that owns the code of the
operation that is timed. Every claim has one **way** of being measured (``ways``, performance.WAYS),
which a review says claim by claim before a job is submitted:

- ``command``: the claim names a command claim of the manifest (performance_commands), the project's
  own benchmark command. That command measures it: no designer is asked, and the claim ends as the
  command's numbers do, whatever language its capability is written in;
- ``designed``: its capability is a selected leaf that a benchmark file can be written for, in
  the leaf's own language (leaf_test_design.performance_targets): a test designer writes it;
- ``none``, with the reason: a claim on any other capability of the plan (a branch that only
  groups leaves, a leaf the selection leaves out or keeps as the original's, a leaf without
  source of its own or of a language no benchmark is designed for) is kept and reported as not
  measured; it is not moved to another leaf.

A claim is one workload of the project, not one place that times it: the same operation in a
README sentence, a benchmark task, an example and a test, or with other sizes and parameters, is
one claim, and a setting holds no more claims than the benchmarks a job accepts
(performance.normalize).

Who does what: a program finds the candidates, the host agent decides which of them are claims,
and the owner sees the list on the selection page before a job starts. An agent reads a project's
documents differently each time, so the list is never kept in a session alone.

This module is the claim's shape (``listed``: the list as a job's configuration keeps it), its
check against what is reviewed (``require``: the file of the reviewed commit holds the quoted
words, the plan has the capability) and what the selection page says of the list
(``review_notes``). The candidates are found by performance_discovery. Nothing here imports or
runs anything of the repository: a file is read as the bytes Git keeps of it.
"""
from __future__ import annotations

import bisect
import re
import subprocess

from .repository import run_git as repository_git

KINDS = ("statement", "benchmark")
DEVICES = ("cpu", "gpu")
MAX_CLAIMS = 200          # claims in one setting: as many as the most timed benchmarks a job may accept
MAX_ID = 40               # characters of a claim's id
MAX_QUOTE = 500           # characters of a claim's quoted words
MIN_QUOTE = 10            # letters and digits a quote holds at least: a few words, which say something
MIN_LINE_QUOTE = 2        # ... unless it is all the words of its line ("2x faster.", "3x", a row of a table, a def line)
MAX_MEASURES = 300        # characters of the sentence that says what is measured
MAX_RUN = 500             # characters of how the project runs it
MAX_FILE = 1000           # characters of a source's path
MAX_LINE = 10_000_000     # a source's line
MAX_CAPABILITY = 100      # characters of a capability's id
MAX_GPUS = 100_000        # GPUs a project's statement may name
MAX_SOURCE_BYTES = 2 * 1024 * 1024  # a file a claim quotes is read up to this size
LINE_TOLERANCE = 5        # lines between a source's line and where its quote starts in the file
MAX_REFUSALS = 10         # faults of a list that one refusal says
MAX_NAMED = 30            # capabilities of the plan a refusal names
FIELDS = ("id", "source", "kind", "measures", "run", "capability", "device", "claimed_gpus", "command")
_REQUIRED = ("id", "source", "kind", "measures", "capability", "device")
_ID_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")
_SHAPE = "{" + ", ".join(FIELDS) + "}"


def _written(text):
    """Whether ``text`` can be written down: no control character, and nothing that is no UTF-8
    (half of a surrogate pair, which a JSON text can spell and no file can hold)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return not any(ord(character) < 32 or ord(character) == 127 for character in text)


def run_git(root, *arguments, timeout=60):
    """Git on ``root``, to read what the repository holds, with nothing fetched and no transport
    allowed (repository.run_git with ``fetches`` false, which says why). The finder and the claim
    check read repositories they did not make and run nothing of them: both call Git through
    this. An object that is missing is what it is: Git fails, and the caller refuses or warns as
    for any other failure. Output stays bytes."""
    return repository_git(root, *arguments, timeout=timeout, fetches=False)


def _letters(text):
    return sum(character.isalnum() for character in text)


def _one_line(value):
    """``value`` with every run of whitespace as one space and none at its ends, or None for what is
    no text or cannot be written down (_written)."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text if _written(text) else None


def _inside(path):
    """Whether ``path`` is written as a file inside a repository: relative, in forward slashes,
    with no step that leaves it or stands in place, and no control character."""
    return (isinstance(path, str) and 0 < len(path) <= MAX_FILE and not path.startswith(("/", "~"))
            and "\\" not in path and all(part not in ("", ".", "..") for part in path.split("/"))
            and _written(path))


def _whole(value, least, most):
    return type(value) is int and least <= value <= most


def _claim(value, label):
    """One claim, checked field by field and written as a configuration keeps it: the fields in
    their order, the texts on one line, an optional field that is not given (absent, null, or a
    ``run`` that is empty) left out."""
    def refuse(problem):
        raise ValueError(f"performance claim {label}: {problem}")

    if not isinstance(value, dict):
        refuse("a claim is an object " + _SHAPE)
    unknown = sorted(str(key) for key in value if key not in FIELDS)
    if unknown:
        refuse("unknown " + ("field " if len(unknown) == 1 else "fields ") + ", ".join(unknown)
               + " (a claim is " + _SHAPE + ")")
    missing = [name for name in _REQUIRED if name not in value]
    if missing:
        refuse("it has no " + ", ".join(missing))
    source = value["source"]
    if not isinstance(source, dict) or set(source) != {"file", "line", "quote"}:
        refuse("source is {file, line, quote}")
    if not _inside(source["file"]):
        refuse("source.file must be the path of a file inside the repository, relative to its root")
    if not _whole(source["line"], 1, MAX_LINE):
        refuse(f"source.line must be an integer from 1 to {MAX_LINE}")
    quote = _one_line(source["quote"])
    if not quote or len(quote) > MAX_QUOTE:
        refuse(f"source.quote must be 1 to {MAX_QUOTE} characters of the file")
    if _letters(quote) < MIN_LINE_QUOTE:
        # A mark or a letter stands in every file and shows nothing on the page. (A quote of fewer than MIN_QUOTE
        # letters has to be all the words of its line, which is seen where the file is read: require.)
        refuse(f"source.quote must hold at least {MIN_LINE_QUOTE} letters or digits, and {MIN_QUOTE} unless it is "
               "all the words of its line: take in the words before or after it, also over the end of the line")
    if value["kind"] not in KINDS:
        refuse('kind must be "statement" or "benchmark"')
    measures = _one_line(value["measures"])
    if not measures or len(measures) > MAX_MEASURES:
        refuse(f"measures must be one sentence of 1 to {MAX_MEASURES} characters")
    run = None
    if value.get("run") is not None:
        run = _one_line(value["run"])
        if run is None or len(run) > MAX_RUN:
            refuse(f"run must be a text of at most {MAX_RUN} characters, or left out")
        run = run or None  # an empty text says nothing: as left out
    capability = value["capability"]
    if not isinstance(capability, str) or not 0 < len(capability) <= MAX_CAPABILITY or not _written(capability):
        refuse("capability must be the id of a capability of the plan")
    if value["device"] not in DEVICES:
        refuse('device must be "cpu" or "gpu"')
    gpus = value.get("claimed_gpus")
    if gpus is not None and not _whole(gpus, 1, MAX_GPUS):
        refuse(f"claimed_gpus must be an integer from 1 to {MAX_GPUS}, or left out")
    command = value.get("command")
    if command is not None and not _id(command):
        refuse("command must be the id of a command claim of the manifest (its performance_commands), or left out")
    return {"id": value["id"], "source": {"file": source["file"], "line": source["line"], "quote": quote},
            "kind": value["kind"], "measures": measures, **({} if run is None else {"run": run}),
            "capability": capability, "device": value["device"],
            **({} if gpus is None else {"claimed_gpus": gpus}), **({} if command is None else {"command": command})}


def _id(value):
    return (isinstance(value, str) and 0 < len(value) <= MAX_ID and value[0] != "-"
            and set(value) <= _ID_CHARACTERS)


def listed(value):
    """The ``claims`` of an owner's performance setting, checked: a list of at most MAX_CLAIMS
    claims, every field by its type and bound, no field a claim does not have, the ids unique.
    A claim that is refused is named by its id, or by its place in the list (#1 is the first)
    while it has no valid one. What comes back is a new list, as a job's configuration keeps it.
    Whether the repository holds what a claim quotes is another question (``require``)."""
    if not isinstance(value, (list, tuple)) or len(value) > MAX_CLAIMS:
        raise ValueError(f"performance claims must be a list of at most {MAX_CLAIMS} claims")
    found, seen = [], set()
    for number, item in enumerate(value, 1):
        label = "#" + str(number)
        if isinstance(item, dict) and "id" in item:
            if not _id(item["id"]):
                raise ValueError(f"performance claim {label}: id must be 1 to {MAX_ID} of the characters a-z, 0-9 and -, "
                                 "and not start with -")
            label = item["id"]
            if label in seen:
                raise ValueError(f"performance claim {label}: the id is used twice in the list")
            seen.add(label)
        found.append(_claim(item, label))
    return found


# A link of Markdown, [words](target) or [words][name], is read as its words, which may run over the end of
# a line; so is one of reStructuredText, `words <target>`_. Any other bracket is part of what is written
# (results[0], a citation [1]). Each part is bounded and has one way to match, so a file made to be slow to
# read is not.
_LINKS = re.compile(r"\[([^\[\]]{0,300})\](?:\([^)\n]{0,300}\)|\[[^\]\n]{0,100}\])")
_REST_TARGETS = re.compile(r" ?<[^<>\n]{0,300}>`__?")
# A star, an underscore or a backquote that marks an emphasis stands at the edge of a word. One between
# two letters or digits (3*10, snake_case) is part of what is written: taking it out would join two
# tokens into one the file does not hold. The letters and digits of ASCII, as for the edge of a quote
# (_ascii_word): a script that is written without spaces puts its marks between two of its characters,
# and there they are marks.
_MARKS = re.compile(r"(?<![0-9A-Za-z])[*`_]|[*`_](?![0-9A-Za-z])")
# What stands before the words of an item of a numbered list: its number is a mark, as a bullet is.
_NUMBERED = re.compile(r"[^0-9A-Za-z]*\d{1,4}[.)] [^0-9A-Za-z]*")


def _prose(text):
    """A file's ``text`` without what marks a link or an emphasis in Markdown and reStructuredText:
    a link's target and its brackets, the stars, underscores and backquotes at the edges of words. A quote is also
    looked for in this form of the file, because a person quotes "It trains much faster" where the
    file says "It [trains much faster](https://...)". Only the file is read so: a quote is taken
    as it was given, so nothing written in the place of a link's target passes for the file's
    words. No line break is removed, so a line stays its line."""
    return _MARKS.sub("", _REST_TARGETS.sub("", _LINKS.sub(r"\1", text)))


def split_lines(text):
    """The lines of ``text``, as the finder numbers them and a claim's line is read: a line ends
    at a line feed (one before it that is a carriage return is whitespace at the line's end). A
    file that has no line feed and has carriage returns ends its lines with those, as files of
    an older Mac do: read otherwise it would be one line, and every claim on it at line 1."""
    return text.split("\n") if "\n" in text or "\r" not in text else text.split("\r")


def _index(text):
    """``text`` as it is searched for a quote: its words joined by one space (``joined``), where
    each word starts in that (``offsets``) and the line (from 1) each word is on (``lines``)."""
    words, offsets, lines, length = [], [], [], 0
    for number, line in enumerate(split_lines(text), 1):
        for word in line.split():
            words.append(word)
            offsets.append(length)
            lines.append(number)
            length += len(word) + 1
    return {"joined": " ".join(words), "offsets": offsets, "lines": lines}


def _letters_before(index):
    """For each place of the searched text, how many letters and digits stand before it: made once
    for a text, when a short quote is looked for in it."""
    if "letters" not in index:
        counted, total = [0], 0
        for character in index["joined"]:
            total += character.isalnum()
            counted.append(total)
        index["letters"] = counted
    return index["letters"]


def _places(index, quote, inside=False):
    """Each place ``quote`` stands at in a searched text (``index``: _index), as (where it starts
    in the joined words, the line it starts on). A place inside a word is none: a letter or digit
    of the file that touches one of the quote at either end ("aster" in "faster") makes other
    words than the quoted ones. (ASCII: a script that is written without spaces has no such
    edge.) ``inside``: those places instead, which are none: for a refusal that says so."""
    joined, offsets, lines = index["joined"], index["offsets"], index["lines"]
    at = joined.find(quote) if quote else -1
    while at >= 0:
        end = at + len(quote)
        if inside == bool(at > 0 and _ascii_word(joined[at - 1]) and _ascii_word(quote[0])
                          or end < len(joined) and _ascii_word(joined[end]) and _ascii_word(quote[-1])):
            yield at, lines[bisect.bisect_right(offsets, at) - 1]
        at = joined.find(quote, at + 1)


def _starts(index, quote, line):
    """Where ``quote`` starts in a text (``index``: _index), every run of whitespace read as one
    space, so that a quote may run over the end of a wrapped line: (whether one of the places is
    within LINE_TOLERANCE lines of ``line``, the first few lines it starts at)."""
    near, found = False, []
    for _, start in _places(index, quote):
        near = near or abs(start - line) <= LINE_TOLERANCE
        if len(found) < 6 and start not in found:
            found.append(start)
    return near, found


def _whole_line(index, quote, line):
    """Whether at one of its places within LINE_TOLERANCE lines of ``line`` the quote leaves out
    no letter or digit of the line it starts on and of the line it ends on: what stands before
    and after it there is a list's mark or number, a table's bar, a heading's sign. It may so be
    one line, or a few whole lines (a short heading, its underline and the line below)."""
    joined, offsets, lines = index["joined"], index["offsets"], index["lines"]
    for at, start in _places(index, quote):
        if abs(start - line) > LINE_TOLERANCE:
            continue
        end = at + len(quote)
        opens = offsets[bisect.bisect_left(lines, start)]
        after = bisect.bisect_right(lines, lines[bisect.bisect_right(offsets, end - 1) - 1])  # the first word after its last line
        closes = offsets[after] - 1 if after < len(offsets) else len(joined)
        letters = _letters_before(index)
        if (letters[at] == letters[opens] or _NUMBERED.fullmatch(joined, opens, at)) and letters[closes] == letters[end]:
            return True
    return False


def _ascii_word(character):
    return character.isascii() and character.isalnum()


def _blob(root, commit, path):
    """The bytes ``commit`` holds of the regular file ``path``, or the sentence that says why it
    has none to read: no such file, a directory or a link, a file larger than MAX_SOURCE_BYTES, a
    file whose content this clone does not hold (Git fetches nothing here: run_git).
    Read from Git's objects, never from the working tree: a link is not followed anywhere.

    ``path`` is relative to ``root``, the reviewed directory, as every other path of a review is
    and as the finder gives it. Where the project is a directory of a larger repository that is
    not the repository's top: Git is asked in ``root`` and without --full-tree, so it lists what
    the commit holds below that directory, by names relative to it. A file of the repository
    outside the reviewed directory is no file of the review."""
    try:
        return _committed(root, commit, path)
    except subprocess.TimeoutExpired:
        # A refusal with its words, as every other failure of Git here: not an exception of the process.
        raise RuntimeError("Git did not read the reviewed commit in time for a performance claim") from None


def _committed(root, commit, path):
    # The path as UTF-8 bytes, as Git has it: not through this machine's locale.
    entries = run_git(root, "--literal-pathspecs", "ls-tree", "-l", "-z", commit, "--", path.encode("utf-8"))
    if entries.returncode:
        raise RuntimeError("Git could not list the reviewed commit")
    for entry in entries.stdout.split(b"\0"):
        facts, _, name = entry.partition(b"\t")
        if name.decode("utf-8", "surrogateescape") != path or len(facts.split()) != 4:
            continue
        mode, kind, object_id, size = (part.decode("ascii", "replace") for part in facts.split())
        if kind != "blob" or mode not in ("100644", "100755"):
            return "is no regular file of the reviewed commit (a directory, a link or a submodule)"
        if not size.isdigit():
            # Git lists the file and has no size for it: the object is not in this repository. A partial clone
            # (--filter=blob:none) holds the files of the commit it checked out and not those of another.
            return ("is a file whose content this clone does not hold for the reviewed commit (a partial clone "
                    "lacks it), and nothing is fetched for a claim: fetch the commit's files, or review a commit "
                    "whose files are here")
        if int(size) > MAX_SOURCE_BYTES:
            return f"is larger than {MAX_SOURCE_BYTES} bytes, which is more than is read for a quote"
        read = run_git(root, "cat-file", "blob", object_id)
        if read.returncode:
            raise RuntimeError("Git could not read a file of the reviewed commit")
        return read.stdout
    return "is no file of the reviewed commit (a claim's path is relative to the reviewed directory)"


def require(root, commit, capabilities, claims, commands=()):
    """Refuse (ValueError) the ``claims`` (as ``listed`` returns them) that do not hold in what
    is reviewed, each fault on a line of its own with the claim's id and what is wrong, so that
    one answer says all there is to correct (at most MAX_REFUSALS of them, and how many more):

    - its capability is none of ``capabilities`` (the ids of the plan's capabilities, of which
      the refusal names MAX_NAMED). No more is asked of it here: whether it is a selected leaf
      that a benchmark can be written for is decided for the selection that is submitted, and a
      claim on any other capability is reported as not measured, with the reason (``ways``);
    - it names a ``command`` that is none of ``commands`` (the ids of the manifest's command
      claims, performance_commands.declared): a claim is measured by a command the manifest
      declares, and by no other;
    - its source is no regular file of ``commit``, or one too large to read;
    - the file does not hold the quoted words. Both are read with every run of whitespace as
      one space, so a quote may run over the wrap of a paragraph. The words are looked for as
      the file has them and, where that finds none near the line, in the file without what
      marks a link or an emphasis (``_prose``): a quote may leave those marks out, all of them,
      and is itself taken as it was given;
    - the file holds the quote's characters only inside longer words: a quote stands where whole
      words are;
    - the quote does not start within LINE_TOLERANCE lines of the source's line: an agent names
      the line of the sentence or of its paragraph;
    - its quote holds fewer than MIN_QUOTE letters or digits and is not all the words of its
      line there (it leaves out a letter or digit of the line it starts or ends on). "2x
      faster.", an item of a list, a row of a table and a ``def`` line are short and say what
      they say; a few letters out of a longer line stand in many places.

    Nothing is dropped in silence and nothing is corrected: the list is the owner's."""
    capabilities, files, problems, declared = set(capabilities), {}, [], set(commands)
    for claim in claims:
        def refuse(problem):
            problems.append(f"performance claim {claim['id']}: {problem}")

        if claim["capability"] not in capabilities:
            known = sorted(capabilities)
            refuse("capability " + repr(claim["capability"]) + " is no capability of the plan"
                   + (" (its capabilities: " + ", ".join(known[:MAX_NAMED])
                      + (f" and {len(known) - MAX_NAMED} more" if len(known) > MAX_NAMED else "") + ")" if known else ""))
        if "command" in claim and claim["command"] not in declared:
            refuse("command " + repr(claim["command"]) + " is no command claim of the manifest"
                   + (" (its performance_commands: " + ", ".join(sorted(declared)[:MAX_NAMED]) + ")" if declared
                      else " (it declares no performance_commands)"))
        source = claim["source"]
        name, shown = source["file"], repr(source["file"])[:200]
        if name not in files:
            read = _blob(root, commit, name)
            if not isinstance(read, str):  # a sentence says why there is nothing to read
                text = read.decode("utf-8", "replace")
                read = (_index(text), _index(_prose(text)))
            files[name] = read
        if isinstance(files[name], str):
            refuse("source.file " + shown + " " + files[name])
            continue
        as_written, plain = files[name]
        quote, line = source["quote"], source["line"]
        # A quote of a few letters has to be all the words of its line, in either form of the file.
        short = _letters(quote) < MIN_QUOTE
        near, starts = _starts(as_written, quote, line)
        whole = short and near and _whole_line(as_written, quote, line)
        if not near or short and not whole:
            # In the file without the marks of a link or an emphasis; the quote as it was given.
            also, more = _starts(plain, quote, line)
            near, starts = near or also, sorted({*starts, *more})
            whole = whole or short and also and _whole_line(plain, quote, line)
        if not starts:
            within = next((start for form in (as_written, plain) for _, start in _places(form, quote, inside=True)), None)
            if within is not None:
                refuse(f"source.quote starts or ends inside a word of {shown} (line {within}): quote whole words")
            else:
                refuse("source.file " + shown + " does not hold source.quote: the words are not in the file. Quote "
                       "the file's own characters; only what marks an emphasis (stars, backquotes, an underscore "
                       "at the edge of a word) or a link (its brackets and its target) may be left out, all of it "
                       "or none, and runs of whitespace count as one space")
        elif not near:
            refuse("source.quote starts at line " + ", ".join(str(start) for start in starts[:5])
                   + (" and elsewhere" if len(starts) > 5 else "") + " of " + shown
                   + f", not within {LINE_TOLERANCE} lines of source.line {source['line']}")
        elif short and not whole:
            refuse(f"source.quote holds fewer than {MIN_QUOTE} letters or digits and is not all the words of its "
                   "line: take in the words before or after it, also over the end of the line")
    if problems:
        more = len(problems) - MAX_REFUSALS
        raise ValueError("\n".join(problems[:MAX_REFUSALS])
                         + (f"\nand {more} more " + ("fault" if more == 1 else "faults") + " of the claims" if more > 0 else ""))


# What a page that lists claims says of itself, in the place of the public view's sentence on what a
# preview contains (review_notes' caller puts it there): the claims quote the project's documents.
PAGE_CONTAINS = ("This public preview contains capability labels, relative file mappings, summary results and the "
                 "project's performance claims: the words each quotes from the project's documents, the names of "
                 "those files and how the project itself runs what it measures.")
# ... and in the place of the sentence after it, on what a preview omits: a claim quotes a line of a document or
# of the project's benchmark code, and shows the project's command for it.
PAGE_OMITS = ("Source contents other than the lines the claims quote, local paths, the checks' commands and captured "
              "output are omitted.")


def labels(plan):
    """The label of each capability of ``plan`` by its id: how a page names a claim's capability."""
    return {node["id"]: node.get("label") for node in plan["capabilities"]}


# What a language of the table (languages.py) is called in a sentence.
_LANGUAGES = {"python": "Python", "node": "JavaScript or TypeScript", "cpp": "C or C++", "rust": "Rust", "go": "Go"}
# Why a claim is not measured, as the plan alone shows it before a job is submitted: the reasons
# leaf_test_design.claim_targets gives, each in one sentence for the owner and the host agent.
_WHY = {
    "capability_not_selected": "its capability is not in this selection, so nothing of the claim's work is in the edition",
    # (said by _kept_said with what it rests on; this is the sentence of a row that names no source)
    "kept_as_original": "the job keeps its capability's code as the original's, and nothing shows that this code "
                        "reaches code an author writes, so no rewrite can have made it slower",
    "no_exclusive_source": "its capability alone owns no source file of a language the job knows, so nothing could "
                           "show that a benchmark measures it",
    "language_without_designed_benchmark": "no benchmark is designed for the language of its capability's own source",
    "no_build_shell": "its capability's source has to be built and the manifest names nothing to build that language "
                      "with (build_shells)",
    "no_own_compile_unit": "of its own source its capability has only headers, which nothing compiles alone",
    "no_node_test_runner": "its capability's source is JavaScript or TypeScript, whose benchmark runs under vitest or "
                           "Jest, and this job's designed tests of it run under neither (no retained check and no "
                           "test_template starts one of the two)",
    "capability_groups_others": "its capability only groups other capabilities: name the leaf whose code does the "
                                "timed work",
    "capability_questioned": "the capability it names is not one its own source file belongs to or imports, and "
                             "that file reaches code an author writes: name the capability whose code does the "
                             "timed work",
    "internal_capability": "its capability is internal and reached only through others: name the capability the "
                           "work enters through",
    "exempted": "the owner exempted its capability from having a test, and a benchmark is validated as a test is",
    "no_gpu_available": "it runs on a GPU and none can be had where the job's checks run",
}
# What follows the reason, by its class (performance.reason_class): what the job will say of the claim and what
# its owner can still do before Submit.
_THEN = {
    "not_applicable": "Not applicable: the result lists it with this reason, and that is no gap.",
    "cannot_measure": "The result lists it as not measured with this reason, which is no gap. To have it measured, "
                      "declare the project's own benchmark command (the manifest's performance_commands) and name it "
                      "in the claim's \"command\".",
    "not_measured": "It should be measured: where no criterion of the job passes or fails, the job ends with the gap "
                    "performance_not_measured. Correct it before Submit, or name a command claim in the claim's "
                    "\"command\".",
}


# What says of a kept capability that its code reaches nothing an author writes (leaf_test_design.REACH_SOURCES),
# in a sentence.
_SHOWN = {"imports": "the plan's import table", "index": "the structure index"}
_ROW_NAMED = 5  # capabilities a sentence of a row names, with the number of the others


def _names(names):
    return ", ".join(names[:_ROW_NAMED]) + (" and %d more" % (len(names) - _ROW_NAMED) if len(names) > _ROW_NAMED else "")


def _kept_said(reach):
    """Why a claim on a capability the job keeps whole is not applicable, with what that rests on (``reach``:
    leaf_test_design.kept_reach's row of the capability, which is apart)."""
    return ("the job keeps its capability's code as the original's; the manifest declares no dependency of it on "
            "code an author writes, and " + " and ".join(_SHOWN[name] for name in reach["shown"]) + " "
            + ("shows" if len(reach["shown"]) == 1 else "show") + " none, so no rewrite can have made it slower")


def _kept_asked(reach):
    """What a row says of a capability the job keeps whole and that is asked as any other leaf (``reach``: its
    row of leaf_test_design.kept_reach, which is not apart)."""
    return (" The job keeps its capability's code as the original's, which does not excuse the claim: "
            + ("that code reaches code an author writes (" + _names(reach["reaches"]) + ")." if reach["reaches"] else
               "nothing shows what that code reaches (the manifest declares no dependency of it, and neither the "
               "plan's import table nor the structure index can say of its source)."))


def _own_language(plan, leaf):
    """Of a leaf whose benchmark a Python designer writes: None where Python holds the most of the source it alone
    owns, else {"main": the language that does, "python_files", "files", "below_floor": whether Python is less
    than a tenth of it (languages.PYTHON_FLOOR)}. Such a leaf is Python's because the manifest names no build
    shell for the other language (leaf_test_validity.leaf_languages)."""
    from . import languages
    from .leaf_test_validity import own_sources, source_sizes
    files = [name for name in own_sources(plan).get(leaf, ()) if languages.of_path(name) is not None]
    parts = languages.shares(files, source_sizes(plan, files))
    main = max(parts, key=parts.get) if parts else None
    if main in (None, languages.PYTHON):
        return None
    return {"main": main, "python_files": sum(languages.of_path(name) == languages.PYTHON for name in files),
            "files": len(files), "below_floor": parts.get(languages.PYTHON, 0) < languages.PYTHON_FLOOR}


def ways(plan, policy, claims, gpus=True):
    """How a job of ``plan``'s selection will measure each of ``claims`` (as ``listed`` returns them),
    in their order: the claim's ``id`` and ``capability``, its ``way`` (performance.WAYS) and one
    sentence that says it (``said``).

    - "command": the claim names a command claim of the manifest (``command``), which measures it;
    - "designed": a test designer writes its benchmark file, in the ``language`` of the source
      its capability alone owns (a name of languages.py). Where that is Python although most of
      the capability's own source is of another language (the manifest names no build shell for
      it), the row says so (``own_source``: _own_language), and the sentence with it;
    - "none": the plan alone shows that it gets no benchmark, with the ``reason`` (a code of
      performance.NOT_MEASURED) and the reason's ``reason_class`` (performance.REASON_CLASSES).
      A reason that excuses the claim rests on the capability its owner named: ``capability_checked``
      says whether the plan could hold that against the claim's own source file (false: it is the
      owner's word). ``capability_questioned`` is the answer where the source disagrees, with the
      capabilities it reaches (``points_at``).

    A row of a claim whose capability the job keeps whole as the original's also says what is known
    of what that code reaches (``kept``: leaf_test_design.kept_reach), and its sentence says what
    the answer rests on, no more: ``kept_as_original`` only where the plan shows that nothing an
    author writes is reached.

    The answer is leaf_test_design.claim_targets' for the same plan, policy and claims: what the
    job's freeze step will decide for this selection, said before the job is submitted (a
    review's receipt and page, and a submission's answer). ``policy``: the job's leaf test policy
    (None or {} for none); ``gpus``: whether a GPU can be had, which only a running job knows: a
    review says True."""
    from . import performance
    from .leaf_test_design import claim_targets, kept_reach
    found = claim_targets(plan, policy or {}, claims, gpus)
    unmeasured, reach = found[2], kept_reach(plan)
    rows = []
    for claim in claims:
        row = {"id": claim["id"], "capability": claim["capability"]}
        kept = reach.get(claim["capability"])
        if claim["id"] in found.commanded:
            row.update(way=performance.WAYS[1], command=found.commanded[claim["id"]],
                       said="the command claim " + found.commanded[claim["id"]] + " measures it: that command's "
                            "numbers are its criteria, and no benchmark is designed for it.")
        elif claim["id"] in unmeasured:
            reason = unmeasured[claim["id"]]
            kind = performance.reason_class(reason)
            why = _kept_said(kept) if reason == "kept_as_original" and kept and kept["apart"] else \
                _WHY.get(reason, "its capability can carry no benchmark")
            row.update(way=performance.WAYS[2], reason=reason, reason_class=kind,
                       said="not measured (" + reason + "): " + why + ". " + _THEN[kind])
            if reason == "capability_questioned":
                row["points_at"] = list(found.questioned[claim["id"]])
                row["said"] += " Its source reaches: " + _names(row["points_at"]) + "."
            elif kind != performance.REASON_CLASSES[2]:
                row["capability_checked"] = claim["id"] not in found.unchecked
                # Said in the sentence where the excuse is the capability's place in the job (not in the edition,
                # kept): a reason of the capability's language is of a capability the claim's work is in.
                if not row["capability_checked"] and kind == performance.REASON_CLASSES[0]:
                    row["said"] += (" Which capability its work enters is the owner's word: its source is no file "
                                    "of a capability of the plan and imports none, so nothing shows it.")
            if kept is not None and reason != "kept_as_original":
                row["said"] += _kept_asked(kept)
        else:
            language = found.languages[claim["capability"]]
            own = _own_language(plan, claim["capability"]) if language == "python" else None
            row.update(way=performance.WAYS[0], language=language)
            if own is None:
                row["said"] = ("a test designer writes its benchmark in " + _LANGUAGES.get(language, language)
                               + ", the language of the source its capability alone owns")
            else:
                row["own_source"] = own
                row["said"] = ("a test designer writes its benchmark in Python: its capability owns Python source (%d of "
                               "its %d own source files), while most of its own source is %s, for which the manifest "
                               "names no build shell (build_shells). To have the %s code measured, name the project's "
                               "own benchmark command in the claim's \"command\", or declare the build shell"
                               % (own["python_files"], own["files"], _LANGUAGES.get(own["main"], own["main"]),
                                  _LANGUAGES.get(own["main"], own["main"])))
            row["said"] += (", and it is measured with one GPU where the job's checks can get one."
                            if claim.get("device") == "gpu" else ".")
            if kept is not None:
                row["said"] += _kept_asked(kept)
        if kept is not None:
            row["kept"] = {"apart": kept["apart"], "reaches": kept["reaches"][:_ROW_NAMED], "shown": list(kept["shown"])}
        rows.append(row)
    return rows


def differing(before, after):
    """Where two answers of ``ways`` for one list of claims differ in how a claim is measured: [{"id",
    "before": {"way", and "reason" or "command" or "language"}, "after": the same}], in the order of
    ``after``. ``before``: what a review's receipt said for the selection it opened with; ``after``: what
    the submission planned."""
    def brief(row):
        return {key: row[key] for key in ("way", "reason", "command", "language") if key in row}
    earlier = {row["id"]: brief(row) for row in before or ()}
    return [{"id": row["id"], "before": earlier[row["id"]], "after": brief(row)} for row in after or ()
            if row["id"] in earlier and earlier[row["id"]] != brief(row)]


def differing_said(changed, total):
    """One sentence for ``differing``'s answer (``total``: how many claims the project declares)."""
    def word(brief):
        more = brief.get("reason") or brief.get("command") or brief.get("language")
        return brief["way"] + (" (" + more + ")" if more else "")
    return ("The selection that was submitted is not the one the review's receipt spoke of, and %d of the project's %d "
            "performance claims %s measured another way than the receipt said: " % (
                len(changed), total, "is" if len(changed) == 1 else "are")
            + "; ".join(item["id"] + ": " + word(item["before"]) + " became " + word(item["after"])
                        for item in changed[:_ROW_NAMED])
            + (" and %d more" % (len(changed) - _ROW_NAMED) if len(changed) > _ROW_NAMED else "")
            + ". What the job holds itself to is the answer of this submission.")


def review_ways(config, plan):
    """``ways`` for the review or the job with the configuration ``config`` and the reviewed
    ``plan`` (its selection: the one a review opens with): what its receipt lists and its page
    says of each claim before a job is submitted. [] for a configuration without performance
    acceptance, for scope "leaves" and for a project that declares no claim."""
    from . import performance
    claims = performance.claims(config or {})
    return ways(plan, (config or {}).get("check_validation") or {}, claims) if claims else []


def review_notes(settings, named=None, commands=(), ways=None):
    """What a review's page says of performance acceptance before a job is submitted, as lines of
    its planning notes: [] for a review that has it off (``settings``: the controller's normalized
    ``performance``, None when off), else whether it is on and for what, and under scope
    "declared" one line for each claim (the quoted words with their file and line, what is
    measured, the device and the GPUs the project names, and the capability it hangs on, by
    its label where ``named`` has one: ``labels``), or the sentence that the project declares
    none and nothing will be measured. The first line carries the estimate: how many claims,
    and how often a timed benchmark file is run (every arm in every round, and once more to fix
    how often a function is called; a measured candidate's file is done after
    performance.EARLY_ROUNDS rounds where it is well within its limit). It also says once which
    claims are measured at all, so that the owner sees before Submit what each claim's
    capability decides.

    The page shows the list and does not edit it: an owner who wants another one tells the agent
    that started the review, which starts it again.

    ``commands``: the command claims the manifest declares (performance_commands.declared), under
    either scope. Each has a line after the claims (performance_commands.review_notes: its id, its
    numbers with their direction and tolerance, its repeats, GPUs and time limit; never its
    command, which may name a path of this machine), and a review that has them never says that
    the project declares no performance.

    ``ways``: how each claim will be measured in the selection the review opens with (``ways``'
    rows, or ``review_ways``). Each claim's line then ends with its sentence: by which designer's
    language, by which command claim, or why not and what that means for the job's result."""
    if not isinstance(settings, dict):
        return []
    from . import performance, performance_commands
    measured = performance_commands.review_notes(commands, settings["tolerance_percent"])
    slower = "%g%% slower than the original" % settings["tolerance_percent"]
    if settings.get("scope", performance.SCOPES[1]) != performance.SCOPES[0]:
        return ['Performance acceptance is on for every selected leaf (scope "leaves"): the test designers write '
                "benchmarks for each selected leaf that has source of its own in a language a benchmark is designed "
                "for, and a candidate may be up to "
                + slower + " on each. What the project itself declares about its performance is not the scope here.",
                *measured]
    claims = settings.get("claims") or []
    if not claims and measured:
        return ["Performance acceptance is on for the project's own benchmark commands listed below. The list of the "
                "claims of its documents is empty, so no benchmark is written by a test designer.", *measured]
    if not claims:
        return ["Performance acceptance is on, and the project declares no performance (the list of its claims is "
                "empty): no benchmark is written and nothing is measured. The result will say that the project "
                "declares no performance, which is neither a pass nor a gap."]
    arms, rounds = len(performance.ARMS), settings["repetitions"]
    least, most = arms * min(performance.EARLY_ROUNDS, rounds), arms * rounds
    lines = ["Performance acceptance is on for what the project itself declares: "
             + (f"the {len(claims)} claims" if len(claims) > 1 else "the one claim") + " listed below, at most "
             + str(settings.get("max_benchmarks", performance.MAX_BENCHMARKS)) + " timed benchmarks, each allowed to be up to "
             + slower + f". Estimate: each timed benchmark file is run about {most + 1} times while the contract is "
             "frozen and " + (f"{least} to {most}" if least != most else str(most)) + " times for each measured "
             "candidate. A claim is measured by the command claim it names, or by a benchmark a test designer writes "
             "for its capability where that is a selected leaf of the scope you submit with source of its own in a "
             "language a benchmark is designed for; a claim on any other capability is reported as not measured, "
             "with the reason. " + ("Each claim's line says which of these it is in the selection this page opens "
                                    "with. " if ways else "")
             + "The list is shown here, not edited: for another list, tell the agent that started this review."]
    told = {row["id"]: row["said"] for row in ways or () if isinstance(row, dict) and isinstance(row.get("said"), str)}
    for claim in claims:
        source, measures, gpus = claim["source"], claim["measures"], claim.get("claimed_gpus")
        gpus_named = "" if gpus is None else f"the project names {gpus} GPU" + ("" if gpus == 1 else "s")
        device = ("GPU, measured with one GPU where the job's checks can get one" + (" (" + gpus_named + ")" if gpus_named else "")
                  if claim["device"] == "gpu" else "CPU" + (" (" + gpus_named + ")" if gpus_named else ""))
        label = (named or {}).get(claim["capability"])
        capability = claim["capability"] if not isinstance(label, str) or not label or label == claim["capability"] \
            else f"{label} ({claim['capability']})"
        lines.append(f"Performance claim {claim['id']}, "
                     + ("a statement of the project" if claim["kind"] == "statement" else "a task of the project's own "
                                                                                          "benchmark code")
                     + f" ({source['file']}, line {source['line']}): \"{source['quote']}\". Measures: {measures}"
                     + ("" if measures.endswith((".", "!", "?")) else ".")
                     + (f" The project runs it as: {claim['run']}" + ("" if claim["run"].endswith(".") else ".")
                        if "run" in claim else "")
                     + " Device: " + device + ". Capability: " + capability + "."
                     + (" How it is measured: " + told[claim["id"]] if claim["id"] in told else ""))
    return [*lines, *measured]
