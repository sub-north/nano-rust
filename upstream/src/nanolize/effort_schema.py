# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a task-effort study freezes: the settings that make its runs comparable and the task suite,
with the rules a suite is held to and the forms of a solver's and a judge's answer."""
from __future__ import annotations

import ast
import bisect
import copy
import functools
import hashlib
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import string
import warnings

from .records import digest as _digest
from .repository import is_private_state
from .runners import require_safe_start, started_module
from .verification import is_argv

TASK_TYPES = ("understand", "diagnose", "modify", "execute")
# One rule for model and reasoning settings, enforced before any paid call.
RUNNER_SETTING = re.compile(r"[A-Za-z0-9._:/@-]{1,100}")
BLOCKERS = ("none", "resource", "data", "configuration", "unsupported")


def _task_types(value):
    if (not isinstance(value, (list, tuple)) or not value or
            any(not isinstance(kind, str) or kind not in TASK_TYPES for kind in value) or
            len(set(value)) != len(value)):
        raise ValueError("task_types must be a nonempty unique subset of the supported task types")
    return [kind for kind in TASK_TYPES if kind in value]


# What a person calls each setting of a study: the option of task-effort-measure that sets it.
OPTIONS = {"model": "--model", "reasoning_effort": "--effort", "runner_argv": "--runner-argv",
           "check_runner_argv": "--check-python", "run_timeout": "--run-timeout", "judge_timeout": "--judge-timeout"}


def _argv(value, label):
    if value is not None and not is_argv(value):
        raise ValueError(OPTIONS.get(label, label) + " must be a command: a list of its words, none empty")


def _runner_model(argv):
    """The model the owner's runner argv pins (``-m``/``--model``), so test designers use it too; None otherwise.
    The ``-m`` with which a Python interpreter anywhere in the command runs a module (python -m
    nanolize.runners.claude_role, also behind uv run, env or nice) names that module, not a model;
    and the name of one of nanolize's own adapters is never a model, however the command is put."""
    started = started_module(argv)
    module = started["index"] if started and started["plain"] else None
    for index, (flag, value) in enumerate(zip(argv, argv[1:])):
        if flag in {"-m", "--model"} and index != module and not value.startswith("nanolize.runners."):
            return value
    return next((item.split("=", 1)[1] for item in argv if item.startswith("--model=")), None)


def _runner_commands(result):
    """Refuse a runner command or a check runner command that cannot be started as it stands."""
    argv = result["runner_argv"]
    _argv(argv, "runner_argv")
    if argv is not None:
        require_safe_start(argv)
    _argv(result["check_runner_argv"], "check_runner_argv")
    for argument in result["check_runner_argv"] or []:
        try:
            fields = list(string.Formatter().parse(argument))
        except ValueError as exc:
            raise ValueError("Invalid check_runner_argv template") from exc
        if any(field is not None and (field not in {"worktree", "acceptance_runner", "check_path"}
                                      or format_spec or conversion)
               for _, field, format_spec, conversion in fields):
            raise ValueError("Unsupported check_runner_argv template; use worktree, acceptance_runner or check_path")
    if result["check_runner_argv"] is not None:
        # Validate when the settings are made, before any call is paid for. The
        # deterministic proof currently supports the frozen Python launcher,
        # not arbitrary wrappers which could report a meaningless zero exit.
        from .effort_grading import validate_check_runner
        validate_check_runner(result["check_runner_argv"])


def _runner_executable(argv):
    """The runner's executable as it is found now, [real path, sha256], or None when the command's
    first word names no program on PATH: the built-in runner's is codex."""
    executable = shutil.which((argv or ["codex"])[0])
    if not executable:
        return None
    executable = os.path.realpath(executable)
    stat = os.stat(executable)
    return [executable, _file_sha256(executable, stat.st_ino, stat.st_size, stat.st_ctime_ns)]


def _adapter_settings(argv):
    """The digest of the settings file that a runner of nanolize's own is started with
    (``python -P -m nanolize.runners.<name> --settings FILE``), or None for any other runner.

    Such an adapter takes the model, the effort and the sandbox of its sessions from that file
    at every call, so the file's content is part of what makes two runs comparable although the
    command that names it stays the same. A file that cannot be read is refused: no session
    could start."""
    started = started_module(argv or [])
    if not started or not started["module"].startswith("nanolize.runners."):
        return None
    # The adapter's own arguments, read as its parser reads them: it takes a shortened option
    # (--setting, --set=FILE) and, of an option given twice, the last. The study digests the file
    # the adapter reads only where the command names it once, written out.
    own, names, index = argv[started["index"] + (2 if started["plain"] else 1):], [], 0
    while index < len(own):
        option, joined, value = own[index].partition("=")
        if len(option) > 2 and "--settings".startswith(option):
            if option != "--settings":
                raise ValueError("The runner's command names the adapter's settings file with a shortened option ("
                                 + option + "): write it out, --settings FILE, so that the study freezes the file "
                                 "the adapter reads")
            if not joined:
                index += 1
            names.append(value if joined else own[index] if index < len(own) else "")
        index += 1
    if len(names) > 1:
        raise ValueError("The runner's command names the adapter's settings file more than once (--settings): the "
                         "adapter reads the last, name it once")
    if not names:
        return None
    name = names[0]
    if not os.path.isabs(name):
        # The adapter is started in each session's workspace, a copy of the measured repository: a
        # relative name is another file there, or none, than the one beside the command.
        raise ValueError("The settings file of the runner's adapter is named by a path that is not absolute (" + name
                         + "): the adapter is started in each session's workspace and would read another file there, "
                         "or none. Name it by its absolute path")
    try:
        return hashlib.sha256(Path(name).read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError("The settings file of the runner's adapter cannot be read (" + name + "): "
                         + (error.strerror or str(error))) from None


# What makes two measurements of a study comparable: frozen at the study's first run, and every
# later run is held to it. How many runs, how many at once, the budget and whether workspaces are
# kept are no part of it, so runs can be added later.
STUDY_SETTINGS = {
    "model": None, "reasoning_effort": None, "runner_argv": None, "grading": "lightweight",
    "check_runner_argv": None, "run_timeout": 900, "judge_timeout": 120,
    "max_output_bytes": 8 * 1024 * 1024, "synthetic": False,
}


def study_settings(value=None):
    """The comparability settings of a task-effort study, validated and with their digest
    (``settings_sha256``): the model, the reasoning level, the runner's command, the fingerprint
    of its executable (``runner_executable``) and of the settings file an adapter of nanolize's
    own is started with (``runner_settings_sha256``, _adapter_settings), the grading, the check
    runner, the time limits of a solver and of a judge, and the output limit. The suite has its
    own digest.

    The model is the one ``value`` names, else the one its runner command pins (``--model``), else,
    for the built-in codex runner, the owner's Codex default with its reasoning level
    (effort_runner.owner_defaults, read only in a process an owner started). None is left where
    nothing says it: the caller refuses to measure then, because runs under a model nobody
    pinned cannot be compared.
    """
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value) - set(STUDY_SETTINGS):
        raise ValueError("Task-effort settings hold only: " + ", ".join(STUDY_SETTINGS))
    result = {**copy.deepcopy(STUDY_SETTINGS), **copy.deepcopy(value)}
    if result["grading"] not in ("lightweight", "agent"):
        raise ValueError("Task-effort grading must be lightweight or agent")
    if type(result["synthetic"]) is not bool:
        raise ValueError("Task-effort synthetic must be boolean")
    if type(result["max_output_bytes"]) is not int or not 1024 <= result["max_output_bytes"] <= 32 * 1024 * 1024:
        raise ValueError("Invalid task-effort max_output_bytes")
    for key in ("run_timeout", "judge_timeout"):
        number = result[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not .01 <= number <= 604800:
            raise ValueError(OPTIONS[key] + " is a number of seconds from 0.01 to 604800")
        result[key] = float(number)
    _runner_commands(result)
    argv = result["runner_argv"]
    if value.get("model") is None:
        result["model"] = _runner_model(argv or [])
        if result["model"] is None and argv is None:
            from .effort_runner import owner_defaults
            owner = owner_defaults()
            result["model"] = owner.get("model")
            if value.get("reasoning_effort") is None:
                result["reasoning_effort"] = owner.get("reasoning_effort")
    for key in ("model", "reasoning_effort"):
        if result[key] is not None and (not isinstance(result[key], str) or not RUNNER_SETTING.fullmatch(result[key])):
            raise ValueError(OPTIONS[key] + " is 1 to 100 letters, digits and the characters . _ : / @ -")
    # What the runner refuses at a call (a shell as the command, one that resumes a session) is
    # refused here, before a study is frozen under it.
    from .effort_runner import normalize_runner_config
    normalize_runner_config({**result, "settings_sha256": None})
    result["runner_executable"] = _runner_executable(argv)
    result["runner_settings_sha256"] = _adapter_settings(argv)
    result["settings_sha256"] = _digest(result)
    return result


@functools.lru_cache(maxsize=8)
def _file_sha256(path, inode, size, ctime_ns):
    """A file's sha256, hashed once per version: a codex binary is hundreds of MB. Any write or
    replacement changes the inode or ctime, which, unlike mtime, a copy cannot preserve."""
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _object(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required, "additionalProperties": False}


def _text(limit=16000):
    return {"type": "string", "minLength": 1, "maxLength": limit}


FILE_SCHEMA = _object({"path": _text(240), "content": _text(131072)})


SOLVER_SCHEMA = _object({"status": {"type": "string", "enum": ["completed", "blocked"]},
    "summary": _text(32000), "artifacts": {"type": "array", "maxItems": 100, "items": _text(300)},
    "source_references": {"type": "array", "maxItems": 100, "items": _object({
        "path": _text(300), "line": {"type": "integer", "minimum": 1}})},
    "blocker": {"type": "string", "enum": list(BLOCKERS)}})
# The fields of a solver's final answer, and of the references in it: the names a task may use for them.
SOLVER_FIELDS = tuple(SOLVER_SCHEMA["properties"])
_ANSWER_NAMES = {*SOLVER_FIELDS, *SOLVER_SCHEMA["properties"]["source_references"]["items"]["properties"]}
JUDGE_SCHEMA = _object({"status": {"type": "string", "enum": ["passed", "failed", "blocked"]},
    "reason": _text(8000), "checks": {"type": "array", "maxItems": 100, "items": _object({
        "name": _text(200), "passed": {"type": "boolean"}, "evidence": _text(4000)})},
    "source_references_valid": {"type": "boolean"}, "artifacts_valid": {"type": "boolean"},
    "blocker": {"type": "string", "enum": list(BLOCKERS)}})
# A rubric is the judge's text: "your answer" there may be the judge's own, which has these fields.
_JUDGE_NAMES = {*JUDGE_SCHEMA["properties"], *JUDGE_SCHEMA["properties"]["checks"]["items"]["properties"]}


def relative_path(value):
    if (not isinstance(value, str) or not value or "\\" in value or
            any(ord(char) < 32 or ord(char) == 127 for char in value)):
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and not PureWindowsPath(value).drive and all(not is_private_state(part) and part not in {"", ".", "..", ".git", ".task-effort"}
                                          for part in value.split("/"))


def artifact_path(value):
    """Validate lexical output paths; the caller must separately reject symlinks."""
    if isinstance(value, str) and value.startswith(".task-effort/"):
        parts = value.split("/", 2)
        return (len(parts) == 3 and parts[1] in {"scratch", "solutions", "answers", "outputs", "artifacts"}
                and relative_path(parts[2]))
    return relative_path(value)


def _fixture_path(value, group):
    _string(value, "fixture path", 240)
    prefix = ".task-effort/" + ("inputs/" if group == "fixtures" else "checks/")
    normalized = value[len(prefix):] if value.startswith(prefix) else value
    if not relative_path(normalized):
        raise ValueError("Invalid or cross-group task fixture path")
    return normalized


def _string(value, label, maximum=16000):
    if not isinstance(value, str) or not value.strip() or "\x00" in value or len(value) > maximum:
        raise ValueError("Invalid task contract " + label)
    return value


# What a designed task calls its hidden check files. The designer picks one that no file of the
# repository is called, so such a name in text a solver reads is a check's and nothing else's.
CHECK_NAME = re.compile(r"accept(?:_[a-z0-9]+)*\.py\Z")
_AFTER = r"(?![a-z0-9_]|[.-][a-z0-9_])"  # where a file name ends: accept.py. and accept.py:12, not accept.pyc or accept.py.bak
_WORDS = re.compile(r"""[\s"'`<>()\[\]]""")  # what ends a word of prose


def _names_hidden_check(text, hidden):
    """Whether ``text``, which a solver reads, names a hidden check: a path into the checks'
    directory, or one of the check file names ``hidden`` as a file name of its own, whatever
    path is spelled before it (checks/accept.py, /workspace/accept.py), or as the module ``-m``
    runs. A part of another name is not it (test_accept.py, pkg.accept.py, accept.py.bak), and a
    URL is no file of the workspace. Only what sends a solver to a file is refused: a design
    that is refused is lost with what its designer cost, while text that speaks of the checks
    without naming one (their directory alone, "the acceptance script") costs a solver little,
    which is told that they are not in its workspace (the solver's prompt)."""
    text = text.lower().replace("\\", "/")
    if re.search(r"\.task-effort/checks/[a-z0-9_.]", text):
        return True
    for name in hidden:
        if re.search(r"(?<![a-z0-9_.-])-m\s+" + re.escape(name[:-3]) + _AFTER, text):
            return True
        for found in re.finditer(r"(?<![a-z0-9_.-])" + re.escape(name) + _AFTER, text):
            if "://" not in _WORDS.split(text[:found.start()])[-1]:
                return True
    return False


def _hidden_check_named(task):
    """Why a solver of ``task`` would be sent to a hidden acceptance check, or None.

    A solver gets the task's prompt and its fixtures (.task-effort/inputs). Every check of
    the task is written into a workspace for the judge only, after the solver finished, so text
    that names one asks the solver for a file it never has, and an honest solver reports the
    task blocked. Only reserved names (CHECK_NAME) are looked for: a designed task has no other,
    and a name an owner chose for a check of their own suite may be a product file's too. A
    fixture called as a check is called would make the name in the text mean either.
    """
    hidden = {name for file in task["checks"]
              for name in [file["path"].rsplit("/", 1)[-1].lower()] if CHECK_NAME.match(name)}
    if any(file["path"].rsplit("/", 1)[-1].lower() in hidden for file in task["fixtures"]):
        return "has a fixture that is called as one of its hidden acceptance checks is"
    if any(_names_hidden_check(text, hidden) for text in (task["prompt"], *(file["content"] for file in task["fixtures"]))):
        return "names a hidden acceptance check in text its solver reads (its prompt or a fixture)"
    return None


# How a task's text names its solver's final answer: "your final answer", "the solver's final JSON
# response", "solver_submission", or what a sentence tells its solver to end with ("Return a final JSON
# object"). The answer is called final: a task also asks for answers, submissions and JSON objects that
# are files ("Write your answer to .task-effort/answers/answer.json. Your answer must be a JSON object
# with the keys ..."), and those have the keys their task gives them. Not read as the answer either,
# because the product may be meant: a bare "the final JSON", "the output".
_SOLVERS = r"\b(?:your|(?:the\s+)?solver(?:'s|\u2019s)?)\s+"
_ANSWER = (r"(?:" + _SOLVERS + r"final\s+(?:json\s+)?(?:answer|submission)\b"
           r"|" + _SOLVERS + r"final\s+(?:json\s+)?(?:response|reply)\b"
           r"|" + _SOLVERS + r"final\s+json(?:\s+(?:object|result|output))?\b"
           r"|\bfinal\s+(?:json\s+)?(?:answer|submission)\b|\bfinal\s+json\s+(?:response|reply)\b"
           r"|(?:^|(?<=[.!?:;]))[ \t]*(?:[-*\u2022][ \t]*)?(?:(?:finally|then|when\s+done|at\s+the\s+end),?\s+)?"
           r"(?:return|respond\s+with|reply\s+with|answer\s+with|finish\s+with|end\s+with|conclude\s+with)\s+"
           r"(?:a\s+|the\s+|one\s+|your\s+|single\s+)?final\s+json(?:\s+(?:object|answer|response|reply|document))?\b"
           r"|\bsolver_submission\b)")
# A file a solver delivers, and where a sentence ends (a line is one too: a list has no full stops).
_DELIVERED = re.compile(r"\.task-effort/(?:answers|outputs|solutions)/")
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")
_NAMED = r"""[`"'\u201c]([A-Za-z_][A-Za-z0-9_]*)[`"'\u201d]"""  # one field's name, quoted as a name is
_NAMES = r"(?:" + _NAMED + r"(?:\s*\([^()\n]{0,80}\))?(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|plus)\s+|\s*&\s*)?)+"
_FIELD = r"(?:field|key|propert(?:y|ie)|attribute|member|entr(?:y|ie))s?\b"
# The answer, said to hold something: "must be a JSON object with", "must include", "with".
_HOLDS = (_ANSWER + r"(?:\s*\([^()\n]{0,40}\))?\s*,?\s*"
          r"(?:(?:must|should|shall|has\s+to|have\s+to|needs?\s+to|is\s+to|will|is\s+(?:required|expected)\s+to)\s+)?(?:also\s+)?"
          r"(?:(?P<json>(?:be|is)\s+(?:a\s+|an\s+|one\s+|valid\s+|single\s+|strict\s+)*json(?:\s+(?:object|document|dict(?:ionary)?|map(?:ping)?))?\s+"
          r"(?:with|containing|having|including|that\s+(?:has|contains|includes)))"
          r"|includes?|contains?|have|has|holds?|carr(?:y|ies)|provides?|with|including|containing|having)\s+"
          r"(?:(?:exactly|only|at\s+least|also|the|these|those|its|a|an|two|three|four|following|extra|additional|"
          r"top-level|required|new)\s+)*"
          r"(?P<field>" + _FIELD + r"\s*(?:named\s+|called\s+)?)?")
_ANSWER_LIST = re.compile(_HOLDS + r":?\s*(?P<names>" + _NAMES + r")", re.IGNORECASE | re.MULTILINE)
_ANSWER_ITEMS = re.compile(_HOLDS + r"[^.\n]{0,40}:[ \t]*\n(?P<items>(?:[ \t]*(?:[-*\u2022]|\d+[.)])[ \t]*" + _NAMED
                           + r"[^\n]*(?:\n|\Z))+)", re.IGNORECASE | re.MULTILINE)
# The answer, shown as an object: "... final answer must be: {", "Return your final answer as ```json {",
# "... must be a JSON object like {". Only words that introduce a form may stand between the two: an
# object after anything else ("give the output for this input: {") is not the answer's.
_ANSWER_OBJECT = re.compile(
    _ANSWER + r"(?:\s*\([^()\n]{0,40}\))?\s*,?\s*"
    r"(?:(?:must|should|shall|will|be|is|has|have|uses?|follows?|as|like|in|with|of|a|an|the|one|valid|single|strict|json|"
    r"object|document|dict(?:ionary)?|following|this|that|form|format|shape|structure|schema|exactly)\b\s*)*"
    r":?\s*(?:```(?:json)?\s*)?\{", re.IGNORECASE | re.MULTILINE)
_KEY = re.compile(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:')


def _answer_fields(text):
    """The names ``text`` gives to fields of its solver's final answer, where that can be read for
    certain: the answer (_ANSWER) said to hold named fields, in a row ("Your final answer must be
    a JSON object with the fields `changed_files` and `verification`") or one a line under such a
    sentence, and the keys of an object the answer is shown as. A row or lines of names count
    when the sentence calls the answer JSON or the names fields or keys; a name is one quoted
    word.

    A task may speak of its answer in many other ways, and of the fields of other things (a
    fixture's, the product's output), so nothing else is read: no name without quotes, no field
    the answer is not said to hold ("report `changed_files` in your final answer"), no bare "the
    final JSON", which may be the product's, and no answer that is not called final. Where the
    sentence, or the one before it, names a file the solver delivers (.task-effort/answers,
    outputs or solutions), the names are taken for that file's: "Write your final answer to
    .task-effort/answers/answer.json. Your final answer must be a JSON object with the keys ..."
    is the form the examiner is asked to use.
    """
    # One space or one line break for every run of white space, which means the same here. The
    # patterns allow white space in many adjacent places, and on a long run they tried every way
    # to divide it: 800 spaces after "Your final answer" took 24 seconds, and a text may hold 16000.
    text = re.sub(r" ?\n[ \n]*", "\n", re.sub(r"[^\S\n]+", " ", text))
    ends = [found.end() for found in _SENTENCE_END.finditer(text)]

    def of_a_file(at):
        """Whether the sentence that holds position ``at``, or the one before it, names a delivered file."""
        index = bisect.bisect_right(ends, at)
        return bool(_DELIVERED.search(text, ends[index - 2] if index > 1 else 0,
                                      ends[index] if index < len(ends) else len(text)))

    names = set()
    for pattern, group, named in ((_ANSWER_LIST, "names", _NAMED),
                                  (_ANSWER_ITEMS, "items", r"(?m)^[ \t]*(?:[-*\u2022]|\d+[.)])[ \t]*" + _NAMED)):
        for found in pattern.finditer(text):
            said = text[found.start():found.start(group)].lower()  # the sentence up to its names
            if (found.group("json") or found.group("field") or "json" in said) and not of_a_file(found.start()):
                names.update(re.findall(named, found.group(group)))
    for found in _ANSWER_OBJECT.finditer(text):
        if of_a_file(found.start()):
            continue
        depth = 1
        for part in re.finditer(r'[{\[]|[}\]]|"[A-Za-z_][A-Za-z0-9_]*"\s*:', text[found.end():found.end() + 4000]):
            if part.group() in "{[":
                depth += 1
            elif part.group() in "}]":
                depth -= 1
                if not depth:
                    break
            elif depth == 1:  # the object's own keys, not those of what it holds
                names.add(_KEY.match(part.group()).group(1))
    return names


def _answer_field_demanded(task):
    """Why no solver of ``task`` could answer as the task asks, or None: its prompt or its rubric
    names a field of the solver's final answer that the answer does not have (SOLVER_SCHEMA allows
    no other). A field report: a task asked for changed_files and verification in the final JSON;
    the hidden checks passed, and the judge failed the run for the two missing fields. A rubric
    may also name the fields of the judge's own answer (_JUDGE_NAMES)."""
    if _answer_fields(task["prompt"]) - _ANSWER_NAMES or _answer_fields(task["rubric"]) - _ANSWER_NAMES - _JUDGE_NAMES:
        return ("asks for a field of its solver's final answer that no answer has, in its prompt or its rubric; a "
                "solver answers with " + ", ".join(SOLVER_FIELDS) + " only, so what a task needs beyond them is a "
                "file it names or a statement in summary")
    return None


_INPUTS = ".task-effort/inputs/"
_NAME_GOES_ON = re.compile(r"[A-Za-z0-9_-]|[./][A-Za-z0-9_-]")  # after a fixture's path: the path of another file
_NAME_ENDS = re.compile(r"""[\s"'`<>()\[\]{},;|&=#\\*?$%!^]""")  # what ends a path written in prose or in code
_TEMPLATE = "*?[{<$%"  # after a name: a pattern or a template of names (inputs/*.env, inputs/{name}.json), not a name


_ABSENT_BEFORE = re.compile(  # "There is no", "without the file", "a missing": said right before a path
    r"(?:\bthere\s+is\s+no|\bno\s+such|\bno|\bwithout|\babsent|\bmissing|\bnon-?existent)(?:\s+(?:a|an|the|any))?"
    r"(?:\s+(?:file|input|path|fixture))?(?:\s+(?:named|called|at))?\s*\Z", re.IGNORECASE)
_ABSENT_AFTER = re.compile(  # "is missing", "does not exist", "must not be there": said right after a path
    r"(?:(?:which|that)\s+)?(?:(?:(?:is|are|was|were|will\s+be|must\s+be|should\s+be|has\s+to\s+be|stays?|remains?|being)\s+)?"
    r"(?:absent|missing|not\s+there|not\s+present|non-?existent)\b"
    r"|(?:does|do|did|must|should|shall|will|may|can|could)(?:\s+not|n't|n’t)\s+(?:exist|be\s+there|be\s+present)\b)",
    re.IGNORECASE)


def _unsupplied_input(text, supplied, *, prose=False, open_end=False):
    """Whether ``text`` names a file or a directory under .task-effort/inputs that is none of the
    fixture paths ``supplied`` and no directory above one: a path written out after the
    directory's own (``.task-effort/inputs/sample.env``), as the designs that were read name
    their inputs.

    Not read as a name, because nothing says which file is meant: the directory alone, a
    pattern or a template of names (_TEMPLATE), a path with ``.`` or ``..`` in it, and a name
    spelled without the directory before it. A fixture's own path is found whatever characters
    it has; any other name ends where prose or code ends it (_NAME_ENDS), without the
    punctuation after it. Slashes written twice are one.

    ``prose``: the text is read by a solver or a judge, and a path that it says is not there
    ("There is no ...", "... does not exist", "... is missing") is no input to supply. ``open_end``:
    the text is a string that its script goes on with (``"...inputs/editor" + suffix``), so a name
    that runs to its end is the beginning of one.
    """
    directories = {parent.as_posix() for path in supplied for parent in PurePosixPath(path).parents}
    start = text.find(_INPUTS)
    while start >= 0:
        here, start = start, text.find(_INPUTS, start + len(_INPUTS))
        rest = re.sub(r"/{2,}", "/", text[here + len(_INPUTS):here + len(_INPUTS) + 400]).lstrip("/")  # a path has at most 240
        if any(rest.startswith(path) and not _NAME_GOES_ON.match(rest[len(path):]) for path in supplied):
            continue
        ended = _NAME_ENDS.search(rest)
        written = rest[:ended.start()] if ended else rest
        if (ended and ended.group() in _TEMPLATE) or (open_end and not ended):
            continue
        name = written
        while name and not (name[-1].isalnum() or name[-1] == "_"):
            name = name[:-1]  # the punctuation of the prose after it, or a directory's slash
        if not name or name in supplied or name in directories or {".", ".."} & set(name.split("/")):
            continue
        if prose:
            before = re.sub(r"[\w./~-]*\Z", "", text[max(0, here - 80):here]).rstrip("`\"'([ ")
            after = written[len(name):] + (rest[ended.start():ended.start() + 80] if ended else "")
            if _ABSENT_BEFORE.search(before) or (not set(written[len(name):]) & set(".!?;")
                                                 and _ABSENT_AFTER.match(after.lstrip("`\"')], "))):
                continue
        return True
    return False


_PATH_CHANGED = {"with_suffix", "with_name", "with_stem"}  # a path's methods that give another file's path
_PATH_TESTED = {"exists", "is_file", "is_dir", "isfile", "isdir", "lexists"}  # asked whether it is there: it need not be


def _check_inputs(source):
    """What the Python check ``source`` names under .task-effort/inputs, as (paths, texts,
    optional). The script is only parsed, never run; one that does not parse is one text.

    ``paths``: the paths it joins from constants, each the steps after ``.task-effort`` and
    ``inputs`` of an os.path.join call, a Path(...) call, a ``/`` chain or a joinpath call, where
    every step is a string constant or a name the script binds once, to such a constant or such
    a path (FIXTURE = "sample.env"; os.path.join(ROOT, ".task-effort", "inputs", FIXTURE)).
    Checks written for earlier jobs spelled their inputs so. A path with a step no constant
    gives (a parameter, a loop variable, a formatted string) and a pattern give nothing, and a
    path built from another directory's name (HERE.parents[1] / "inputs") is not known to be
    under .task-effort: only a path that is certain is returned.

    ``texts``: its string constants that hold a path written out (_unsupplied_input reads them),
    each with whether the script goes on with the string (``open_end`` there). Comments are not
    read.

    ``optional``: the paths the script does not say it needs, which are in neither of the two
    wherever else the script names them: a path that is a part of a longer name (an operand of
    ``+`` or ``%``, a value of an f-string, the receiver of with_suffix or with_name), and a
    path that is asked whether it exists, unless the script asserts that it does or raises or
    exits where it does not. A name bound to such a path is followed to its uses.
    """
    try:
        with warnings.catch_warnings():
            # What the compiler says of a model-written script (an invalid escape sequence) is no
            # finding of this process, which would print it to its stderr.
            warnings.simplefilter("ignore")
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set(), [(source, False)], set()
    bound, values, parents, uses = {}, {}, {}, {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
        names = []
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names = [node.id]
        elif isinstance(node, ast.Name):
            uses.setdefault(node.id, []).append(node)
        elif isinstance(node, ast.arg):
            names = [node.arg]
        elif isinstance(node, ast.alias):
            names = [(node.asname or node.name).split(".")[0]]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs,
                               ast.MatchStar)):
            names = [node.name] if node.name else []
        elif isinstance(node, ast.MatchMapping):
            names = [node.rest] if node.rest else []
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = node.names
        for name in names:
            bound[name] = bound.get(name, 0) + 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            values[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            values[node.target.id] = node.value

    def called(node):
        """The name a call is made by: a function's, or a method's without its receiver."""
        function = node.func
        return function.attr if isinstance(function, ast.Attribute) else function.id if isinstance(function, ast.Name) else None

    def joined(node):
        """The expressions the path join ``node`` joins, in order; None when it is no join. A call
        that gives the path it was given (str, os.path.abspath, a path's resolve) joins that one."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return [node.left, node.right]
        if not isinstance(node, ast.Call) or any(isinstance(argument, ast.Starred) for argument in node.args):
            return None
        function = node.func
        method = function.attr if isinstance(function, ast.Attribute) else None
        if method in {"resolve", "absolute", "expanduser"} and not node.args:
            return [function.value]
        if node.keywords:
            return None
        if method == "joinpath":
            return [function.value, *node.args]
        if (called(node) in {"Path", "PurePath", "PosixPath", "PurePosixPath"}
                # os.path.join; "sep".join(...) is a string's join and joins no path.
                or (method == "join" and isinstance(function.value, ast.Attribute) and function.value.attr == "path")):
            return list(node.args)
        if called(node) in {"str", "fspath", "abspath", "realpath", "normpath"} and len(node.args) == 1:
            return list(node.args)
        return None

    known = {}  # a name's steps, read once: a script may use it in every path

    def steps(node, depth=0):
        """The steps of the path the expression ``node`` gives, None for each part no constant
        gives. A path of more steps or deeper joins than any real one is not followed further."""
        if depth > 40:
            return [None]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [step for step in node.value.split("/") if step][:64]
        if isinstance(node, ast.Name) and bound.get(node.id) == 1 and node.id in values:
            if node.id not in known:
                known[node.id] = [None]  # while it is read: a name bound to itself gives nothing
                known[node.id] = steps(values[node.id], depth + 1)
            return known[node.id]
        parts = joined(node)
        if parts is None:
            return [None]
        result = [step for part in parts for step in steps(part, depth + 1)]
        return result if len(result) <= 64 else [None]

    def outer(node):
        """The path join that ``node`` is one part of; None when it is a part of none."""
        parent = parents.get(node)
        if isinstance(parent, ast.Attribute) and parent.value is node:
            parent = parents.get(parent)  # node.method(...): the call
        parts = joined(parent) if parent is not None else None
        return parent if parts and any(part is node for part in parts) else None

    def needed(test):
        """Whether the script cannot go on without what the existence test ``test`` finds: it
        asserts the test, or it raises or exits where the test fails."""
        parent = parents.get(test)
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            branch = parents.get(parent)
            first = branch.body[0] if isinstance(branch, ast.If) and branch.test is parent else None
            return isinstance(first, ast.Raise) or (isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
                                                    and called(first.value) in {"exit", "_exit", "quit", "fail", "abort"})
        while isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
            test, parent = parent, parents.get(parent)
        return isinstance(parent, ast.Assert) and parent.test is test

    def spared(node, constant=False):
        """Whether the place of the path ``node`` says that it is no file the script needs: it is
        part of a longer name, or it is only asked whether it exists. A string constant that is
        an operand of ``+`` is read by its text instead (``constant``): it may hold a whole path."""
        parent = parents.get(node)
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, (ast.Add, ast.Mod)):
            return not constant
        if isinstance(parent, ast.FormattedValue):
            return True
        call = parents.get(parent) if isinstance(parent, ast.Attribute) and parent.value is node else parent
        if not isinstance(call, ast.Call):
            return False
        if call.func is parent:  # node.method(...)
            return called(call) in _PATH_CHANGED or (called(call) in _PATH_TESTED and not needed(call))
        return called(call) in _PATH_TESTED and any(argument is node for argument in call.args) and not needed(call)

    def name_of(node):
        """The name the script binds to the expression ``node``, None when it binds none to it. A
        name it binds again elsewhere is one too: a use that spares any of its values spares this one."""
        holder = parents.get(node)
        target = (holder.targets[0] if isinstance(holder, ast.Assign) and len(holder.targets) == 1
                  else holder.target if isinstance(holder, ast.AnnAssign) else None)
        return target.id if isinstance(target, ast.Name) and holder.value is node else None

    def spared_by_name(name, seen=None):
        """Whether a use of ``name`` spares what it is bound to; a use that only passes the path
        on (str(name), name.resolve(), other = name) is followed, each name once and no further
        than any real script goes."""
        seen = set() if seen is None else seen
        if not name or name in seen or len(seen) > 100:
            return False
        seen.add(name)
        for use in uses.get(name, []):
            while outer(use) is not None and len(joined(outer(use))) == 1:
                use = outer(use)
            if (outer(use) is None and spared(use)) or spared_by_name(name_of(use), seen):
                return True
        return False

    paths, texts, optional = set(), [], set()
    for node in ast.walk(tree):
        if outer(node) is not None:
            continue  # a part of a longer path, which is read as a whole
        if joined(node) is not None:
            path = steps(node)
            below = next((path[index + 2:] for index in range(len(path) - 2, -1, -1)
                          if path[index:index + 2] == [".task-effort", "inputs"]), [])
            if below and None not in below and not any(set(step) & set(_TEMPLATE) or step in {".", ".."} for step in below):
                (optional if spared(node) or spared_by_name(name_of(node)) else paths).add("/".join(below))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _INPUTS in node.value:
            parent = parents.get(node)
            if spared(node, constant=True) or spared_by_name(name_of(node)):
                below = re.sub(r"/{2,}", "/", node.value.rsplit(_INPUTS, 1)[1]).strip("/")
                optional.update([below] if below and not _NAME_ENDS.search(below) else [])
            else:
                texts.append((node.value, (isinstance(parent, ast.BinOp) and parent.left is node)
                              or (isinstance(parent, ast.JoinedStr) and parent.values[-1] is not node)))
    return paths - optional, texts, optional


def _joined_inputs(source):
    """The paths under .task-effort/inputs that the Python check ``source`` joins from constants
    and says it needs (_check_inputs)."""
    return _check_inputs(source)[0]


_SUPPLIED = "a task supplies every input file it names as a fixture with its content, since nothing else is there"


def _input_not_supplied(task):
    """Why a run of ``task`` would look for an input file that no fixture supplies, or None.

    A workspace's .task-effort/inputs holds the task's fixtures and nothing else, and no agent
    may add to it (a judge that does leaves the run ungraded). A field report: the examiner's
    answer listed one placeholder fixture, while its task text and its check needed two input
    files by name; the suite was sealed, and the first run was blocked ("required
    .task-effort/inputs/... was missing").

    The prompt, the fixtures' contents, the rubric and the checks name fixtures of the task. A
    check's inputs are read from its string constants and from the paths it joins from constants
    (_check_inputs).
    """
    own = {file["path"] for file in task["fixtures"]}
    if any(_unsupplied_input(text, own, prose=True)
           for text in (task["prompt"], *(file["content"] for file in task["fixtures"]))):
        return ("names an input under .task-effort/inputs that is none of its fixtures, in text its solver reads "
                "(its prompt or a fixture); " + _SUPPLIED)
    directories = {parent.as_posix() for path in own for parent in PurePosixPath(path).parents}
    named = _unsupplied_input(task["rubric"], own, prose=True)
    for file in task["checks"]:
        paths, texts, optional = _check_inputs(file["content"])
        named = (named or any(name not in own and name not in directories for name in paths)
                 or any(_unsupplied_input(text, own | optional, open_end=open_end) for text, open_end in texts))
    if named:
        return ("names an input under .task-effort/inputs that is no fixture of the task, in its rubric or a check; "
                + _SUPPLIED)
    return None


# A task's id names the directory of its runs in a study, so it is one plain file name.
TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
MAX_TASKS = 20
_OLD_SUITE = ("This task suite has the format a nanolize job used: every task with a development and a held-out "
              "variant and with capability ids. A study measures each task once a run and feeds nothing back to an "
              "author, so it has no held-out variant: give each task its prompt, rubric, fixtures and checks "
              "directly, drop capabilities, and write schema_version 2 (docs/task-effort.md)")


def design_schema(task_types, count):
    """The schema of an examiner's answer for a study: ``count`` tasks, each of one of ``task_types``.

    Three of its descriptions are rules that the designer of the tasks reads in the schema of its answer, from
    the prompt catalog (examiner.schema.*): what a task's id is; what a task's prompt and rubric may not ask
    for (task_suite refuses a design that does, where it can be read); and what a task's fixtures have to hold
    (task_suite refuses a design that names another input). The examiner's prompt says the same."""
    from . import prompts
    kinds = _task_types(task_types)
    answer_rule = prompts.render("examiner.schema.answer_rule", fields=", ".join(SOLVER_FIELDS))
    task = _object({"id": {**_text(64), "description": prompts.text("examiner.schema.task_id")},
                    "type": {"type": "string", "enum": list(kinds)}, "title": _text(160),
                    "prompt": {**_text(), "description": answer_rule}, "rubric": {**_text(), "description": answer_rule},
                    "fixtures": {"type": "array", "items": FILE_SCHEMA, "maxItems": 20,
                                 "description": prompts.text("examiner.schema.inputs_rule")},
                    "checks": {"type": "array", "items": FILE_SCHEMA, "minItems": 1, "maxItems": 20}})
    return _object({"schema_version": {"type": "integer", "const": 2},
                    "tasks": {"type": "array", "minItems": count, "maxItems": count, "items": task}})


def _text_fault(value, maximum):
    """What keeps ``value`` from being a text of a suite, in words for a refusal, or None."""
    if not isinstance(value, str):
        return "is no text"
    if "\x00" in value:
        return "holds a NUL character"
    if not value:
        return "is empty"
    if not value.strip():
        return "holds only white space"
    if len(value) > maximum:
        return "has " + str(len(value)) + " characters, at most " + str(maximum) + " are allowed"
    return None


def _shown(text):
    """Text of a task file or of an examiner's design for a line of the terminal: a control
    character (an escape sequence in an id, a field's name or a path) is printed as a space."""
    return "".join(character if character.isprintable() else " " for character in text)


def task_suite(value, *, designed=False):
    """_task_suite, with a refusal that can be printed as it is: what it quotes of the suite (an
    id, a field's name, a path) is an examiner's or a file's text."""
    try:
        return _task_suite(value, designed=designed)
    except ValueError as error:
        if type(error) is ValueError:
            error.args = (_shown(str(error)),)
        raise


def _task_suite(value, *, designed=False):
    """The suite ``value`` as a study freezes it (format 2), or ValueError with the task and the rule.

    A suite is ``{"schema_version": 2, "tasks": [...]}`` with 1 to 20 tasks in the order given. A
    task has a free ``id`` (TASK_ID, unique), a ``type`` (TASK_TYPES; several tasks may have one),
    a ``prompt`` for its solver, a ``rubric`` for its judge, ``checks`` (1 to 20 hidden acceptance
    scripts) and may have a ``title`` (else its id) and ``fixtures`` (at most 20 input files, else
    none). It has no held-out variant and names no capabilities: the format a job used is refused
    with the reason (_OLD_SUITE).

    Text a solver reads never names a hidden check, whoever wrote the suite. ``designed``: the
    suite is an agent's design, not the user's own: its check files then have the reserved names
    (CHECK_NAME), every input file it names is one of its fixtures (_input_not_supplied), and it
    asks for no field of a solver's answer that the answer does not have (_answer_field_demanded).
    """
    listed = value.get("tasks") if isinstance(value, dict) and isinstance(value.get("tasks"), list) else []
    if isinstance(value, dict) and (value.get("schema_version") == 1 and value.get("schema_version") is not True
                                    or any(isinstance(task, dict) and set(task) & {"development", "heldout", "capabilities"}
                                           for task in listed)):
        raise ValueError(_OLD_SUITE)
    if (not isinstance(value, dict) or set(value) != {"schema_version", "tasks"}
            or type(value["schema_version"]) is not int or value["schema_version"] != 2):
        raise ValueError("A task suite is an object with schema_version 2 and tasks")
    tasks = value["tasks"]
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_TASKS:
        raise ValueError("A task suite has 1 to " + str(MAX_TASKS) + " tasks")
    seen, result = {}, []
    for number, supplied in enumerate(tasks, 1):
        task = copy.deepcopy(supplied)
        required, optional = ("id", "type", "prompt", "rubric", "checks"), ("title", "fixtures")
        # A refusal says which task, which field or file, and the rule: a suite may hold 20 tasks of 40 files each.
        if not isinstance(task, dict):
            raise ValueError("Task number " + str(number) + " is no object with " + ", ".join(required))
        name = task.get("id")
        if not isinstance(name, str) or not TASK_ID.match(name):
            raise ValueError("Task number " + str(number) + ": an id is a short name of letters, digits, dot, dash and "
                             "underscore that begins with a letter or a digit" + (
                                 "; this one is not: " + str(name)[:100] if "id" in task else ", and this task has none"))
        if name.lower() in seen:
            raise ValueError("Task ids must differ, whatever the case of their letters: " + seen[name.lower()] + ", " + name)
        seen[name.lower()] = name  # ids name directories, and a file system may fold case
        missing = [key for key in required if key not in task]
        if missing:
            raise ValueError("Task " + name + " has no " + " and no ".join(missing))
        unknown = sorted(set(task) - set(required) - set(optional))
        if unknown:
            raise ValueError("Task " + name + " has a field the format does not know: " + ", ".join(map(str, unknown))
                             + " (a task has " + ", ".join(required) + ", and may have " + " and ".join(optional) + ")")
        if not isinstance(task["type"], str) or task["type"] not in TASK_TYPES:
            raise ValueError("Task " + name + ": type is one of " + ", ".join(TASK_TYPES))
        task.setdefault("title", name)
        task.setdefault("fixtures", [])
        for key, maximum in (("title", 160), ("prompt", 16000), ("rubric", 16000)):
            fault = _text_fault(task[key], maximum)
            if fault:
                raise ValueError("Task " + name + ": the " + key + " " + fault)
        total = 0
        for group in ("fixtures", "checks"):
            files = task[group]
            if not isinstance(files, list) or len(files) > 20 or (group == "checks" and not files):
                raise ValueError("Task " + name + " needs at most 20 fixtures and 1 to 20 hidden acceptance checks")
            paths = set()
            for file in files:
                kind, place = ("fixture", ".task-effort/inputs") if group == "fixtures" else ("check", ".task-effort/checks")
                if not isinstance(file, dict) or set(file) != {"path", "content"}:
                    raise ValueError("Task " + name + ": a " + kind + " is an object with path and content, and nothing else")
                try:
                    path = _fixture_path(file["path"], group)
                except ValueError:
                    raise ValueError("Task " + name + ": the path of a " + kind + " is relative and stays inside "
                                     + place + ", where the tool writes it; this one does not: "
                                     + str(file["path"])[:200]) from None
                if any(path == prior or path.startswith(prior + "/") or prior.startswith(path + "/")
                       for prior in paths):
                    raise ValueError("Task " + name + ": the path of a " + kind + " is given twice, or lies inside "
                                     "another " + kind + "'s: " + path)
                if group == "checks" and not path.endswith(".py"):
                    raise ValueError("Task " + name + ": a check is a Python script, so its path ends in .py; this "
                                     "one does not: " + path)
                if group == "checks" and designed and not CHECK_NAME.match(path.rsplit("/", 1)[-1]):
                    raise ValueError("Task " + name + ": a designed task calls its acceptance check files accept.py "
                                     "or accept_<word>.py (lower case), which no file of the repository is called")
                file["path"] = path
                paths.add(path)
                fault = _text_fault(file["content"], 131072)
                if fault:
                    raise ValueError("Task " + name + ": the content of the " + kind + " " + path + " " + fault)
                total += len(file["content"].encode())
        if total > 1024 * 1024:
            raise ValueError("Task " + name + ": fixtures and checks exceed 1 MiB")
        sent = _hidden_check_named(task)
        if sent:
            raise ValueError("Task " + name + " " + sent + "; checks are written for the judge only, after the "
                             "solver finished")
        missing = (_input_not_supplied(task) or _answer_field_demanded(task)) if designed else None
        if missing:
            raise ValueError("Task " + name + " " + missing)
        result.append({key: task[key] for key in ("id", "type", "title", "prompt", "rubric", "fixtures", "checks")})
    return {"schema_version": 2, "tasks": result}

