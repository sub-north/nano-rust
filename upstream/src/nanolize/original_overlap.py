# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How much of what an author wrote is the original line for line: measured, told and limited.

An author may read the original's files while it writes (source_reference), and may know the
project by heart besides: it can write the original down again. Every check then passes and
nothing was rewritten: the size and the comments are the original's. The verifier holds the
original, so it can count how much of the generated files repeats it, function by function
(code_quality.original_overlap), and say so in numbers.

The owner's setting ``original_overlap``:

    {"mode": "on", "max_percent": 40, "max_function_percent": 60, "function_lines": 8,
     "max_rewrites": 0, "exempt": ["pkg/config/defaults.py"]}

What a job runs under when its owner sets nothing (DEFAULT) tells and measures, and refuses no save:
every author call from the first is told that its files are compared and what the limits are,
every call's drafts and every save are measured and the numbers reported, and no save is refused
for them (``max_rewrites`` 0). The limits are then the marks a report flags, not a gate. An owner
who wants drafts over the limits sent back sets ``max_rewrites`` to 1 or more.

What an author is told the limits mean is what its job does (sends_back): under ``max_rewrites`` 0
that files above a limit are reported to the owner, and not to go over code that works for the
number; under 1 or more that they are sent back to be written again. An author that reads of a
refusal its job never makes spends its call on lowering a number.

- ``mode``. "on": every author call, the first one included, is told that its files are compared
  and what the limits are. "auto": every author call's drafts are measured and nothing is said
  until, as a whole, they repeat the original by more than ``max_percent``; from then on the job
  is as under "on". "off": nothing is measured for the agents.
- Once told, each author call reads how much of the drafts repeats the original and which of its
  functions do so most (feedback.original_overlap), and the controller reads the same for the
  files a call wrote and for all drafts (run_agent's result).
- A save of an author's drafts is refused (reason ``reproduces_original``) when the files written
  since the last saved candidate as a whole repeat the original by more than ``max_percent``, or
  hold a function of ``function_lines`` compared lines or more that repeats it by more than
  ``max_function_percent``. The drafts stay, and the author is told which files it is about and
  which functions to write again. Each file that by itself is over a limit is sent back at most
  ``max_rewrites`` times (never, under 0): after that it becomes part of a candidate whatever
  it measures, and the numbers are the
  owner's to read (the delivery's code-quality record). Nothing is refused when the owner's attempts, tokens or time
  leave no author call to rewrite it, nor are the drafts of a performance repair when the owner's
  limit on such repairs leaves none (the rewrite would be one more; in a controller job another
  kind of call may still follow, and it starts from those drafts), and a limit that is null
  refuses nothing. The rewrite is an
  author call like any other and uses one of the owner's attempts. When that call ends without
  anything to save and the owner's attempts allow no other, a fixed job that has no verified
  candidate yet takes the drafts that were sent back as they are and verifies them like any
  candidate (decide), so a refusal does not leave such a job without a delivery. A job that has
  a verified candidate delivers that one, as after any refused output, and a job that ran out
  of time or tokens waits for its owner, as it always did. A merge of saved candidates' files is
  refused the same way for the drafts it leaves in place: the files it copies were saved before.
- ``exempt`` names generated files that are not compared (shell patterns over their relative
  paths): files whose lines the contract dictates one by one, such as a table of default
  settings. Configuration files are never compared, and of a data table only its functions.

What is compared is function bodies and a file's other statements: not signatures, decorators,
imports, comments or docstrings, no line of fewer than eight characters and no line that only
stores a parameter under its name, nor a string literal that is, by its value, a constant the
author was told to copy unchanged (the baseline's ``docstrings_read_at_run_time``:
copied_constants). A function is compared with
the original's function of the same name at the same path and with every source line of the
original, whichever finds more, so moving, renaming or inlining code changes little. What
leaves the verifier is whole percentages, counts and the author's own paths and function names;
no line of the original and no name from it. The numbers can confirm what an author already
wrote, never supply it.

That is a Python file that parses. Any other source file (TypeScript, C, a shell script, Python
that does not parse) is compared as one whole (code_quality._units): every line of eight
characters or more but those that begin with import, from, #include, class, def, async def, @
or //, so the lines of signatures, type declarations and block comments are compared, and none
of its functions is counted or listed. The author's note, the controller's guide and the
description of start_execution_review say so, and a refusal names its files (rejection).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import prompts

REASON = "reproduces_original"   # the rejection's reason
MODES = ("auto", "on", "off")
DEFAULT = {"mode": "on", "max_percent": 40, "max_function_percent": 60, "function_lines": 8,
           "max_rewrites": 0, "exempt": []}
LISTED = 100                     # functions an author is shown, the most repeated lines first
LISTED_CALL = 8                  # and a controller, for the files of one call
NAMED = 20                       # files a refusal's message names; its record holds up to LISTED
MIN_EVIDENCE = 30                # compared lines below which a share is not stated and nothing is refused
MAX_PATTERNS = 200
UNAVAILABLE = {"status": "unavailable"}
# In a job's rewrite progress: {"active", "written": drafts author calls wrote since the last save,
# "refused": {draft: how often it was sent back}, "pending": {draft: digest} of a refusal no author call
# followed yet with "judged": what that refusal judged, "last": the drafts of the last refusal,
# "released": the refused drafts were taken as they are because no author call could follow}.
STATE = "original_overlap"


def _percent(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or not 0 < value <= 100):
        raise ValueError("original_overlap " + name + " is a percentage above 0, up to 100, or null")
    return value


def normalize(value):
    """The owner's setting as the job keeps it; None when the owner set none (the job then runs
    under DEFAULT, see setting). False and a mode's name are short for that mode with the default
    limits; an object names what differs from them and is "on" unless it says otherwise."""
    if value is None:
        return None
    if value is False:
        value = "off"
    if isinstance(value, str):
        if value not in MODES:
            raise ValueError("original_overlap is one of " + ", ".join(MODES) + ", or an object")
        return {**DEFAULT, "mode": value}
    fields = {"mode", "max_percent", "max_function_percent", "function_lines", "max_rewrites", "exempt"}
    if not isinstance(value, dict) or set(value) - fields:
        raise ValueError("original_overlap is an object with " + ", ".join(sorted(fields)))
    mode = value.get("mode", "on")
    if mode not in MODES:
        raise ValueError("original_overlap mode is one of " + ", ".join(MODES))
    lines, rewrites, exempt = (value.get("function_lines", DEFAULT["function_lines"]),
                               value.get("max_rewrites", DEFAULT["max_rewrites"]), value.get("exempt", []))
    if type(lines) is not int or not 1 <= lines <= 1000:
        raise ValueError("original_overlap function_lines is a number of lines from 1 to 1000")
    if type(rewrites) is not int or not 0 <= rewrites <= 10:
        raise ValueError("original_overlap max_rewrites is a number of refused saves from 0 to 10")
    if (not isinstance(exempt, (list, tuple)) or len(exempt) > MAX_PATTERNS
            or any(not isinstance(item, str) or not item or len(item) > 500 or "\x00" in item
                   or item.startswith(("/", "./")) or item.endswith("/") or ".." in item.split("/")
                   for item in exempt)):
        raise ValueError("original_overlap exempt lists patterns over relative file paths")
    return {"mode": mode,
            "max_percent": _percent(value.get("max_percent", DEFAULT["max_percent"]), "max_percent"),
            "max_function_percent": _percent(value.get("max_function_percent", DEFAULT["max_function_percent"]),
                                             "max_function_percent"),
            "function_lines": lines, "max_rewrites": rewrites, "exempt": sorted(set(exempt))}


def setting(config):
    """The setting a job runs under: its owner's, or DEFAULT; None when it is off."""
    wanted = (config or {}).get("original_overlap") or DEFAULT
    return None if wanted["mode"] == "off" else wanted


def _state(progress):
    return (progress or {}).get(STATE) or {}


def active(config, progress):
    """Whether the job's agents are told and its saves limited: under "on", and under "auto" once
    drafts as a whole were over the limit (observe)."""
    wanted = setting(config)
    return bool(wanted and (wanted["mode"] == "on" or _state(progress).get("active")))


def sends_back(wanted):
    """Whether the owner of the setting ``wanted`` has drafts over the limits sent back to be written
    again (``max_rewrites`` 1 or more), which is what the job's authors are then told the limits mean;
    under 0 they are told that such files are reported to the owner. It reads the setting alone: a
    job whose owner asks for it and that never comes to refuse a save (no limit set, or no author
    call left for a rewrite: gate) still says "sent back", as it always did."""
    return wanted["max_rewrites"] > 0


def triggers(config, found):
    """Whether drafts measured as ``found`` turn an "auto" job's telling and limiting on: as a whole
    they repeat the original beyond ``max_percent`` (with no limit for the whole: a function is
    beyond its own). One function alone turns nothing on: a few lines a signature dictates repeat
    the original in any project."""
    wanted = setting(config)
    if wanted is None or not _measured(found):
        return False
    total = _summary(wanted, found)
    if total["compared_lines"] < MIN_EVIDENCE:
        return False
    if wanted["max_percent"] is not None:
        return 100 * total["share"] > wanted["max_percent"]
    return wanted["max_function_percent"] is not None and bool(total["functions"])


def observe(config, progress, found):
    """Note in ``progress`` what a measurement of an author's drafts shows: under "auto", drafts
    that trigger it (triggers) turn the telling and limiting on for the rest of the job. Returns
    whether the job is active now."""
    wanted = setting(config)
    if wanted and wanted["mode"] == "auto" and not _state(progress).get("active") and triggers(config, found):
        progress[STATE] = {**_state(progress), "active": True}
    return active(config, progress)


def wrote(config, progress, names):
    """An author call that wrote the drafts ``names`` ended: in an active job they are what the next
    save judges, and a refused save has had the author call it waited for."""
    if not active(config, progress):
        return
    state = {key: value for key, value in _state(progress).items() if key not in ("pending", "judged")}
    if "written" in state:  # else nothing was saved or refused yet: every draft is judged
        state["written"] = sorted({*state["written"], *names})
    progress[STATE] = state


def undone(progress):
    """The rewrite that followed the last refusal was thrown away (another refusal put the drafts
    from before it back): the files it was asked for are judged again."""
    state = _state(progress)
    if state.get("last"):
        times = {name: count - (name in state["last"]) for name, count in state.get("refused", {}).items()}
        progress[STATE] = {**{key: value for key, value in state.items() if key != "last"},
                           "refused": {name: count for name, count in times.items() if count > 0}}


def held(progress):
    """Whether the job sent drafts back for repeating the original and has not taken them as they
    are since (released): drafts it must not lose when no author call can rewrite them any more."""
    state = _state(progress)
    return ("refused" in state or bool(state.get("pending"))) and not state.get("released")


def released(progress):
    """The drafts that were sent back are taken as they are after all (no author call can follow):
    nothing waits for a rewrite any longer, and this is done once in a job."""
    progress[STATE] = {**{key: value for key, value in _state(progress).items() if key not in ("pending", "judged")},
                       "released": True}


def waiting(progress):
    """Whether a refused save still waits for its author call."""
    return bool(_state(progress).get("pending"))


_COPIED = {}  # (a job's baseline and plan files, each with its mtime and size) -> what copied_constants reads in them


def copied_constants(config):
    """The values of the string constants the job's author was told to copy unchanged, as digests
    (docstring_examples.value_digest): those the job's baseline keeps under
    ``docstrings_read_at_run_time`` (``constants`` with ``constant_values``) that a file of a
    kept capability reads, as the index of the lent files names them (source_reference); none
    where the job has no baseline or plan, one cannot be read, or the baseline holds no value
    (one captured before the values were kept). A literal of such a value is the copy, whatever
    name and file the rewrite gives it. Baseline and plan are loaded once for as long as their
    files stay what they are (the small record that names the baseline is read each time):
    measure is called after every author call and before every save."""
    from . import source_reference, verification
    try:
        job_dir = (config or {}).get("job_dir")
        if not job_dir:
            return frozenset()
        record = json.loads((Path(job_dir) / "baseline-result.json").read_text(encoding="utf-8"))
        paths = (Path(record["original_baseline_path"]), Path(job_dir) / "plan.json")
        key = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
        values = _COPIED.get(key)
        if values is None:
            read = verification._load_baseline(paths[0]).get("docstrings_read_at_run_time")
            kept = source_reference.kept_files(json.loads(paths[1].read_text(encoding="utf-8")))
            constants, digests = (read.get("constants"), read.get("constant_values")) if isinstance(read, dict) else (None, None)
            # An entry whose readers the baseline had to cut counts as read by kept code, as in the index.
            cut = read.get("cut") if isinstance(read, dict) and isinstance(read.get("cut"), list) else ()
            if len(_COPIED) >= 4:
                _COPIED.clear()
            values = _COPIED[key] = frozenset(
                digests[name] for name, readers in constants.items()
                if isinstance(digests.get(name), str) and isinstance(readers, list) and (name in cut or any(
                    isinstance(reader, str) and reader in kept for reader in readers))
            ) if isinstance(constants, dict) and isinstance(digests, dict) else frozenset()
        return values
    except (OSError, ValueError, KeyError, TypeError, AttributeError):  # nothing is exempt, and the files are measured all the same
        return frozenset()


def measure(config, root, names):
    """code_quality.original_overlap of the generated files ``names`` in ``root`` against the job's
    reviewed original, without the constants its author was told to copy (copied_constants); None
    for a job whose setting is off, UNAVAILABLE when it cannot be measured (a measurement that
    fails refuses nothing and stops no tool)."""
    wanted = setting(config)
    if wanted is None:
        return None
    from .execution import WORKER_STOPS
    try:
        from .code_quality import original_overlap
        from .code_size import _tokenizer
        return original_overlap(root, names, config["root"], config["size_measurement"]["inventory"],
                                _tokenizer(), exempt=wanted["exempt"], constants=copied_constants(config))
    except Exception as error:  # the tokenizer, an unreadable tree, a file no parser gets through
        if isinstance(error, WORKER_STOPS):
            # The job worker's own stop (a cancellation, its deadline, its watchdog's, a hold), raised in its main
            # thread wherever that is and only once: no failure of the measurement, or the stop would be lost.
            raise
        return dict(UNAVAILABLE)


def _summary(wanted, found, names=None):
    from .code_quality import overlap_summary
    return overlap_summary(found, names, wanted["max_function_percent"], wanted["function_lines"])


def _measured(found):
    return isinstance(found, dict) and "units" in found


def exceeded(config, found, names=None):
    """Why the measurement ``found`` (of all its files, or those in ``names``) is over the owner's
    limits: "total", "functions", both, or nothing. Below MIN_EVIDENCE compared lines nothing is."""
    wanted = setting(config)
    if wanted is None or not _measured(found):
        return []
    total = _summary(wanted, found, names)
    if total["compared_lines"] < MIN_EVIDENCE:
        return []
    why = []
    if wanted["max_percent"] is not None and 100 * total["share"] > wanted["max_percent"]:
        why.append("total")
    if wanted["max_function_percent"] is not None and total["functions"]:
        why.append("functions")
    return why


def numbers(config, found, names=None, *, listed=0):
    """What an agent reads of a measurement, for all its files or those in ``names``: the share
    (``percent``; None below MIN_EVIDENCE compared lines), the compared lines, the share of comments
    and docstrings, how many functions repeat the original beyond the owner's limit for one
    function and, with ``listed``, that many functions by name: those first, then, when the whole is
    over its limit, the other functions with the most repeated lines."""
    wanted = setting(config) or DEFAULT
    if not _measured(found):
        return found
    total = _summary(wanted, found, names)
    enough = total["compared_lines"] >= MIN_EVIDENCE
    over = total["functions"] if wanted["max_function_percent"] is not None else []
    shown = list(over)
    if listed and enough and wanted["max_percent"] is not None and 100 * total["share"] > wanted["max_percent"]:
        from .code_quality import repeated_functions
        shown += [item for item in repeated_functions(found, names, wanted["function_lines"]) if item not in over]
    return {"percent": round(100 * total["share"]) if enough else None, "compared_lines": total["compared_lines"],
            "documentation_percent": total["documentation_percent"], "functions": len(over),
            **({"listed_functions": [{"path": path, "function": name, "lines": lines,
                                      "percent": round(100 * same / lines)}
                                     for path, name, lines, same in shown[:listed]]}
               if listed and shown else {})}


def _limits(wanted):
    return {"limit_percent": wanted["max_percent"], "function_limit_percent": wanted["max_function_percent"],
            "function_lines": wanted["function_lines"]}


def feedback(config, progress, found):
    """An author's feedback.original_overlap: the limits and what they mean in this job (sends_back),
    and for drafts measured as ``found`` their numbers; None while the job is not active."""
    if not active(config, progress):
        return None
    wanted = setting(config)
    return {**_limits(wanted), **(numbers(config, found, listed=LISTED) or {}),
            "note": prompts.text("author.feedback.original_overlap") + " " + (
                prompts.text("author.feedback.original_overlap_refused") if sends_back(wanted)
                else prompts.text("author.feedback.original_overlap_reported"))}


def prompt_note(config, progress):
    """What the author's prompt says once the job is active: that its files are compared, the limits,
    and what they mean in this job (sends_back); None otherwise."""
    if not active(config, progress):
        return None
    wanted = setting(config)

    def stated(limit):
        return "none" if limit is None else format(limit, "g") + " percent"
    limits = {"limit": stated(wanted["max_percent"]), "function_limit": stated(wanted["max_function_percent"]),
              "function_lines": str(wanted["function_lines"])}
    return prompts.text("author.prompt.original_overlap") + " " + (
        prompts.render("author.prompt.original_overlap_refused", **limits) if sends_back(wanted)
        else prompts.render("author.prompt.original_overlap_reported", **limits))


def _offenders(wanted, found, judged):
    """The files of ``judged`` a refusal is about: those that by themselves repeat the original beyond
    the limit for the whole, or hold a function beyond the limit for one. A stub or a file of its
    author's own code that was saved together with them is none."""
    about = []
    for name in judged:
        total = _summary(wanted, found, [name])
        if (wanted["max_percent"] is not None and total["compared_lines"]
                and 100 * total["share"] > wanted["max_percent"]) or (
                wanted["max_function_percent"] is not None and total["functions"]):
            about.append(name)
    return about


def gate(config, progress, found, drafts, possible=True, *, fresh=True):
    """The refusal of a save of drafts measured as ``found`` (``drafts``: name -> digest), or None;
    ``progress`` keeps what it decides.

    Judged are the drafts author calls wrote since the job's last saved candidate (every draft
    before the first), without those that were sent back ``max_rewrites`` times already. A
    refusal sends back the files it is about (_offenders), each at most that often, so a repair
    that touches such a file later is not refused for it again. A refused save waits for an author
    call: while the refused files are still what they were and no author call ended, any save is
    refused again and counts no further time. ``fresh`` False judges only that (a merge passes
    the drafts it leaves in place, fresh: authoring.save). Nothing is refused when no author call
    can follow (``possible``: the owner's attempts, tokens and time), since nothing could be
    rewritten then."""
    wanted = setting(config)
    if wanted is None or not _measured(found) or not active(config, progress):
        return None
    state, times = _state(progress), _state(progress).get("refused", {})
    pending = sorted(name for name, digest in state.get("pending", {}).items() if drafts.get(name) == digest)
    written = sorted(set(state["written"]) if "written" in state else set(drafts))
    # While a refusal waits, what it judged is judged again as a whole (the files it was about may be
    # too small to be judged by themselves); else what was written since the last saved candidate.
    judged = ([name for name in state.get("judged", pending) if name in drafts] if pending else
              [name for name in written if name in drafts and times.get(name, 0) < wanted["max_rewrites"]] if fresh
              else [])
    if not judged or not possible:
        return None
    refusal = rejection(config, found, judged)
    if refusal is None:
        if "pending" in state:  # within the limits now: nothing waits any longer
            progress[STATE] = {key: value for key, value in state.items() if key not in ("pending", "judged")}
        return None
    if not pending:
        about = _offenders(wanted, found, judged) or judged
        progress[STATE] = {**state, "written": written, "last": about, "judged": judged,
                           "pending": {name: drafts[name] for name in about},
                           "refused": {**times, **{name: times.get(name, 0) + 1 for name in about}}}
    return refusal


def saved(config, progress):
    """A save went through: in an active job, what author calls write from here on is the next
    save's to judge."""
    if active(config, progress):
        progress[STATE] = {**{key: value for key, value in _state(progress).items()
                              if key not in ("pending", "judged", "last")}, "written": []}


def _about(wanted, found, names=None):
    """The compared files a refusal of ``names`` (None: of every measured file) names, those that hold
    the most lines of the original first: the files that by themselves are over a limit (_offenders)
    and, where the files as a whole are over their limit and those hold less than half of the repeated
    lines, the files that hold the most of them as well, until half is named; all compared files where
    none is over a limit by itself. A refusal for functions alone names the files over a limit by
    themselves (those with the functions, and a file that alone is over max_percent): the whole is
    within its limit there, and the other files are no part of what is refused.

    Which drafts a refusal sends back is gate's and stays _offenders: this is what the author is told.
    Before, the names stood in the order of their paths and were the offenders alone. A file of one or
    two lines that an interface dictates (a module that only exports another) is over the limit by
    itself, so among many files the message's cut kept such files and dropped the ones that held the
    copied code, and where a small file alone was over the limit the files that held nearly every
    repeated line were named nowhere."""
    compared = [name for name in (found["units"] if names is None else set(names)) if name in found["units"]]
    held = {name: sum(repeated for _count, repeated in found["units"][name].values()) for name in compared}
    most = sorted(compared, key=lambda name: (-held[name], name))
    about = set(_offenders(wanted, found, compared))
    if not about:
        return most
    total = _summary(wanted, found, compared)
    whole = (wanted["max_percent"] is not None and total["compared_lines"]
             and 100 * total["share"] > wanted["max_percent"])
    named, last = sum(held[name] for name in about), None
    for name in most if whole else ():
        if name in about or not held[name]:
            continue
        if 2 * named >= sum(held.values()) and held[name] != last:  # half is named, and no file as large is left out
            break
        about.add(name)
        named, last = named + held[name], held[name]
    return [name for name in most if name in about]


def rejection(config, found, names=None):
    """The refusal of drafts measured as ``found`` (all its files, or those in ``names``), as an
    attempt's rejection.json keeps it and the author's feedback.rejected_output repeats it; None
    when they are within the owner's limits. Whether a job refuses at all is gate's.

    It names the files it is about, the most repeated lines first (``files``, _about; the message
    names the first NAMED). Before,
    it named functions alone, and a file that is not Python has none to name (it is compared as
    one whole: code_quality._units), so its author was sent back without a word on which file."""
    if not exceeded(config, found, names):
        return None
    wanted, told = setting(config), numbers(config, found, names, listed=LISTED)
    files = _about(wanted, found, names)

    def stated(limit):
        return "none" if limit is None else format(limit, "g") + " percent"
    return {"reason": REASON,
            "message": prompts.render(
                "author.feedback.overlap_rejection", percent=str(told["percent"]),
                limit=stated(wanted["max_percent"]), function_limit=stated(wanted["max_function_percent"]),
                functions=str(told["functions"]) if wanted["max_function_percent"] is not None else "no",
                listed=str(len(told.get("listed_functions", []))),
                files=", ".join(files[:NAMED]) + (" and " + str(len(files) - NAMED) + " more" if len(files) > NAMED else "")),
            **_limits(wanted), **told, "files": files[:LISTED]}


def written(before, after):
    """The drafts an author call wrote: those of ``after`` whose digest ``before`` does not have."""
    return sorted(name for name, digest in (after or {}).items() if (before or {}).get(name) != digest)


def of_call(config, progress, found, before, after, *, told=None):
    """run_agent's ``original_overlap`` once the job is active (or ``told`` says so: a workspace's
    drafts are judged by themselves): the numbers of the files one author call wrote (``before``
    and ``after`` are the drafts' digests around it) and of all drafts (``found``: their
    measurement); None otherwise."""
    if not (active(config, progress) if told is None else told) or after is None:
        return None
    return {"call": numbers(config, found, written(before, after), listed=LISTED_CALL), "drafts": numbers(config, found),
            **_limits(setting(config))}


def owner_record(config, found):
    """What a delivery keeps for its owner of the delivered candidate's measurement: the numbers
    and the limits it ran under; None when the setting is off, nothing was measured, or there are
    fewer than MIN_EVIDENCE compared lines."""
    wanted = setting(config)
    if wanted is None or not _measured(found):
        return None
    told = numbers(config, found, listed=LISTED)
    # Too little code to state a share: the record is what it was before this measure existed.
    return None if told["percent"] is None else {"mode": wanted["mode"], **_limits(wanted), **told}
