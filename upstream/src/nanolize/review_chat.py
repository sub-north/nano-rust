# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The capability review page's agent: one fresh, read-only agent run per message, and one for its advice.

The agent reads the capability map (with each capability's size, and what of it is kept as the
original's code or can be), the person's current selection, the capability they are looking at on
the graph, the review's planning notes and the conversation, may read the original repository, and
answers with a reply, optionally a complete new selection, and optionally a place to point the graph
at (``reply``). Asked for advice (``advise``), it reads the same and proposes a few whole selections,
each for a use it names: what to rewrite, what to leave out and what to keep as the original's. The
page applies a selection with its own planner rules and moves its own view; nothing here submits a job.

Each run leaves its prompt, its answer and its runner's output under the review's state
(``chat/<run>``); only the newest KEEP_RUNS finished ones stay.

Who may ask is the review service's to say (the same authorization as a submit). What the agent
may do is the runner's: the codex run is sandboxed read-only and reads nothing of the review's state
(the jobs, the reviews and run pages with their control tokens) nor an agent's saved sessions
(codex_boundary); an owner's adapter is trusted to be, and is told the same paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import uuid

from . import codex_boundary, effort_runner, kept_names
from .effort_schema import _runner_model
from . import prompts
from .repository import run_git

MAX_MESSAGES = 200
MAX_TEXT = 20000
RUN_TIMEOUT = 600  # seconds one answer may take (the run dashboard relays a message for a little longer)
KEEP_RUNS = 20     # finished runs whose records stay under the review's state; older ones go as new ones arrive
STALE_SECONDS = 3600  # a run without a receipt this long after it began left none (its service was killed)
MAX_PROMPT = 4 * 1024 * 1024  # what one agent run takes (effort_runner.run_agent)
_IDS = {"type": "array", "maxItems": 5000, "items": {"type": "string", "maxLength": 500}}
# A whole selection as the agent returns it: what is pinned, what is left out, and what is kept as the
# original's code (``carried``: capability ids, as a selection names them; modes.py).
_SELECTION = {"type": "object", "additionalProperties": False, "required": ["locked", "excluded", "carried"],
              "properties": {"locked": _IDS, "excluded": _IDS, "carried": _IDS}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reply", "selection", "view"],
          "properties": {"reply": {"type": "string", "maxLength": MAX_TEXT},
                         "view": {"anyOf": [{"type": "null"}, {"type": "string", "maxLength": 500}]},
                         "selection": {"anyOf": [{"type": "null"}, _SELECTION]}}}
# The agent's advice: a few whole selections, each with a name, the use it is for and what it does.
MAX_OPTIONS, MAX_TITLE, MAX_WHEN, MAX_SUMMARY = 4, 80, 300, 900
ADVICE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["options"], "properties": {"options": {
    "type": "array", "minItems": 1, "maxItems": MAX_OPTIONS, "items": {
        "type": "object", "additionalProperties": False, "required": ["title", "when", "summary", "selection"],
        "properties": {"title": {"type": "string", "maxLength": MAX_TITLE}, "when": {"type": "string", "maxLength": MAX_WHEN},
                       "summary": {"type": "string", "maxLength": MAX_SUMMARY}, "selection": _SELECTION}}}}}
ADVICE_RECORD = "advice.json"  # in a review's directory: the advice its agent gave last (the review service keeps it)
NODE_FIELDS = ("id", "label", "description", "parent", "depends_on", "required")
MAX_CANDIDATES = 40  # candidates to keep that the agent is told (keep_rule.candidates, as the page lists them)
COPY = "original"   # in a run's workspace: the original's tracked files, for an agent that cannot read them where they lie
COPY_TIMEOUT = 120  # seconds git gets to pack them


def _messages(value):
    if not isinstance(value, list) or not 0 < len(value) <= MAX_MESSAGES:
        raise ValueError("messages must be a nonempty list")
    for message in value:
        if (not isinstance(message, dict) or set(message) != {"role", "text"}
                or message["role"] not in {"user", "assistant"}
                or not isinstance(message["text"], str) or len(message["text"]) > MAX_TEXT):
            raise ValueError("each message needs a user or assistant role and a text")
    if value[-1]["role"] != "user":
        raise ValueError("the last message must be the person's")
    return value


def _selection(value):
    """The selection a page sends: ``locked`` and ``excluded`` id lists and, where the page names what
    its reader keeps as the original's code, ``carried`` (a page that says nothing of it keeps none)."""
    if not isinstance(value, dict) or set(value) - {"carried"} != {"locked", "excluded"} or not all(
            isinstance(value[key], list) and all(isinstance(item, str) for item in value[key]) for key in value):
        raise ValueError("selection must hold locked and excluded id lists")
    return {"locked": value["locked"], "excluded": value["excluded"], "carried": value.get("carried", [])}


def _capabilities(plan, names=None):
    """The capability map as the agent reads it: each node's fields, its size, and where the plan's
    manifest keeps files of it as the original's code, how much and why (``kept``: whole or part, and
    the manifest's reason), and whether its reader can still keep it so (``can_keep``: it maps a
    file an author would write). ``names``: what each capability's files name of the others
    (kept_names.named), told with a capability that names any: code that is kept as the original's
    is never edited, so what it names must stay in the selection."""
    from .capabilities import left_to_write
    manifest = plan.get("manifest") or {}
    carry, inventory = set(manifest.get("carry") or ()), plan.get("inventory")
    declared = {entry["capability"]: entry["reason"] for entry in manifest.get("carried_capabilities") or ()}
    own = manifest.get("carry_reasons") or {}
    found = []
    for node in plan["capabilities"]:
        files = node.get("files") or []
        under, left = sorted(set(files) & carry), left_to_write(files, carry, inventory)
        found.append({**{key: node.get(key) for key in NODE_FIELDS}, "tokens": node.get("own_tokens"),
                      **({"kept": {"state": "part" if left else "whole",
                                   "reason": declared.get(node["id"]) or own.get(under[0]) or "file_choice"}} if under else {}),
                      "can_keep": bool(left), **({"names": names[node["id"]]} if names and names.get(node["id"]) else {})})
    return found


_READ = {}  # what the capabilities of a review's plan name, read once for the review: {(root, manifest digest): (files, names)}


def _read_names(controller):
    """The tracked files of the review's original and what each capability's files name of the
    others (kept_names.tracked, kept_names.named), read once for a review: (files, names). Where
    the files cannot be read, an empty set and no names: the agent then goes by the source alone,
    and a selection is checked with what the plan itself lists."""
    plan = controller._plan if getattr(controller, "_plan", None) is not None else controller.plan
    key = (str(controller.root), plan.get("manifest_sha256"))
    if key not in _READ:
        try:
            files = kept_names.tracked(controller.root, controller._config.get("base_commit"))
            found = kept_names.named(controller.root, plan, files=files)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, MemoryError):
            files, found = frozenset(), {}
        while len(_READ) >= 4:
            _READ.pop(next(iter(_READ)))
        _READ[key] = (files, found)
    return _READ[key]


def _unkept(controller, planned, carried, files):
    """Which of ``carried`` cannot be kept as the original's in the selection ``planned``, since
    their files name code that it drops (kept_names.unkept); none where the check cannot be made."""
    try:
        return kept_names.unkept(kept_names.check(controller.root, planned, carried, files=files or None), carried)
    except (OSError, ValueError, KeyError, TypeError, RecursionError, MemoryError):
        return []


def _candidates(candidates):
    """What else of the original could be kept (keep_rule.candidates, as the review read them when
    it started and its page lists them): each candidate's kind, the capabilities it lies in, its
    size and the hint of what it is. Paths stay with the page; the agent reads the repository."""
    return [{key: entry.get(key) for key in ("kind", "capabilities", "files", "tokens", "hint", "by_rule") if entry.get(key) is not None}
            for entry in (candidates or [])[:MAX_CANDIDATES] if isinstance(entry, dict)]


def runner(controller):
    """The argv of the chat's agent run: read-only, and the review's own agent wherever it has one.

    A codex review answers with its own codex executable and model, in a read-only sandbox, as its
    job's controller agent does. A review whose runner is something else cannot hand its model to
    codex; when its owner gave the job's controller an agent of their own
    (controller_policy.runner_argv: a read-only adapter that takes a prompt, a schema path and a
    result path), the chat is answered by that agent too. Without one it falls back to the default
    codex run."""
    owner = controller._config["runner_argv"]
    codex = Path(owner[0]).name == "codex"
    adapter = (controller._config.get("strategy") or {}).get("runner_argv")
    if not codex and adapter:
        return list(adapter)
    model = _runner_model(owner) if codex else None  # codex cannot run another runner's model
    # A codex review's chat keeps what the owner's Codex configuration sets where the job names none,
    # as the job's other codex sessions do; the fallback for another runner stays the plain default run.
    settings = effort_runner.with_owner_defaults({"model": model}) if codex else {"model": model}
    argv = ["read-only" if part == "workspace-write" else part for part in effort_runner.default_runner(settings)]
    if codex:
        argv[0] = owner[0]
    return argv


def _copy_of_original(controller, workspace, beside):
    """The original's tracked files, as the review's commit has them, in ``workspace`` (COPY): where
    the run's agent reads the repository when it is an owner's adapter. The path, or None where
    the files could not be had (no git, no such commit, no room, too slow): the agent is then told
    the original's own path, as before.

    Before: every run was told the original's path. A codex run reads it there, in its read-only
    sandbox. An owner's adapter starts its sessions as the owner's settings say, and the settings
    the skill has its host write for Claude Code hide the original from every session (an author
    must not read it), so the chat's agent of such a review read nothing of the repository and
    answered from the capability map alone. A session's workspace is what its adapter lets it
    read, as a designer's workspace is its copy of the repository: so the copy goes there. It
    holds no history and nothing untracked, and goes when the run is over (_run)."""
    target, packed = workspace / COPY, beside / "original.tar"
    commit = controller._config.get("base_commit") or "HEAD"
    try:
        # (Git is started where every other reader of the original starts it: no hooks, nothing fetched.)
        done = run_git(Path(controller.root), "archive", "--format=tar", "-o", str(packed), commit, timeout=COPY_TIMEOUT, fetches=False)
        if done.returncode:
            return None
        target.mkdir(mode=0o700)
        with tarfile.open(packed) as archive:
            # (The files are the owner's own; the filter keeps a link or a name in them from leading out of the copy.)
            archive.extractall(target, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        return target
    except (OSError, subprocess.SubprocessError, tarfile.TarError):
        shutil.rmtree(target, ignore_errors=True)
        return None
    finally:
        try:
            packed.unlink()
        except OSError:
            pass


def _prune(root):
    """Keep the records of the newest KEEP_RUNS finished runs under ``root``.

    A run that is still answering has no receipt yet and is never touched, however many newer ones
    began meanwhile (the folder is shared by every review of one state). One that never wrote a
    receipt goes once it is older than any run can be. A record that cannot go stays."""
    finished, now = [], time.time()
    try:
        entries = [path for path in root.iterdir() if path.is_dir() and not path.is_symlink()]
    except OSError:
        return
    for path in entries:
        try:
            age = now - path.stat().st_mtime
        except OSError:
            continue
        if (path / "run" / "run.json").is_file():
            finished.append((age, path))
        elif age > STALE_SECONDS:
            shutil.rmtree(path, ignore_errors=True)
    for _, path in sorted(finished, key=lambda item: item[0])[KEEP_RUNS:]:
        shutil.rmtree(path, ignore_errors=True)


def _prompt(payload):
    """The chat's instructions, what both of the agent's tasks are told of kept code that names
    other code (review_chat.kept_names), then the review as one line of JSON."""
    return prompts.text("review_chat.prompt") + "\n\n" + prompts.text("review_chat.kept_names") + "\n" + payload


def _advice_prompt(payload):
    """The instructions of the review's advice, what both tasks are told of kept code that names
    other code, then the review as one line of JSON."""
    return prompts.text("review_chat.advice") + "\n\n" + prompts.text("review_chat.kept_names") + "\n" + payload


def reply(controller, messages, selection, focused=None, *, guard=None, candidates=None):
    """Answer the last message. Returns {"reply", "selection", "view"} or {"error"}, and with a
    selection the agent returned, where the page has to say it, ``unkept``: the capabilities taken
    out of its ``carried`` again, since their files name code that the selection drops, each with
    the capabilities it names ([{"capability", "names"}]: kept_names). Kept code is never edited,
    so such a capability is left to an author; the agent is told the rule, and this holds it.

    ``candidates``: what else of the original could be kept as it is, as the review's page lists it
    (keep_rule.candidates), for an agent that is asked what to keep so.

    ``focused`` is the capability the person is looking at on the graph, or None; an id the map
    does not have counts as None. ``view`` is where the agent points the graph: a capability id,
    "overview" or None (the page says so when it has no such capability).

    ``guard()`` may raise to end the run (the review service stops): the agent's process ends with
    it, and the exception propagates."""
    plan = controller.plan
    if focused is not None and not isinstance(focused, str):
        raise ValueError("focused must be a capability id or null")
    if focused not in {node["id"] for node in plan["capabilities"]}:
        focused = None
    notes = [note for note in (controller.budget_note, controller.freeze_note) if note]  # as the page lists them
    # And what the page says of performance acceptance, where the review has it on: for what, and the project's
    # performance claims one by one, so that a person who asks what will be measured is answered from the list.
    from .performance_claims import labels, review_notes, review_ways
    from .performance_commands import declared
    notes += review_notes(controller._config.get("performance"), labels(plan), declared(plan.get("manifest")),
                          review_ways(controller._config, plan))
    files, names = _read_names(controller)
    context = {"repository": str(controller.root), "goal": plan.get("goal"),
               "capabilities": _capabilities(plan, names),
               "kept_candidates": _candidates(candidates),
               "original_tokens": (plan.get("size_measurement") or {}).get("total_tokens"),
               "planning_notes": notes,
               "selection": _selection(selection), "focused": focused, "conversation": _messages(messages)}
    receipt, argv = _run(controller, _prompt, context, SCHEMA, guard)
    if receipt is None:  # nothing the person sent is wrong: say what is, and run nothing
        return {"error": "This review's capability map and conversation are too large for one message to the agent."}
    result = receipt.get("result")
    if receipt.get("status") != "completed" or not isinstance(result, dict):
        return {"error": _unanswered(receipt, argv)}
    chosen, off = result["selection"], []
    if isinstance(chosen, dict) and chosen.get("carried"):
        # The selection it returns, planned as a submission would plan it, and read for what its kept code names.
        # One the planner refuses is left as it is: the page applies it with its own rules and says why not.
        from .capabilities import _plan_from_inventory
        config = controller._config
        try:
            planned = _plan_from_inventory(
                controller.root, config["manifest"], config["original"]["inventory"], git_head=config["base_commit"],
                retain_percent=plan["retain_percent"], locked=chosen["locked"], excluded=chosen["excluded"], mode="rewrite",
                scope_policy="explicit", size_measurement=config["size_measurement"],
                size_target_policy=config["size_target_policy"])
            off = _unkept(controller, planned, chosen["carried"], files)
        except (ValueError, KeyError, TypeError):
            off = []
        if off:
            gone = {item["capability"] for item in off}
            chosen = {**chosen, "carried": [name for name in chosen["carried"] if name not in gone]}
    return {"reply": result["reply"], "selection": chosen, "view": result["view"], **({"unkept": off} if off else {})}


def _unanswered(receipt, argv):
    """What a person is told when a run gave no answer: how it ended, and what can be done."""
    status = "The agent did not answer (" + str(receipt.get("status")) + "). "
    if shutil.which(argv[0]) is None:  # trying again cannot help: say what is missing
        return (status + "Its command " + Path(argv[0]).name + " was not found on this machine: the chat needs "
                "the codex CLI, or a controller agent of the owner's (runner_argv in --controller-policy).")
    return status + "Please try again."


def _run(controller, instructed, context, schema, guard):
    """One read-only run of the review's agent over ``context``, answering by ``schema``: (its
    receipt, the runner's argv), or (None, argv) where the context is too large for one run (nothing
    is started). ``instructed``: what makes its prompt of the context's line (_prompt, _advice_prompt)."""
    def written(context):
        # One line for every line splitter, as a controller's context is (a message may hold U+2028).
        payload = (json.dumps(context, ensure_ascii=False)
                   .replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
        return instructed(payload)

    prompt = written(context)
    argv = runner(controller)
    if len(prompt.encode()) > MAX_PROMPT:
        return None, argv
    # Private from the first directory on, as a submit makes them: a chat may come before any job.
    controller.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = controller.state_root / "chat"
    root.mkdir(mode=0o700, exist_ok=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir(mode=0o700)
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    try:
        # The chat's agent reads the original repository, which is what it answers about, and nothing of
        # the review's state: the jobs with their baselines, the reviews and run pages with their tokens.
        # Where the original is the run's input worktree it lies in that state, among the input worktrees
        # (input_branch): that directory holds originals and nothing else, and is then left readable.
        original = os.path.realpath(controller.root)
        private = [path for path in codex_boundary.state_paths(controller.state_root)
                   if not (original + os.sep).startswith(path + os.sep)]
        # An owner's adapter reads the repository in its workspace (_copy_of_original); codex where it lies.
        copy = None if Path(argv[0]).name == "codex" else _copy_of_original(controller, workspace, directory)
        if copy is not None:
            there = written({**context, "repository": str(copy)})
            if len(there.encode()) <= MAX_PROMPT:
                prompt = there
        # The built-in codex command names its model and reasoning level: given beside it, they are on the
        # call's record (an owner's agent is recorded as that, with nothing read into it).
        receipt = effort_runner.run_agent("review_chat", workspace, prompt, schema, directory / "run",
                                          config={"runner_argv": argv, "run_timeout": RUN_TIMEOUT,
                                                  **(effort_runner.built_in_settings(argv) or {})}, guard=guard,
                                          private=private)
    finally:
        shutil.rmtree(workspace / COPY, ignore_errors=True)  # the record of a run holds no copy of the repository
        _prune(root)
    return receipt, argv


LANGUAGES = {"en": "English", "zh-CN": "Simplified Chinese"}  # the languages a page of a review is written in


def advise(controller, selection, *, language="en", guard=None, candidates=None):
    """The agent's advice for this review: a few whole selections, each for a use it names. Returns
    {"options": [...]} or {"error"}.

    One read-only run, as for a chat message, over the capability map, what is kept as the
    original's and what else could be (``candidates``), the planning notes and the selection the
    page shows now (``selection``); the agent may read the repository. Each option it returns is
    planned here as a submission would plan it, so that a page offers only what its Submit takes:
    one whose lists name an unknown capability, leave out what must stay or keep what cannot be
    kept is left out of the answer (``dropped`` counts them). An option says its ``title``,
    ``when`` it is the one to take, a ``summary`` of what it does, its ``selection`` (``locked``,
    ``excluded``, ``carried``: complete, as planned) and, counted here, how many capabilities it
    keeps of how many (``kept``, ``of``), how many it keeps as the original's (``held``), and the
    share of the capabilities' own tokens it keeps and holds (``share``, ``held_share``: percent,
    None where the plan does not measure them). ``language``: the page's (LANGUAGES), in which
    the agent writes.

    What an option keeps as the original's is read for what it names (kept_names): a capability
    whose files name code that the option drops is taken out of its ``carried`` (kept code is
    never edited, so the result would name files that are not there), and the option says which
    and what they name (``unkept``: [{"capability", "names"}]). The agent is told the rule and
    what each capability names; this holds an option to it whatever the agent answered."""
    from .capabilities import _plan_from_inventory, owner_keeps
    from .modes import carried_names
    plan = controller.plan
    if language not in LANGUAGES:
        raise ValueError("language must be one of " + ", ".join(LANGUAGES))
    notes = [note for note in (controller.budget_note, controller.freeze_note) if note]
    files, names = _read_names(controller)
    context = {"repository": str(controller.root), "goal": plan.get("goal"), "capabilities": _capabilities(plan, names),
               "kept_candidates": _candidates(candidates),
               "original_tokens": (plan.get("size_measurement") or {}).get("total_tokens"),
               "planning_notes": notes, "selection": _selection(selection), "language": LANGUAGES[language]}
    receipt, argv = _run(controller, _advice_prompt, context, ADVICE_SCHEMA, guard)
    if receipt is None:
        return {"error": "This review's capability map is too large for one request to the agent."}
    result = receipt.get("result")
    if receipt.get("status") != "completed" or not isinstance(result, dict) or not isinstance(result.get("options"), list):
        return {"error": _unanswered(receipt, argv)}
    sizes = {node["id"]: node.get("own_tokens") for node in plan["capabilities"]}
    measured = all(type(value) is int for value in sizes.values()) and sum(sizes.values()) > 0
    config, options, dropped = controller._config, [], 0
    for option in result["options"][:MAX_OPTIONS]:
        try:
            chosen = _selection(option["selection"])
            planned = _plan_from_inventory(
                controller.root, config["manifest"], config["original"]["inventory"], git_head=config["base_commit"],
                retain_percent=plan["retain_percent"], locked=chosen["locked"], excluded=chosen["excluded"], mode="rewrite",
                scope_policy="explicit", size_measurement=config["size_measurement"],
                size_target_policy=config["size_target_policy"])
            kept = set(planned["selection"]["kept"])
            owner_keeps(plan, carried_names({"carried": chosen["carried"]}))  # refuses a name the plan has not
            held = [name for name in sorted(chosen["carried"]) if name in kept]
            held = [name for name in held if any(node["id"] == name and node.get("files") for node in plan["capabilities"])]
        except (ValueError, KeyError, TypeError):
            dropped += 1
            continue
        off = _unkept(controller, planned, held, files)
        if off:
            gone = {item["capability"] for item in off}
            held = [name for name in held if name not in gone]
        share = lambda names: round(100 * sum(sizes[name] for name in names) / sum(sizes.values())) if measured else None
        options.append({"title": str(option["title"])[:MAX_TITLE], "when": str(option["when"])[:MAX_WHEN],
                        "summary": str(option["summary"])[:MAX_SUMMARY],
                        "selection": {"locked": planned["locked"], "excluded": planned["excluded"], "carried": held},
                        "kept": len(kept), "of": len(plan["capabilities"]), "held": len(held),
                        "share": share(kept), "held_share": share(held), **({"unkept": off} if off else {})})
    if not options:
        return {"error": "The agent proposed no selection this review can take. Please try again."}
    return {"options": options, **({"dropped": dropped} if dropped else {})}
