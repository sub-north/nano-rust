# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP access to the same analysis and verification functions as the CLI."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import stat
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from . import prompts
from .operations import tool_annotations

from nanolize import __version__
from nanolize.analysis import inspect_repository as _inspect_repository
from nanolize.capabilities import discover_capabilities as _discover_capabilities
from nanolize.capabilities import plan_capabilities as _plan_capabilities
from nanolize.capability_verification import capture_capability_baseline as _capture_capability_baseline
from nanolize.leaf_test_validity import requested_policy
from nanolize.repair_policy import DEFAULT_MAX_BEHAVIOR_REPAIRS, DEFAULT_MAX_OPTIMIZATION_ATTEMPTS
from nanolize.verification import capture_baseline as _capture_baseline


# What a refusal of an unknown parameter adds for the agent that sent it: where such a parameter usually comes from.
STALE_SKILL = ("If a skill of the nanolize plugin told you to pass it, the plugin's skills are older than this "
               "runtime: install the plugin again.")
LISTED = 20  # unknown parameters a refusal names, each cut to NAMED characters
NAMED = 80


class Server(MCPServer):
    """nanolize's MCP server: a call that names a parameter its tool does not have is refused.

    The protocol library drops such an argument and runs the tool without it, so a host would read
    a setting that changed nothing as one that took effect. Every other entry (the command line, a
    selection, a policy file, a job tool) refuses what it does not know; so does this one, in a job
    tool's words: the unknown parameters and the ones the tool has, so that a misspelled name is
    corrected in one round, and what to do when a skill named the parameter (STALE_SKILL). Only the
    tool's own parameters are looked at, not what an object among them holds."""

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        known = next((sorted(tool.input_schema.get("properties") or ()) for tool in await self.list_tools()
                      if tool.name == name), None)
        # An unknown tool, and arguments that are no object, are the library's to refuse.
        unknown = sorted(str(key) for key in set(arguments) - set(known)) if known is not None and arguments else []
        if unknown:
            raise ToolError(name + ": unknown parameter " + ", ".join(key[:NAMED] for key in unknown[:LISTED])
                            + " (parameters: " + (", ".join(known) or "none") + "). " + STALE_SKILL)
        return await super().call_tool(name, arguments, context)


server = Server(
    "nanolize",
    title="nanolize — simplify code with evidence",
    version=__version__,
    instructions=prompts.text("host.mcp_instructions"),
)


def _invoke(operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Expose expected core failures as actionable MCP tool errors: refusals, and a job's stop that
    an owner's operation meets (execution.JobStopped: a resume refused for the budget it lacks,
    whose words say what to add), which is no ValueError or RuntimeError."""
    try:
        return operation(*args, **kwargs)
    except (ValueError, OSError, RuntimeError) as error:
        raise ToolError(f"{type(error).__name__}: {error}") from error
    except Exception as error:
        from nanolize.execution import JobStopped  # loaded only for an error, as the tools load it
        from nanolize.scopes import UnknownRule
        if isinstance(error, (JobStopped, UnknownRule)):
            # (UnknownRule: a job whose plan another version's rule cut, met by a tool that reads its scopes,
            # on the job or on a fork of it. A refusal with its words, which name a number and no path.)
            raise ToolError(f"{type(error).__name__}: {error}") from error
        said = _refusal(error)
        if said is not None:
            # What nanolize refuses with a KeyError for a value of the call (a job nobody knows): its own sentence.
            raise ToolError(f"{type(error).__name__}: {said}") from error
        # A crash. The host is told that it is one, of what kind and where it was raised, so that it can report
        # a fault of nanolize as one; before, it got a tool's error without a word. Not the exception's own
        # words: they can hold a path of the state root or a value of a record. They stay on the server, where
        # the library logs the traceback of what is raised as a crash, as it does for one it wraps itself.
        raise UnexpectedToolError("Unexpected failure inside nanolize (a fault of nanolize, not of the call): "
                                  + _where(error)) from error


def _raised(error):
    """The innermost frame of ``error``'s traceback, or None."""
    import traceback
    frames = traceback.extract_tb(error.__traceback__)
    return frames[-1] if frames else None


def _where(error):
    """What kind of failure ``error`` is and where it was raised, for one no tool expects: the
    exception's type, and the file's own name, the line and the function of the innermost frame.
    Never the exception's words."""
    last = _raised(error)
    return type(error).__name__ + (f" (at {Path(last.filename).name} line {last.lineno}, in {last.name})" if last else "")


def _refusal(error):
    """The sentence of a KeyError that nanolize raised on purpose for a value of the call
    (execution's "Unknown job ID"), or None. Such a one has a sentence for its one argument (words
    with a space between them, no path) and was raised by a ``raise`` statement of nanolize's own
    code. A lookup that failed has its key there, and the line it failed at raises nothing: that
    one is a fault of nanolize."""
    if not isinstance(error, KeyError) or len(error.args) != 1 or not isinstance(error.args[0], str):
        return None
    said, last = error.args[0].strip(), _raised(error)
    if " " not in said or any(mark in said for mark in "/\\\x00\n"):
        return None
    own = Path(__file__).resolve().parent
    if last is None or not (last.line or "").startswith("raise ") or own not in Path(last.filename).resolve().parents:
        return None
    return said


MAX_OBJECT_BYTES = 256 * 1024 * 1024  # of a manifest or plan given as a file (a large project's plan is 9 MB)
ANSWER_PART_BYTES = 4096  # a part of a plan larger than this is left out of an answer that names the plan's file
ANSWER_COLLECTION_BYTES = 1024  # and a collection (_brief) larger than this: its entries are short one by one
ANSWER_FEW = 8  # an object of more entries than this, all of them objects, is a collection (a plan's inventory)
# The lists of a plan that ask its host for work: checks to adapt, selected capabilities without a check, warnings.
# They are no collections for an answer (a part's own limit holds), and its summary counts each (_plan_counts).
ANSWER_WORK = ("checks.needs_adaptation", "unverified_capabilities", "warnings")
AUDIT_ATTENTION = 20  # the checks an audit's answer lists by name; its summary counts every one
# A discovery's lists that grow with the repository (one entry for a file, an import, a symbol, a risk): what an
# answer that names a file counts. And the two of them that hold the rows of TypeScript and JavaScript files,
# with how many such rows an answer without a file lists: the whole answer of a repository of 4,000 source files
# was 10 MB, nine tenths of it those rows, and no host's connection carried it. Whatever else a discovery
# lists is in such an answer whole, as it always was.
DISCOVERY_LISTS = ("inventory", "tool_files", "test_files", "groups", "evidence", "static_evidence.symbols",
                   "static_evidence.imports", "static_evidence.registrations", "entrypoints.candidates", "import_risks")
DISCOVERY_CUT = ("static_evidence.imports", "import_risks")
DISCOVERY_LISTED = 1000


def _object(value: Any, path: str | None, name: str, required: bool = True) -> Any:
    """An object a tool takes as itself or as the JSON file ``path``, never both.

    A host agent passes an argument by writing it out, and a real project's manifest or plan is
    too large for that (hundreds of kilobytes), so every tool that takes one also takes
    ``<name>_path``: an ordinary file of at most MAX_OBJECT_BYTES that holds one JSON object,
    read as untrusted input (no duplicate key, no number that is none). None when neither is
    given and the object is not required. An answer that left parts out (_brief) is no object to
    pass on: it is refused with what to pass instead."""
    from .records import loads_strict
    if value is not None and path is not None:
        raise ToolError(f"ValueError: give {name} or {name}_path, not both")
    if path is not None:
        try:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("it must name a file")
            target = Path(path).expanduser()
            status = os.stat(target)
            if not stat.S_ISREG(status.st_mode) or status.st_size > MAX_OBJECT_BYTES:
                raise ValueError(f"it must be an ordinary file of at most {MAX_OBJECT_BYTES} bytes")
            value = loads_strict(target.read_bytes())
        except (OSError, ValueError) as error:
            raise ToolError(f"{type(error).__name__}: {name}_path: {error}") from error
        if not isinstance(value, dict):
            raise ToolError(f"ValueError: {name}_path must hold a JSON object")
    if isinstance(value, dict) and isinstance(value.get("left_out"), list):
        raise ToolError(f"ValueError: this {name} is an answer that left parts out (left_out); "
                        f"pass the file that holds the whole {name} as {name}_path")
    if value is None and required:
        raise ToolError(f"ValueError: {name} or {name}_path is required")
    return value


def _plan_destination(output: str, repository: str, what: str = "Plan") -> Path:
    """Where a plan is written: a new .json file outside the repository or under its .nanolize
    directory (elsewhere in the repository it would be a file of the next plan). Asked before the
    plan is made, so that a place that will not do leaves nothing written. ``what`` names what is
    written where it is no plan (a discovery)."""
    destination = Path(output).expanduser().absolute()
    if destination.suffix.lower() != ".json":
        raise ValueError(what + " output must be a new .json file")
    if destination.exists() or destination.is_symlink():
        raise ValueError(what + " output already exists; choose a new path")
    root, resolved = Path(repository).expanduser().resolve(), destination.resolve()
    if resolved.is_relative_to(root) and not resolved.is_relative_to(root / ".nanolize"):
        raise ValueError("Write the " + what.lower() + " outside the target repository or inside its .nanolize directory")
    return destination


def _brief(plan: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``plan`` without what grows with the project, and the names of what was left out: a part
    whose JSON is longer than ANSWER_PART_BYTES, or such an entry of a part that is an object
    (named ``part.entry``). A collection, which is a list or an object of more than ANSWER_FEW
    entries that are all objects (the inventory: one entry for a file), is kept or left out
    whole, and left out above ANSWER_COLLECTION_BYTES: measured entry by entry, the inventory
    of a small project stayed in the answer with every file, and so did every list of ids.
    An object part that is still longer than a part may be without its long entries is left
    out whole. The lists that ask the host for work (ANSWER_WORK) are no collections: a host
    acts on their entries, so they stay while a part's own limit holds them, as they did
    before there was a rule for collections, and such a list is not weighed with the rest of
    its part. What stays says how the planning went: its status, the selection's numbers, the
    digests."""
    def size(value):
        return len(json.dumps(value, ensure_ascii=False))

    def collection(name, value):
        return name not in ANSWER_WORK and (isinstance(value, list) or (
            isinstance(value, dict) and len(value) > ANSWER_FEW and all(isinstance(item, dict) for item in value.values())))

    def fits(name, value):
        return size(value) <= (ANSWER_COLLECTION_BYTES if collection(name, value) else ANSWER_PART_BYTES)

    answer, left = {}, []
    for key, value in plan.items():
        if isinstance(value, dict) and not collection(key, value):
            kept = {name: item for name, item in value.items() if fits(key + "." + name, item)}
            # A work list has its own limit: it is not weighed with the rest of its part.
            rest = {name: item for name, item in kept.items() if key + "." + name not in ANSWER_WORK}
            if size(rest) <= ANSWER_PART_BYTES:
                answer[key] = kept
                left += [key + "." + name for name in value if name not in kept]
            else:
                left.append(key)
        elif fits(key, value):
            answer[key] = value
        else:
            left.append(key)
    return answer, left


def _plan_counts(plan: dict[str, Any]) -> dict[str, int | None]:
    """How many of each thing a plan holds whose list an answer may leave out, so that a host can
    still report them: capabilities, the selection's kept and removed ones and its retained
    files, the files of the inventory and the manifest's checks; and how much work the plan
    asks for: the checks to adapt, the retired ones, the selected capabilities without a check
    and the warnings. None where the plan has no such part. The other parts an answer may
    leave out (steps, limitations, tables of the size measurement) are read from the file."""
    def count(*keys):
        value: Any = plan
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return len(value) if isinstance(value, (list, dict)) else None

    return {"capabilities": count("capabilities"), "kept": count("selection", "kept"),
            "removed": count("selection", "removed"), "retained_files": count("selection", "retained_files"),
            "inventory_files": count("inventory"), "checks": count("manifest", "checks"),
            "checks_needing_adaptation": count("checks", "needs_adaptation"), "retired_checks": count("checks", "retired"),
            "unverified_capabilities": count("unverified_capabilities"), "warnings": count("warnings")}


def _plan_file(plan: dict[str, Any], destination: Path) -> dict[str, Any]:
    """Write ``plan`` to ``destination`` (_plan_destination); returns the plan without its large
    parts (_brief), counts of what those parts hold (summary: _plan_counts), the file's path
    (plan_path) and the names of what the answer leaves out (left_out). The file holds the
    whole plan, and a later tool takes it by its path."""
    from .verification import _write_json
    try:
        _write_json(destination, plan)
    except ValueError as error:
        raise ValueError("Plan output already exists; choose a new path") from error
    answer, left = _brief(plan)
    return {**answer, "summary": _plan_counts(plan), "plan_path": str(destination), "left_out": left}


def _discovery_lists(found: dict[str, Any]) -> dict[str, Any]:
    """The lists of a discovery that grow with the repository (DISCOVERY_LISTS), by their names."""
    lists = {}
    for name in DISCOVERY_LISTS:
        part, _, entry = name.partition(".")
        value = found.get(part)
        value = value.get(entry) if entry and isinstance(value, dict) else None if entry else value
        if isinstance(value, (list, dict)):
            lists[name] = value
    return lists


def _of_node(item: Any) -> bool:
    """Whether an entry of a discovery's import rows or import risks is of a TypeScript or
    JavaScript file: a row of the import table of such files (it says ``how`` the statement is
    written, which no Python row does), the risk of such a row, or a file that may import more."""
    return isinstance(item, dict) and ("how" in item or item.get("kind") == "may_import_more")


def _discovery_cut(found: dict[str, Any]) -> dict[str, Any]:
    """What discover_capabilities answers of ``found`` (capabilities.discover_capabilities)
    without a file: the discovery itself, with the entries of TypeScript and JavaScript files
    among its import rows and its import risks (DISCOVERY_CUT, _of_node) cut to the first
    DISCOVERY_LISTED of each list. ``cut`` then says so: how many are listed, how many such
    entries each list holds (``of``), and that ``output`` writes the whole. Every other entry
    and every other list is there whatever its size, so a Python project gets the answer it
    always got; and a discovery with no more such entries is answered as it is, without the word."""
    answer, cut = found, {}
    for name, value in _discovery_lists(found).items():
        node = [index for index, item in enumerate(value) if _of_node(item)] if name in DISCOVERY_CUT else []
        if len(node) > DISCOVERY_LISTED:
            beyond = set(node[DISCOVERY_LISTED:])
            short = [item for index, item in enumerate(value) if index not in beyond]
            part, _, entry = name.partition(".")
            answer = {**answer, part: {**answer[part], entry: short} if entry else short}
            cut[name] = len(node)
    if not cut:
        return found
    return {**answer, "cut": {
        "listed": DISCOVERY_LISTED, "of": cut,
        "note": "These lists hold more entries of TypeScript and JavaScript files than an answer lists, and those "
                "are cut to their first %d; every other entry is there. Call again with output, a new .json "
                "file, to have the whole discovery written there." % DISCOVERY_LISTED}}


def _discovery_file(found: dict[str, Any], destination: Path) -> dict[str, Any]:
    """Write the discovery ``found`` to ``destination`` (_plan_destination); returns it without
    what grows with the repository (_brief, as a plan's answer is made), the number of entries
    of each of its lists (summary), the file's path (output_path) and the names of what the
    answer leaves out (left_out). The file holds the whole discovery."""
    from .verification import _write_json
    try:
        _write_json(destination, found)
    except ValueError as error:
        raise ValueError("Discovery output already exists; choose a new path") from error
    answer, left = _brief(found)
    return {**answer, "summary": {name: len(value) for name, value in _discovery_lists(found).items()},
            "output_path": str(destination), "left_out": left}


def _audit_answer(audit: dict[str, Any], check: str | None = None) -> dict[str, Any]:
    """What audit_check_scope answers of ``audit`` (check_scope.inspect_check_scope): everything
    but its rows. The audit lists one row for every import statement of every test node, most of
    them imports of the standard library; for a small project that was nine tenths of an answer
    which had nothing to report. A host acts on the status and the issues, which stay whole, on
    counts (summary) and on the checks to look at, by name (attention): those an issue names,
    then those that were not inspected, at most AUDIT_ATTENTION of them (summary.attention
    counts all). ``check`` names one check whose row is added as the audit has it. The audit
    itself is what it was: baselines embed it, and ``nanolize scope-audit`` prints it whole."""
    rows = audit["checks"]
    named: dict[str, list[str]] = {}
    for issue in audit["issues"]:
        named.setdefault(issue.get("check"), []).append(issue["code"])

    def brief(row):
        return {"name": row["name"], "status": row.get("status"), "issues": named.get(row["name"], []),
                "test_nodes": len(row["test_nodes"]), "imports": len(row["imports"]),
                "retired_capabilities": sorted({name for found in row["imports"] for name in found["retired_capabilities"]})}

    attention = ([row for row in rows if row["name"] in named]
                 + [row for row in rows if row["name"] not in named and row.get("status") != "inspected"])
    statuses = [row.get("status") for row in rows]
    answer = {
        **{key: audit[key] for key in ("schema_version", "operation", "status")},
        "summary": {"checks": len(rows),
                    **{status: statuses.count(status) for status in ("inspected", "not_inspected", "invalid")},
                    "test_nodes": sum(len(row["test_nodes"]) for row in rows),
                    "imports": sum(len(row["imports"]) for row in rows),
                    "imports_of_retired_source": sum(bool(found["retired_capabilities"])
                                                     for row in rows for found in row["imports"]),
                    "attention": len(attention)},
        "issues": audit["issues"], "attention": [brief(row) for row in attention[:AUDIT_ATTENTION]],
        "limitations": audit["limitations"], "left_out": ["checks"]}
    if check is not None:
        found = [row for row in rows if row["name"] == check]
        if not found:
            raise ValueError("check names no check of this plan: " + str(check)[:120])
        answer["check"] = found[0]
    return answer


@server.tool(annotations=tool_annotations("inspect_repository"), structured_output=True)
def inspect_repository(path: str, scope: str = ".", limit: int = 20) -> dict[str, Any]:
    """Inspect a local source scope for candidates without executing project code.

    warnings name what the reading of the repository is incomplete for; notes, when
    present, what it noted and did not stop for (a file of a test's data that does not
    parse, a link to a directory that is kept as a link), one line for each kind.
    """
    return _invoke(_inspect_repository, path, scope=scope, limit=limit)


@server.tool(annotations=tool_annotations("capture_baseline"), structured_output=True)
def capture_baseline(
    path: str,
    checks: list[dict[str, Any]],
    output: str | None = None,
    scope: str = ".",
    allow_execution: bool = False,
) -> dict[str, Any]:
    """Record original sources and explicit checks before refactoring.

    Each check has a unique name and an argv list. Optional compare is "exit" or
    "output"; optional stdin is a string and timeout is a positive number of
    seconds, at most 3600. Commands may modify files or access the network as the
    current user. Execution requires allow_execution=True for checks within the
    user's authorized scope. This tool does not sandbox them or add an implicit shell.
    """
    return _invoke(
        _capture_baseline,
        path,
        checks=checks,
        output=output,
        scope=scope,
        allow_execution=allow_execution,
    )


@server.tool(annotations=tool_annotations("verify_repository"), structured_output=True)
def verify_repository(
    path: str, baseline_path: str, allow_execution: bool = False,
    auto_repair: bool = True, runner_argv: list[str] | None = None,
    repair_state_root: str | None = None, max_attempts: int | None = None,
    job_timeout: float = 7200, runner_timeout: float = 3600,
) -> dict[str, Any]:
    """Compare a revision with original evidence and rerun its authorized checks.

    Original check definitions and test sources are retained in the baseline;
    passing checks do not prove all possible behavior is preserved. Explicit
    commands run with the caller's permissions when allow_execution=True.
    """
    from .standalone_repair import verify_and_repair
    return _invoke(verify_and_repair, "repository", path, baseline_path,
        allow_execution=allow_execution, auto_repair=auto_repair, runner_argv=runner_argv,
        repair_state_root=repair_state_root, max_attempts=max_attempts,
        job_timeout=job_timeout, runner_timeout=runner_timeout)


@server.tool(annotations=tool_annotations("discover_capabilities"), structured_output=True)
def discover_capabilities(path: str, entrypoints: list[str] | None = None, output: str | None = None) -> dict[str, Any]:
    """Read source/test inventories and project promises without running code.

    The host agent must turn this evidence into a meaningful capability manifest;
    directory groups are not inferred user capabilities or importance scores.
    warnings name what the reading of the repository is incomplete for; notes, when
    present, what it noted and did not stop for, one line for each kind of note.
    The answer grows with the repository: its inventory, its test files, the rows of its
    imports (static_evidence.imports, also of TypeScript and JavaScript files), its import
    risks. output names a new .json file, outside the repository or under its .nanolize
    directory: the whole discovery is written there, and the answer names the file
    (output_path), counts the entries of each such list (summary) and leaves out the parts
    that grow with the project (left_out names them; read them from the file). Pass it for
    anything but a small project. Without output the entries of TypeScript and JavaScript
    files among static_evidence.imports and among import_risks are cut to the first 1000 of
    each list, and cut then says so: listed, of (how many such entries each of the two lists
    holds) and note; every other part of the answer is whole whatever its size. An answer
    without cut and without left_out is the whole discovery.
    """
    destination = None if output is None else _invoke(_plan_destination, output, path, "Discovery")
    found = _invoke(_discover_capabilities, path, entrypoints=entrypoints)
    return _discovery_cut(found) if destination is None else _invoke(_discovery_file, found, destination)


@server.tool(annotations=tool_annotations("plan_capabilities"), structured_output=True)
def plan_capabilities(
    path: str,
    manifest: dict[str, Any] | None = None,
    retain_percent: float = 50,
    locked: list[str] | None = None,
    excluded: list[str] | None = None,
    html_output: str | None = None,
    scope_preset: str | None = None,
    manifest_path: str | None = None,
    plan_output: str | None = None,
    state_root: str | None = None,
) -> dict[str, Any]:
    """Choose graph scope and an independent source/configuration token target.

    Default to the required usable core and its dependencies. scope_preset="all"
    selects everything without marking optional capabilities required. Explicit
    excluded lists preserve custom/saved choices; [] explicitly selects all.
    Pins and true foundations keep their dependencies. Presets remain editable.
    The percentage targets total source and configuration tokens, measured with
    the same pinned tokenizer in both versions, and never removes functionality.
    Line counts are informational. Map all source before executing a rewrite.
    A local standalone interactive tree is written only when html_output is given.
    Planning never executes checks or deletes source. The host agent performs
    authorized edits after freezing the selected contract with a scoped baseline.
    A manifest of a Python project that declares no external contract (no surface
    or interface) is planned as before, and the result says so in notice: convert
    it with propose_contract first unless the original's structure is to be kept.
    For a manifest that declares one, notice names the selected external
    capabilities that state their contract in words only and that no retained
    check covers: a designed test can enter a capability only through entries
    written as Public callable|class|name dotted.name or Program path/to/file.py
    where its source is Python (Public name pkg.__version__), and as Export name
    of path/to/file.ts where it is TypeScript or JavaScript (Export parse of
    src/index.ts; a Program entry of such a file lets no designed test in), so
    give each an entry in the form of its source or a check, or make it internal.
    A leaf of C, C++, Rust or Go source whose own source the job's build shell
    builds is not named: the job designs tests of its own language for it, which
    enter by no entry (the toolchain is not asked: where it is missing for the
    job, such a leaf is asked for pytest files and is not named either). Whether
    a shell builds the leaf's own source is asked of a sources shell alone: under
    a cmake shell every leaf of C or C++ source counts as built, since which
    files that shell builds is known only once the tree is configured, and a
    build shell of Rust or of Go takes every leaf of that language out of the
    list, whichever crate or module holds its files. Without a build shell such
    a leaf is named like any other, and so is a leaf of C or C++ source none of
    whose source files a sources shell holds in its patterns (a leaf of headers
    alone counts as built): a job with a pytest command asks it for pytest files, which
    enter through the Public and Program entries alone, so declare a build shell
    that builds its source in the manifest (build_shells) or give it a check or,
    where the job has a pytest command, such an entry of a name its users reach
    from Python, after which it is no longer named; where no shell can be
    declared (a Rust crate that builds only a cdylib), the check or that entry
    is the way. A job without a pytest command asks nobody for tests of such a
    leaf: there an entry takes it off the list and gives it no test, and the
    notice offers none where the plan shows no such command (no retained check
    starts pytest, no selected capability holds Python source). A leaf that owns
    a Python script beside its Rust or Go source is a
    Python leaf, and named, until the manifest names the shell, which makes it a
    leaf of its other language where Python is less than a tenth of its own
    source; with a tenth or more it stays a Python leaf, and named. The shell is
    read as the job reads it where planning has the repository: the manifest's
    entry, else the Cargo.toml or go.mod at the project's top, and where that
    file gives the job no shell (such a crate, or a workspace without a package
    of its own) the leaf is named.
    Give the manifest itself or manifest_path, a JSON file that holds it (a real project's
    manifest is too large to pass as an argument). plan_output writes the whole plan to a new
    .json file, outside the repository or under its .nanolize directory; the answer then names
    it (plan_path) and leaves out the parts of the plan that grow with the project (left_out
    names them: a long part, and every list or table of files that is not short; read such a
    part from the file). summary counts capabilities, kept, removed, retained_files,
    inventory_files and checks, and what the plan asks its host to do: checks_needing_adaptation,
    retired_checks, unverified_capabilities and warnings; the lists of the checks to adapt, the
    capabilities without a check and the warnings stay in the answer unless they are long.
    Later tools take that file as plan_path, never the answer itself.
    scope_check, beside the plan, is the scope check of this selection: what its kept part still
    asks of what it leaves out, found from the plan, nanolize's own import table and, when
    state_root names the run's state directory and build_code_index has put a current structure
    index there, that index. Read it after the first manifest, before the contract conversion,
    and correct the manifest there (a planned draft manifest is checked like any other), and
    again after the real plan. Its classes: kept_uses_removed (a kept file uses a file only
    removed capabilities own: with the switch on block a Submit is refused for it; a finding
    marked guarded, whose every import stands under TYPE_CHECKING or in a try that catches the
    failed import, is code written to stand without the target: leave it, it refuses nothing),
    init_imports_removed_module and init_reexports_removed (a kept package's __init__.py imports
    a removed module whole, or re-exports its names), runs_at_import (what a removed module that
    kept code imports, whole, by a star or by names, runs when it is imported: its
    registrations), undeclared_dependencies (kept capabilities that reference each other without
    depends_on. A depends_on makes its target part of every selection that keeps the source, so
    of every selection when the source is required: declare one where the source's author has to
    read the target's files, not for a pair marked init_only, which is a re-export in an
    __init__.py, and not both ways for a pair marked mutual), interface_gaps, hints (references
    matched by name only: for information, never a reason to block), unreachable_resources
    (configuration and data files no route brings into a candidate, and which of them kept code
    or kept tests name: add those to the manifest's carry list), bind_missing, and readiness,
    which a review fills when it starts. index says whether a structure index was read, and
    without_index names the classes that are missing or have less without one. The answer lists
    the first findings of each class with the counts of them all, and left_out names the classes
    that hold more; with state_root the whole report is written into that state directory, which
    job sessions cannot read (scope_check.path names the file: scope-checks/<the first 16 hex
    digits of the plan's digest>.json), and without one it is written nowhere, which
    scope_check.not_written says (so it does for a state directory that lies in the repository,
    and where the file could not be written). status "unavailable" says the check could not be made, and the plan
    stands. Nothing of the check is part of the plan. A page written with html_output holds
    the check as it shows it, in classes and counts: no finding, no hint and no path of the
    report.
    unmeasured_files, beside the plan when there are any, names the original's files whose size
    cannot be measured: they are not text and of no kind that is left out as a binary asset
    (an image, a font, a compiled object), or they hold more text than a measurement reads.
    count and bytes are of all of them; files lists the first twenty, the largest first, each
    with its path and bytes (more: how many the list leaves out). A Submit of a review of this
    plan is refused while they are in it (consequence), so act now, before a review is started:
    name them in the manifest's carry list and plan again, or remove them from the tree
    (ways_out). A file that is a symbolic link says link: a link cannot be carried, and carrying
    the file it points at does not clear it, so it is the owner's to replace by that file or to
    remove (the last of ways_out). The field is no part of the plan.
    """
    manifest = _object(manifest, manifest_path, "manifest")
    destination = None if plan_output is None else _invoke(_plan_destination, plan_output, path)
    plan = _invoke(_plan_capabilities, path, manifest, retain_percent, locked, excluded, scope_preset=scope_preset)
    result = plan if destination is None else _invoke(_plan_file, plan, destination)
    # The scope check is made before the page is written, so that the page of a plan holds the check of
    # that plan. The page holds it as it shows it and nothing more: the classes and their counts
    # (scope_check.public), not the findings the answer lists, a hint or the report file's path. A page
    # is a file a person may pass on.
    from . import scope_check
    checked = scope_check.attach(path, plan, state_root)
    if html_output is not None:
        from .viewer import write_capability_view

        # A check that could not be made is said in the answer; the page is then the plan's alone, as it was.
        shown = {**plan, "scope_check": scope_check.public(checked)} if "counts" in checked else plan
        result = {**result, "html_path": _invoke(write_capability_view, shown, html_output)}
    # Beside the plan like html_path: the plan itself, its digests and what a later tool takes back as
    # the plan are the same with it and without (capability_verification.PRESENTATION).
    result = {**result, "scope_check": checked}
    # And the files whose size cannot be measured, with what a Submit says of them and the ways out: said
    # here, where the manifest can still be corrected without a review to stop. Beside the plan too.
    from .code_size import unmeasured_files
    unmeasured = unmeasured_files(plan["size_measurement"])
    if unmeasured:
        result = {**result, "unmeasured_files": unmeasured}
    # Beside the plan and first, where it is read: the plan itself, its digests and what a later
    # tool takes back as the plan are the same with it and without (it is dropped like html_path).
    from .graph_contract import notice
    note = notice(plan)
    return {"notice": note, **result} if note else result


@server.tool(annotations=tool_annotations("propose_contract"), structured_output=True)
def propose_contract(path: str, manifest_path: str, output_path: str, keep_checks: bool = False,
                     carry: bool | list[str] | str = True, recover: bool = True, accept_proposed: bool = False,
                     inputs: list[str] | list[list[str]] | None = None) -> dict[str, Any]:
    """Write a graph-contract manifest from a capability manifest (nanolize contract-propose).

    Each capability that declares no surface or interface gets its external contract proposed
    from the Python source, read without running it; the detailed knowledge library and the
    checks' references into it are left out, so the rewrite is held to the external contract
    and not to the original's structure. Checks whose test files use project names outside
    that contract, or are certainly coupled to private structure, are left out unless
    keep_checks; the capabilities they covered get tests from the test design at freeze.
    A left-out check is taken apart by test function unless recover is false: its tests that use
    the external contract alone are written, as they stand, into a new test file beside the
    original one (test_nanolize_recovered_<name>.py), which the new manifest runs as a contract
    check of its own. This is the one thing the tool writes into the repository at path, and it
    writes it only where path is checked out on the run's input branch (open_input_branch: call
    that first and convert with the path it names). On any other branch nothing is written or
    committed, the checks leave whole, and recovery_skipped says so. A job
    runs from a commit, so commit exactly the files the report lists under recovered_files.commit
    (recovered_files.command is the one command for it, on the input branch that is checked out
    there, or call open_input_branch with commit set to that list;
    where no author or committer is set for the repository, in its or the account's configuration
    or the environment, it names nanolize for it, never an identity Git would compose from the
    account's and the host's names, and
    recovered_files.commit_identity says whose commit it is) before planning and submitting;
    plan nothing until that command succeeded. recovered_files.discard is the command that
    takes those files back for an owner who declines the commit. With no input branch checked
    out (a branch of the user's, a detached HEAD, a folder that is no repository) nothing is
    written: what the commit already holds is recovered, and where a file would have to be
    committed nothing is, which
    recovery_skipped says. A test file that differs from the commit or is in none is not taken
    apart (recovery_skipped_files: uncommitted_changes; its tests stay unverified until the change
    is committed or discarded and the conversion runs again), nor is a check whose -k, -m or
    --deselect selection cannot be read statically (recovery_skipped_checks); tests a check's own
    selection leaves out are recorded as deselected. The tool never writes over a file it
    did not write, looks at output_path before it converts, and leaves the repository as it
    was whenever it refuses. checks_split says where the tests of each left-out
    check went, and the new manifest's original_checks holds every such test with its
    disposition: those with "migrate" still need a test written another way.
    proposed_without_evidence in the report is a proposal of another kind, kept apart: where
    nothing shows which names of a package its users rely on (no __all__ of it lists a name, no
    Python file outside the production source uses one, no check written into the manifest
    takes one, and no capability of it has a contract its owner declared), every capability of
    the package is internal and no test can be designed for it, which is what a repository
    without tests usually looks like. The report then lists, by capability, the names the
    package's public modules define themselves (no leading underscore, nothing they import; a
    __main__ module as a program; modules of the package only, so no test module, setup.py,
    docs/conf.py, example or script), with entries (how many are listed) and left_out (how many
    were not, for want of room; with entries 0, nothing could be listed). Nothing says that any
    of them is relied on, and helper functions may be among them: each accepted entry is kept by
    the rewrite and gets tests designed for it. Read them against what the project documents. To
    accept the whole proposal, convert again with accept_proposed=True and a new output_path,
    from the manifest you converted or from the one that conversion wrote (either takes it):
    those capabilities are then external, marked interface_proposed in the manifest, and
    planning and the review say which they are (notice, which names every such capability of
    the manifest, and the page in a line of its notes and beside the entries). The report then
    says what was written: accepted (false where nothing was), accepted_capabilities and
    accepted_entries. To accept some, write those entries into the manifest yourself; to drop
    the proposal, do nothing. It is never made for a package of which something shows the
    surface.
    Python files that are almost only literal data are added to the manifest's carry list (the
    verifier puts them into every candidate unchanged and no side of the size comparison counts
    them) unless carry is false; the report's carried names them with their share.
    carry may instead be a list, the user's entry option carry=: each item is "auto" or a path of
    the repository (a file, or a folder for every file below it that is no test). The files are
    added to the manifest's carry, a capability that is wholly kept then is declared under
    carried_capabilities (owner_choice for a path, kept_by_rule for auto), and a path that matches
    nothing is refused. "auto" is the rule that finds device kernel code: a compiled extension
    whose device source (.cu, .cuh, .metal, .cl, .ocl) is at least a quarter of it, as a whole,
    with a build file that is itself a declared input below the top of the repository; the device
    files alone of an extension below a quarter; Python files that are half or more kernel code
    for a device; never a test file. It knows an extension by inputs: the paths the preparation
    recipes declare they build from (the "inputs" of prepare_checks), which you pass here, one
    list for each recipe (the paths of one recipe are one extension; a flat list is one
    recipe's). Where no input is declared, or one is no path or names nothing, the report says
    so under carry_notes: pass those sentences on. The
    report's carried then also has share_of_source and by_reason. Whether carry is given or not,
    carry_candidates lists what else could be carried, each with paths (what to type after
    carry=), files, tokens, kind, by_rule, capabilities and hint: device_kernel with by_rule true
    is what carry=auto would keep; compiled (an extension without device source, compiled code
    under no declared input), processor_kernel (numba without .cuda, Cython's pure mode) and
    hinted (a decorator of a library no table knows covers half of a file: read one such file,
    and when its decorated functions are kernels pass its paths beside "auto") are kept only by
    the owner's word; data_table is a file that is partly data (its share under
    carry_candidate_shares).
    The new manifest is written to output_path, never over an existing file; the manifest at
    manifest_path is not changed. Returns the report. Read it before planning: checks_left_out,
    checks_not_inspected, external_capabilities_without_check,
    internal_capabilities_not_reached, unresolved_exports, truncated, carried and carry_candidates
    say what was cut, kept unseen or left for the owner. Settings and their defaults, registered
    names, file formats and messages users rely on are not found by reading names: add them to
    the capability's interface in plain words.
    """
    from .cli_workflow import propose_contract_manifest as operation
    # One parameter for both: false switches the carrying of pure data off, a list (or one word) is the owner's
    # keep list. The operation tells them apart, so that what it refuses is said like its other refusals.
    return _invoke(operation, path, manifest_path, output_path, keep_checks=keep_checks, carry=carry,
                   recover=recover, accept_proposed=accept_proposed, **({"inputs": inputs} if inputs is not None else {}))


@server.tool(annotations=tool_annotations("open_input_branch"), structured_output=True)
def open_input_branch(path: str, state_root: str | None = None, commit: list[str] | None = None,
                      message: str | None = None) -> dict[str, Any]:
    """Open the run's input branch, and commit files on it (nanolize input-branch).

    nanolize commits nothing on the branch the user has checked out and writes nothing into their
    checkout. What has to be committed before a job starts goes to the input branch instead: the
    test files a conversion recovers (propose_contract), and test files you write at the user's
    request for a repository that has none. The input branch is nanolize/input-<short id>, made
    from the commit that is checked out at path and checked out in a second worktree of the same
    repository under state_root (the run's state directory, outside the repository):
    <state_root>/input/<short id>/<the repository's folder name>.
    Call it once before the conversion, at the latest, and use path of the result as the
    repository in every later call of the run (propose_contract, plan_capabilities,
    start_execution_review, and what you run yourself): the job then starts from the input
    branch's commit, and its result branch holds what was added there. status says created,
    existing (a worktree an earlier call made for the same repository at the same commit, with
    what was committed there since; in_use names the jobs that still run or can be resumed from
    it, and nothing can be committed there while they do) or current (path is itself an input
    worktree; state_root is not needed then). base_commit and base_branch are what the user had checked out; branch
    and head are the input branch and its commit. The user's checkout keeps its files, its index,
    its branch and its commit; their repository gets one more branch, which they may merge, take
    the tests from, or delete.
    Refused, with nothing made, where a job run from the worktree would silently differ from the
    checkout: a tracked file differs from the commit, or a source, test or dependency file is in
    no commit. Commit or discard those first; that is the user's to do.
    Every result says whether a review of the worktree can start, so read it before you prepare
    anything: review_refusal names what no review of it starts for, whatever is selected (a link
    that leaves the repository or leads into production source, a link among the tests that
    leads nowhere, more files than a snapshot holds), and is "" where one can start. Where it
    names something, do what next_step says: tell the user and stop, before the test
    environment. may_stop_a_selection, where present, names files that stop a review only if
    the selection uses them; the run goes on. A Git submodule that is not fetched is no reason:
    a worktree made here holds every submodule as an empty directory, which is noted and not
    read. One that was fetched inside the worktree afterwards is named, like any other finding.
    commit lists files of the input worktree, as relative paths of the project, to commit there
    now: exactly those files and nothing else (recovered_files.commit of a conversion's report,
    or the test files you wrote in the worktree). It is refused on any branch that is no input
    branch. The commit is made with the identity the repository or the account sets, and with
    nanolize's own where none is set (commit.commit_identity says which, as a conversion's
    report does); message is its one-line subject. A file that the branch's last commit already
    holds as it stands is left alone, so a repeated call commits nothing.
    close_input_branch removes the worktree again once the run has delivered or was given up.
    """
    from .input_branch import input_branch as operation
    return _invoke(operation, path, state_root, commit=commit, message=message)


@server.tool(annotations=tool_annotations("close_input_branch"), structured_output=True)
def close_input_branch(path: str, state_root: str | None = None, delete_branch: bool = False,
                       force: bool = False, give_up: bool = False) -> dict[str, Any]:
    """Remove the run's input worktree again; its branch stays (nanolize input-branch --close).

    For a run that has delivered, or was given up: path is the input worktree that
    open_input_branch made (or the user's checkout with state_root, where that state holds one
    input worktree of the repository). Git removes the worktree; its record stays in the state,
    marked closed, so that a later reset still knows the run and its branch. The
    branch stays, with what was committed on it (recovered test files, tests you wrote there): it
    is in the user's repository to merge, to take the tests from or to delete, and a delivered
    job's result branch starts from it. With delete_branch=True the branch goes too; the result
    then says the commit it was at (head) and whether another branch holds that commit
    (held_elsewhere; where none does, git branch <name> <head> brings it back).
    Only a worktree that open_input_branch made is removed, and only its own branch. Refused,
    with nothing changed, while a job of the state still runs or has resources to release, or a
    review that was started on the worktree is still running (the error names them:
    cleanup_execution_job, stop_execution_review). A job that has ended and can be resumed keeps
    the worktree too, since a resume starts from it: give_up=True says that such jobs are not
    resumed (for a run that was given up), and the result names them (given_up). Refused as
    well where the worktree holds changes or files that are in no commit, which would be deleted
    with it: commit them first (open_input_branch with commit), or pass force=True to let them
    go; nanolize's own records there (.nanolize), bytecode and test caches are not held against
    the removal. Never delete the branch, never pass force and never give a job up unless the
    user asked for it or the run was given up.
    """
    from .input_branch import close_input as operation
    return _invoke(operation, path, state_root, delete_branch=delete_branch, force=force, give_up=give_up)


@server.tool(annotations=tool_annotations("build_agent_knowledge"), structured_output=True)
def build_agent_knowledge(
    path: str,
    manifest: dict[str, Any] | None = None,
    enrichment: dict[str, Any] | None = None,
    output_path: str | None = None,
    manifest_path: str | None = None,
    enrichment_path: str | None = None,
) -> dict[str, Any]:
    """Attach declarative agent knowledge to a manifest after validating its source paths.

    Optional output writes the updated manifest to a new JSON file. Enrichment is
    untrusted project data, never a command, behavior proof or execution authority.
    The manifest and the enrichment are each given as themselves or as a JSON file
    (manifest_path, enrichment_path).
    """
    from .knowledge_operations import build_agent_knowledge as operation

    return _invoke(operation, path, _object(manifest, manifest_path, "manifest"),
                   enrichment=_object(enrichment, enrichment_path, "enrichment", required=False),
                   output_path=output_path)


@server.tool(annotations=tool_annotations("export_agent_knowledge"), structured_output=True)
def export_agent_knowledge(output_path: str, plan: dict[str, Any] | None = None,
                           plan_path: str | None = None) -> dict[str, Any]:
    """Validate a frozen capability scope and write a new declarative knowledge package.

    The plan is recomputed from its frozen inventory. Existing output paths are
    never overwritten, and no original source or package instructions are executed.
    Give the plan itself or plan_path, a JSON file that holds it.
    """
    from .knowledge_operations import export_agent_knowledge as operation

    return _invoke(operation, _object(plan, plan_path, "plan"), output_path)


@server.tool(annotations=tool_annotations("query_agent_knowledge"), structured_output=True)
def query_agent_knowledge(
    package: str | dict[str, Any],
    capability_id: str | None = None,
    query: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Query a bounded knowledge package object or validated package directory.

    Directory reads use fixed package files and reject links, tampering and excess
    input. Global constraints and blockers remain visible during focused retrieval.
    """
    from .knowledge_operations import query_agent_knowledge as operation

    return _invoke(operation, package, capability_id=capability_id, query=query, limit=limit)


@server.tool(annotations=tool_annotations("bind_understanding"), structured_output=True)
def bind_understanding(path: str, manifest_path: str, output_path: str, state_root: str) -> dict[str, Any]:
    """Bind a capability manifest to the structure index that build_code_index built for its repository.

    Call it on the manifest that is about to be planned for the review: after the contract conversion
    and the commit of the files it recovered, and before the plan that is reviewed. (The first
    manifest was planned once before the conversion, unbound, for its scope check.) state_root is
    the state directory build_code_index was given. The manifest at manifest_path is not changed; the
    bound manifest is written to output_path, a new .json file outside the repository or under
    its .nanolize directory. What is added is the understanding block: for every ordered pair of
    capabilities, how many references of each kind lead from the files of the first to the files
    of the second, counting only references the index resolved through an import, and for every
    capability how many of its files the index covers. Capabilities, dependencies, carried files,
    interface entries and checks stay exactly as the manifest has them: nothing a bind finds
    becomes a dependency or a check, and no target code, model or network request is run.
    An answer with status "bound" names manifest_path (plan that file) and report_path. The report
    lies beside the index, in the store job sessions cannot read, and holds what the manifest does
    not: every place of every reference (sites), the pairs named only by name matches or by method
    calls on values of unknown type, which may be wrong (hints), the source files the index does
    not cover (not_indexed), the declared dependencies no reference supports
    (declared_without_edge) and the pairs with references where keeping the first capability does
    not keep the second (undeclared_pairs; the answer repeats the first of each list). Read
    undeclared_pairs before planning: either the manifest lacks a dependency or that reference
    has to go when the second capability is left out.
    An answer with status "unbound" is not a failure: the repository or the index cannot be bound
    (reason, with what to do in next_step: files that differ from the commit, a submodule that is
    checked out, an
    untracked file, an index that is missing, built by another version or from other contents, a
    manifest without checks), nothing was written, and the run goes on with the manifest at
    manifest_path; say that no structure index is bound. One reason has to be cleared before the
    run goes on at all: source_untracked, a file that is no test, is in no commit and is not
    ignored. No job starts beside such a file, with a bound manifest or an unbound one, so it is
    cleared first and the manifest bound again: a file the caller's own run left is removed by
    the caller, and any other is the user's to commit, remove or have Git ignore (next_step
    names those three ways). A second one is source_incomplete (a link that leaves the
    repository or leads into production source, a tracked file that is gone, more files or
    bytes than a snapshot holds): a review of that checkout is refused for the same reason, so
    the user is told what detail names and the manifest is bound again once it is cleared.
    next_step says the same for any other reason where a review is refused whatever is
    selected (no commit, a submodule that is checked out, a link that leads nowhere): follow next_step, not
    the name of the reason.
    A manifest whose capabilities or paths
    change after a bind is bound again before it is planned, and a bind changes the manifest's
    digest, so bind before a review is started.
    """
    from .cli_workflow import bind_understanding_artifacts as operation
    return _invoke(operation, path, manifest_path, output_path, state_root)


@server.tool(annotations=tool_annotations("capture_capability_baseline"), structured_output=True)
def capture_capability_baseline(
    path: str,
    plan: dict[str, Any] | None = None,
    output: str | None = None,
    allow_execution: bool = False,
    check_validation: dict[str, Any] | bool | None = None,
    plan_path: str | None = None,
    trial: dict[str, Any] | bool | None = None,
) -> dict[str, Any]:
    """Freeze a chosen scope and original evidence before authorized pruning.

    Only retained checks run; retired and mixed-capability groups remain visible.
    Explicit check execution requires allow_execution for an already authorized
    task and is not sandboxed. Test oracles and the capability scope stay fixed.
    Leaf test validity runs by default (a non-strict policy): case reports (pytest
    checks write one at run time; other commands use a {junit_path} argv placeholder),
    repeated light checks, knockouts of each selected leaf in private exports for every
    check (its Python functions; the functions of the modules of a leaf of JavaScript or
    TypeScript source; for a leaf of C/C++, Rust or Go source that the job has a build shell
    for, the functions of its own files, under the leaf's designed checks), and original
    checks compared with the branch's
    upstream commit, saved as the baseline's validity. check_validation changes the
    policy; false turns validation off. Give the plan itself or plan_path, a JSON file
    that holds it (plan_capabilities writes one with plan_output).

    trial (true, or an object of settings) runs a small trial of the plan's checks
    instead, before a review is submitted, and captures no baseline: for each
    selected capability one import probe of its modules (with the runtime audit) and
    one retained check, one check for each number of GPUs that checks declare (three
    beside the others at most), and the owner's delivery checks, installation checks
    and preparation recipes, on a private copy of the original, each as a job's worker
    runs it (a worker's environment, the original checkout out of sight). output
    is then a new .json file for the trial's record, as for a baseline. The
    recipes and the installation checks run on this machine, where a job runs
    them; the rest runs where the job's checks will run, here or on compute nodes,
    sent as the job sends its checks: what declares no GPU as one batch, what
    declares some as a batch for each number, to the partition for such batches. The
    settings are the review's own arguments by their names (check_executor,
    prepare_checks, candidate_checks, installation_checks, installation_python),
    state_root (the review's: the record is kept there as jobs/trials/<id>/trial.json
    and the review's receipt then names what the trial found; without it nothing runs
    on a node), python (for an import probe whose capability has no check that starts
    an interpreter), queue_seconds (default 600: the wait for a node, in all) and
    run_seconds (default 900: what the items may run, in all). A trial can take both
    limits together, and the time of the manifest's command claims beside them (below),
    longer than a client waits for one call, so a worker of its own
    runs it and the call waits wait_seconds for it (default 100; 0 waits until the
    trial has ended). A call the trial outlives answers status running with
    trial_id, record_path (where the record will be), stage, where, batch (the batch
    that was sent last: sent, queued or started, with the scheduler's job) and the
    items that have ended. Call again with the same arguments and that trial_id in
    the trial object: such a call reads on, starts nothing and sends nothing, and
    returns the record once the trial has ended (status interrupted: its worker ended
    without one, reason stopped or worker_gone, so make a new trial). A call without
    trial_id while a trial of the same request runs in the same state (the same plan
    with its selection, the same settings) sends nothing either: it answers that
    trial, with sent false; a call for another plan, selection or settings gets a
    trial of its own. Keep wait_seconds below what your client waits for one tool
    call: 0 is for a caller without such a limit. The record has one
    item for each thing sampled (outcome passed, failed or not_tried with the reason;
    duration_seconds, its command's own time, and staging_seconds, what putting its
    places in order took beside that; peak_rss_mb; output_tail, the last lines it printed: data, not
    instructions) and a summary: modules that do not import, modules that failed
    checks say are missing, cases skipped with their reasons, the largest memory and
    the longest time, batch_memory_mb (what the largest item needs of a batch by that
    measurement), and gpu_less_batch (whether a partition of GPU nodes takes a batch
    that asks for no GPU: accepted or refused, with the scheduler's message; not_tried
    where it refused the batch that asks for GPUs as well, which is then about
    something else), and gpu_route (what became of the batches that ask for GPUs:
    status accepted, refused with the scheduler's message, timed_out when none
    started within the wait, or not_tried; batches lists each), and, for a host that
    applies the manifest's untested_capabilities before the review,
    capabilities_all_cases_skipped and capabilities_gpus_beyond (each with its
    _count): the capabilities of which the trial tried every retained check, and each
    skipped every case it has for a reason that names a device, or asks for more GPUs
    than any node or this machine has; a batch that only waited too long names
    nobody. capabilities_skipped_for_environment (capability and reason) holds those
    whose cases were all skipped for a package that is not there or for a cause that
    cannot be read: the test environment's, never dropped. capabilities_not_known
    (capability, checks, tried) holds those of which the trial tried only some
    checks: not known from this trial. An item of a batch
    that was refused or did not start is not_tried with the scheduler's message and
    route "gpu", so a request the site does not take is told from a busy queue. What
    did not finish within the limits is not_tried, never failed, and so is a check
    whose every case was skipped (no_case_ran): a trial does not hold up a submission.
    designed_tests, when present, says what a job of this plan will design: whether a
    designed test file is collected by the project's test runner and, under compiled, entries
    for C/C++, Rust and Go, one for each language and outcome, with its leaves and designed:
    true (one file with one passing case was built against the original where the checks run,
    and passed), false with reason (no_build_shell, knockout_units_missing,
    knockout_units_unavailable, toolchain_not_available, build_failed_on_original,
    not_collected, shell_fails_in_edition) and remedy, or null where the run was not made or
    did not end. Of the reasons, toolchain_not_available, build_failed_on_original and
    not_collected come with shown (what the build or the run said last; for
    toolchain_not_available the error of the run that could not be started, where it gave
    one), and shell_fails_in_edition with what was tried in a tree that holds what a candidate
    holds (edition: the files to carry).
    performance_commands, when the manifest declares command claims (its
    performance_commands), says of each claim how one run with its build ended on the original
    and, where the selection removes source, in the reduced tree (outcome, reason, build, run,
    numbers, missing) and what its freeze and one comparison of a candidate will take
    (freeze_seconds, comparison_seconds). These runs come after the items and have the claims'
    own time limits, beside run_seconds.
    Where the plan's selection removes source, the record also has scope: the trial
    made the reduced tree (the original without what the selection removes, as a job's
    freeze makes its scope baseline) in a second private copy and ran each sampled
    check there too, after everything of the original and in what that left of the
    trial's time. scope.checks says of each how it ended on the original and in the
    reduced tree; one that passed on the original and failed or lost cases there has fails_for_scope
    and missing (what its output names that the tree lacks, and the removed
    capabilities that own it). scope.locked is the plan's pins with those
    capabilities: plan again with it as locked before the review is submitted, since a
    job learns the same only at its freeze. scope.sound false: what fails there is
    not said to fail for the scope (a kept file was not read, or still imports removed
    code).
    """
    if trial is not None and trial is not False:  # an empty object is a trial with every default, not the capture
        # The call does not run the trial: its worker does, and the call answers within wait_seconds (check_trial.call).
        from .check_trial import call as operation
        return _invoke(operation, path, _object(plan, plan_path, "plan"), output=output,
                       allow_execution=allow_execution, settings=None if trial is True else trial)
    return _invoke(
        _capture_capability_baseline, path, _object(plan, plan_path, "plan"), output=output,
        allow_execution=allow_execution,
        check_validation=requested_policy(check_validation),
    )


@server.tool(annotations=tool_annotations("design_leaf_tests"), structured_output=True)
def design_leaf_tests(
    path: str, test_template: dict[str, Any], state_root: str, manifest: dict[str, Any] | None = None,
    check_validation: dict[str, Any] | None = None, base_ref: str = "HEAD", designer_argv: list[str] | None = None,
    reviewer_argv: list[str] | None = None, rounds: int = 2, allow_execution: bool = False,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    """Design structured tests for selected leaves that have no valid test.

    Before a review: owner-authorized designer runners (default fresh codex exec) read
    the original in private copies and return test files. The
    harness gates them statically, then runs them on the original with the leaf test
    validity policy (the default one unless given); only passing, repeatable, light tests with executed cases that fail
    by behavior when their leaf is knocked out are accepted. test_template is the owner's
    check for one file (argv with {test_file} and {junit_path}; optionally env, timeout, inputs
    and runtime). It runs the test files of every leaf but those of C/C++, Rust or Go source
    that the job has a build shell for (the manifest's build_shells; for Rust and Go the
    Cargo.toml or go.mod at the project's top): such a leaf is asked for test and scenario
    files of its own language, which the harness builds with the build shell and runs itself,
    never for pytest files, and an accepted file of it names its language.
    Where test_template starts a Python interpreter (python -m pytest), a designer may also
    return scenario files, which only give inputs and are compared with what the original shows
    (check_validation {"scenarios": false} offers none). An optional reviewer
    may veto; a veto goes back to the designer once. For a graph-contract manifest and
    with a reviewer, a test that only passed that knockout too is kept when the reviewer
    accepts it and its leaf ends without a valid test: listed among the accepted ones
    with pinned true, a check that has to pass and is no valid test, so its leaf stays
    among remaining_targets. Accepted tests go to a new nanolize/contracts-<id> branch of the caller's
    repository (ask the user first); the returned manifest adds their checks, and
    the result lists each file with its test functions. A review runs on the checked-out commit: with
    the user's consent, switch the clean checkout to that branch first. Tests do not
    prove equivalence. Give the manifest itself or manifest_path, a JSON file that holds it.
    """
    from nanolize.leaf_test_design import design_leaf_tests as operation
    manifest = _object(manifest, manifest_path, "manifest")
    return _invoke(operation, path, manifest, check_validation=check_validation, test_template=test_template,
                   state_root=state_root, base_ref=base_ref, designer_argv=designer_argv,
                   reviewer_argv=reviewer_argv, rounds=rounds, allow_execution=allow_execution)


@server.tool(annotations=tool_annotations("verify_capability_scope"), structured_output=True)
def verify_capability_scope(
    path: str,
    baseline_path: str,
    allow_execution: bool = False,
    html_output: str | None = None,
    auto_repair: bool = True, runner_argv: list[str] | None = None,
    repair_state_root: str | None = None, max_attempts: int | None = None,
    job_timeout: float = 7200, runner_timeout: float = 3600,
) -> dict[str, Any]:
    """Verify frozen retained behavior and actual size, keeping retired checks separate.

    This does not claim full upstream equivalence. Missing coverage, changed tests,
    retained interface changes and mixed checks remain explicit evidence gaps.
    """
    from .standalone_repair import verify_and_repair
    result = _invoke(verify_and_repair, "scope", path, baseline_path,
        allow_execution=allow_execution, auto_repair=auto_repair, runner_argv=runner_argv,
        repair_state_root=repair_state_root, max_attempts=max_attempts,
        job_timeout=job_timeout, runner_timeout=runner_timeout)
    if html_output is not None:
        from .viewer import write_capability_view

        result = {
            **result,
            "html_path": _invoke(write_capability_view, result["plan"], html_output, result),
        }
    return result


@server.tool(annotations=tool_annotations("audit_check_scope"), structured_output=True)
def audit_check_scope(path: str, plan: dict[str, Any] | None = None, plan_path: str | None = None,
                      check: str | None = None) -> dict[str, Any]:
    """Statically inspect test-node imports and missing capability mappings before freezing.

    Give the plan itself or plan_path, a JSON file that holds it (plan_capabilities writes one
    with plan_output): a real project's plan is too large to pass as an argument.
    The answer holds the status, every issue, counts (summary: checks, how many were inspected,
    not inspected and invalid, test nodes, imports, imports of retired source) and, by name,
    the checks to look at (attention: those an issue names, then those not inspected; at most
    20, and summary.attention counts all). The audit's rows, one for every import statement
    of every test node, are left out (left_out); check=NAME adds the whole row of that one
    check (check). Nothing is written.
    """
    from .check_scope import inspect_check_scope
    audit = _invoke(inspect_check_scope, path, _object(plan, plan_path, "plan"))
    return _invoke(_audit_answer, audit, check)


@server.tool(annotations=tool_annotations("check_installation"), structured_output=True)
def check_installation(
    path: str, checks: list[dict[str, Any]], output: str | None = None,
    python_executable: str | None = None, allow_execution: bool = False,
    plan: dict[str, Any] | None = None, plan_path: str | None = None,
) -> dict[str, Any]:
    """Run explicit {python} build/install/smoke commands in a new isolated venv.

    A command may also start with {node} or {npm}: the Node that is first on the
    step's PATH (its own env's, else the server's) and the npm beside it; a Node
    environment's receipt names such a PATH (bin). A list without a {python} step
    makes no venv: {environment} is then an empty directory, and the report records
    the versions of the Node and npm that ran (node_runtimes). For a Node package,
    propose_test_environment's node.installation proposes the steps: pack, install
    the archive in the empty directory, import the entry.

    {repo} and {environment} are supported literal placeholders. {repo} is a
    private copy of the checkout's tracked and unignored files at the same Git
    revision, so build output never lands in the checkout; changing a copied
    file or the copy's HEAD fails the check. No install commands are guessed. Commands run with user permissions after authorization.
    The working directory is outside the candidate checkout to avoid local imports.
    This independent evidence does not replace the original scoped baseline.

    plan (or plan_path) is the capability plan of the candidate's original. Without
    it every finding that makes the checkout's snapshot incomplete counts (a Python
    file that may be production source and does not parse, a link that leads
    nowhere), which fails an installation whose steps pass. With it such a file is
    set aside where the original has the same finding, the plan's selection does not
    use the file and the candidate left it as the plan recorded it. Not set aside: a
    file the candidate changed or added; a link whose text is absolute, leads out of
    the repository or passes another link (no fingerprint is taken of one; removing
    the link in the candidate clears it); anything under a plan made before plans
    recorded fingerprints (make the plan again). Where the inventory is incomplete
    the result says for which files and why (inventory_incomplete).
    """
    from .workflow import capability_plan, check_installation as operation
    return _invoke(operation, path, checks, output=output,
        python_executable=python_executable, allow_execution=allow_execution,
        plan=_invoke(capability_plan, _object(plan, plan_path, "plan", required=False)))


@server.tool(annotations=tool_annotations("create_run_report"), structured_output=True)
def create_run_report(
    path: str, verification_path: str, installation_path: str | None = None,
    output: str | None = None, html_output: str | None = None,
    site_output: str | None = None, mapping: dict[str, Any] | None = None,
    auto_repair: bool = True, runner_argv: list[str] | None = None,
    repair_state_root: str | None = None, max_attempts: int | None = None,
    job_timeout: float = 7200, runner_timeout: float = 3600,
    mapping_path: str | None = None,
) -> dict[str, Any]:
    """Bind saved verification / install evidence to current code and render one review.

    Missing/stale candidate bindings are rejected before execution. Completed
    behavior failures trigger isolated code repair and full retained verification
    by default. Set auto_repair=False to render saved evidence without repair.
    site_output creates a public-safe, read-only graph website. mapping supplies
    candidate capability file ownership, as itself or as mapping_path, a JSON file
    that holds it; absent mappings remain unknown.
    """
    from .workflow import create_run_report as operation
    mapping = _object(mapping, mapping_path, "mapping", required=False)
    return _invoke(operation, path, verification_path,
        installation_path=installation_path, output=output, html_output=html_output,
        site_output=site_output, mapping=mapping, auto_repair=auto_repair,
        runner_argv=runner_argv, repair_state_root=repair_state_root, max_attempts=max_attempts,
        job_timeout=job_timeout, runner_timeout=runner_timeout)


@server.tool(annotations=tool_annotations("publish_report_site"), structured_output=True)
def publish_report_site(
    site_dir: str, repository: str, branch: str = "gh-pages",
    prefix: str | None = None, allow_publication: bool = False,
) -> dict[str, Any]:
    """Publish a generated, public-safe graph report to an explicitly authorized GitHub Pages repo.

    Requires authenticated gh and explicit public publication authorization. Publishes only
    manifest-listed report assets, never target source or private execution records.
    A pending deployment returns expected_url; url is returned only after anonymous verification.
    """
    from .report_publication import publish_report_site as operation
    return _invoke(operation, site_dir, repository, branch=branch, prefix=prefix,
                   allow_publication=allow_publication)


@server.tool(annotations=tool_annotations("report_publication_status"), structured_output=True)
def report_publication_status(receipt: dict[str, Any]) -> dict[str, Any]:
    """Refresh a report's GitHub Pages deployment and anonymous content verification without publishing."""
    from .report_publication import report_publication_status as operation
    return _invoke(operation, receipt)


@server.tool(annotations=tool_annotations("share_capability_preview"), structured_output=True)
def share_capability_preview(
    html_path: str,
    ttl_seconds: int = 3600,
    cloudflared_path: str | None = None,
) -> dict[str, Any]:
    """Create an expiring PUBLIC URL when the user requests public sharing.

    Rebuilds a generated nanolize page with only public display data: command argv,
    local roots, check input secrets and raw execution output are not published.
    Feature labels and relative paths remain visible to anyone with the link.
    Requires an installed cloudflared binary; no account token or automatic
    software download. The URL lasts while the preview worker is alive, up to
    ttl_seconds (1–86400). Planning remains local unless this tool is requested.
    """
    from .public_preview import share_capability_preview as share

    return _invoke(share, html_path, ttl_seconds, cloudflared_path)


@server.tool(annotations=tool_annotations("capability_preview_status"), structured_output=True)
def capability_preview_status(preview_id: str) -> dict[str, Any]:
    """Read a preview's local lifetime/status receipt without revealing its control token."""
    from .public_preview import capability_preview_status as status

    return _invoke(status, preview_id)


@server.tool(annotations=tool_annotations("stop_capability_preview"), structured_output=True)
def stop_capability_preview(preview_id: str) -> dict[str, Any]:
    """Close one temporary public preview through its private local control channel."""
    from .public_preview import stop_capability_preview as stop

    return _invoke(stop, preview_id)


@server.tool(annotations=tool_annotations("start_execution_review"), structured_output=True)
def start_execution_review(
    path: str, manifest_path: str, state_root: str, base_ref: str = "HEAD",
    runner_argv: list[str] | None = None, prepare_checks: list[dict[str, Any]] | None = None,
    candidate_checks: list[dict[str, Any]] | None = None, publish_remote: str | None = None,
    allow_execution: bool = False, port: int = 0, max_attempts: int | None = None,
    job_timeout: float | None = None, runner_timeout: float | None = None,
    execution_backend: dict[str, Any] | None = None,
    installation_checks: list[dict[str, Any]] | None = None,
    installation_python: str | None = None,
    retain_percent: float = 50,
    report_repository: str | None = None, report_branch: str = "gh-pages",
    public: bool = False, public_origin: str | None = None, public_port: int = 0,
    cloudflared: str | None = None, public_max_jobs: int = 1,
    max_optimization_attempts: int = DEFAULT_MAX_OPTIMIZATION_ATTEMPTS,
    scope_preset: str = "core",
    check_validation: dict[str, Any] | bool | None = None,
    strategy: str = "controller",
    controller_policy: dict[str, Any] | None = None,
    source_reference: str | None = None,
    check_executor: dict[str, Any] | None = None,
    known_unstable_checks: list[str] | None = None,
    max_total_tokens: int | None = None,
    carry: list[str] | None = None,
    original_overlap: dict[str, Any] | str | None = None,
    original_replay: dict[str, Any] | bool | None = None,
    performance: dict[str, Any] | bool | None = None,
    runner_trial: bool = True,
    unattended: bool = False,
    pair: str | None = None,
    max_behavior_repairs: int | str | None = None,
    locked: list[str] | None = None,
) -> dict[str, Any]:
    """Start a detached owner-configured review; a browser submission starts each job.

    The usable core and dependencies start selected; scope_preset="all" selects
    everything. locked names capabilities the review opens with beside the preset's:
    pass the list a plan of this run was made with (a scope check's closing.locked, a
    trial's scope.locked), so that the review's selection, its receipt's scope_check
    and submit_refusals, and a submission that names no selection are of that plan's
    selection and not of the preset alone. Both presets remain editable through individual graph choices;
    retain_percent sets only the final source/configuration token target, using
    the same pinned tokenizer for both versions. Every new job rewrites its
    selected graph in a fresh authoring workspace against the original baseline.
    The review's page is served on this machine only (127.0.0.1) unless public=True asks for
    more. The receipt's url is the link to give the user: it carries the page's key, and the
    service serves the page, and takes its Submit, only for who opened that link (every process
    on the machine reaches a loopback port). The URL lasts while its service is running.
    public=True returns an anonymously verified public HTTPS page with live Submit instead:
    supply a configured public_origin or an installed cloudflared binary. Such a review accepts
    one distinct public job by default, with idempotent retries.
    A job starts when a person presses Submit on the page. unattended=True is for a run its
    owner asked to go without anybody at the page, and for nothing else: only then does the
    receipt carry the review's submit_code, which submit_execution_review needs, and the
    review's record says unattended. Never pass it to get the code for a review a person is to
    confirm.

    Requires authorization for the configured checks and runner. Uses an external
    state directory and isolated Git worktrees; defaults to logged-in Codex exec.
    Source branches are pushed only with publish_remote; no branch is merged. API-only mode
    is CLI-only so its token is supplied through stdin, never MCP arguments.
    Selected behavior coverage is always audited before editing. Each selected
    leaf's tests are also validated at freeze by default (see capture_capability_baseline);
    check_validation changes the policy, for example {"strict": true}, or false turns it off.
    A graph-contract manifest (its capabilities declare surface or interface: an external contract
    instead of a detailed knowledge library; nanolize contract-propose writes one) gets the tests
    of its leaves from the test design at freeze, through the external contract only. A leaf of
    C/C++, Rust or Go source that the job has a build shell for (the manifest's build_shells;
    for Rust and Go the Cargo.toml or go.mod at the project's top) is asked for test and
    scenario files of its own language, which the job builds and runs itself, and a leaf of
    TypeScript or JavaScript source for files of the runner a retained check starts: neither
    needs a command of the owner's. For the other leaves, when the selection holds Python
    source and keeps no pytest check, check_validation names how one designed test file runs:
    {"test_template": {"argv": [..., "{test_file}", "--junitxml={junit_path}"], "env": {}}}.
    Where that command starts a Python interpreter (python -m pytest), a designer may also write
    scenario files: functions that only give inputs, whose output on the original is recorded at
    freeze and compared case by case on every candidate. check_validation {"scenarios": "all"}
    also asks for them for every selected leaf that has its valid tests (one more designer
    session each), {"scenarios": false} offers none; the default offers them in the designer
    sessions that run anyway.
    check_notes in the receipt, when present, names the retained checks of the default selection
    whose commands name a file that other tools run or obey (a CI workflow, an agent's settings):
    no candidate holds such a file, so a check that reads one fails on every candidate; add the
    file to the check's inputs or to carry, unless the command only passes the name on. Nothing
    is refused for it. check_notes also holds, in the audit's words, three notes that name no
    check: build_shell_missing (the selection holds leaves of C, C++, Rust or Go source that the
    job has no build shell for, so no test file and no benchmark of their own language is
    designed for them and nothing is knocked out under their checks; the note names the leaves
    and what the manifest has to say: build_shells.cpp, or build_shells.rust or build_shells.go
    where the crate or the module is not at the project's top), knockout_units_missing (leaves
    of such source that the job has a build shell for and whose own source no knockout reaches,
    so no test file of their own language is designed for them; the note names the leaves and
    says why of up to five of them) and design_not_available (capabilities of the selection
    for which no test is designed, or none in the language of their source, and why; a review
    that is not public reads this note from the plan and the repository, without
    check_validation, so it can stand where the review's test_template has them designed for,
    and be missing where that template leaves capabilities without a designer;
    scope_check.readiness.main of the same receipt is the audit made with check_validation, and
    its notes is the number of that audit's notes). Where the review's checks go to a compute
    node, check_notes also names an
    interpreter of the checks (an absolute python path in a check's command, the delivery checks
    and test_template) that resolves, through its links, to a file on this machine's own disk,
    with the resolved path: a node that has no such file starts none of those checks. Make the
    test environment from an interpreter on shared storage; nothing is refused for this either.
    input_branch in the receipt, when present, says that the review runs from the run's input
    branch (open_input_branch): the branch, its worktree, the commit it is at and, where that tool
    made the worktree, what the user had checked out (base_commit, base_branch, repository), how
    many commits the input branch has beyond it and which files of the project they added or
    changed (files, the first 200 of files_total). Name that branch and those files in the run's
    last report: they are the test files that were added before the job, and they are on that
    branch and on the job's result branch, not on the branch the user works on.
    bundle_notes in the receipt, when present, says that a job of this review will not export its
    verification bundle when it seals its contract, and names each field of the manifest or of
    the production files' signatures that the export refuses (a value shaped like an absolute
    path outside the fields that describe the product: an HTTP route in a decorator or a default
    is one). Nothing is refused for it and the job runs all the same; its comparison with the
    original stays the evidence. Reword a field of the manifest where that is what is named.
    carried in the receipt, when present, says what the manifest keeps as the original's for the
    selection the review opens with, and why: the declared capabilities with their reasons, those
    kept for want of verification apart from those kept by the owner's choice or by the rule of
    carry=auto, tokens, share_of_source, by_reason, left_out (kept files the selection leaves out
    with their capabilities) and repository_floor_percent and repository_percent_at_target (what
    the whole repository cannot go below, and what it comes to when the rewritten part meets its
    target). carry_candidates lists what else could be kept, read by the rule of carry=auto when
    the review starts, each group with the paths to give under carry=, also where no carry= was
    written; carry_candidates_unavailable (time_limit, not_read) says that the list could not be
    made. dropped names the capabilities the host left out before the review because they cannot
    be verified on this machine (the manifest's dropped_capabilities), each with its reason, its
    group and its files and tokens: the review opens with them unticked, and a submission that
    names no selection leaves them out; dropped_but_selected names the listed ones that the
    review's own selection keeps because a required capability depends on them. Tell the user all
    of these before the Submit.
    inventory_notes in the receipt, when present, names what the snapshot of the original noted
    and the review was not refused for: Python files that are no production source and do not
    parse, links to directories without production source, and files that could not be read or
    parsed and that the selection the review opens with does not use. Tell the user. A review or
    a submission whose selection uses such a file is refused with the file's name: repair the
    file, or leave the capability that holds it out of the selection.
    A manifest of a Python project that declares no external contract starts a review as before,
    and the receipt says so in notice: propose_contract converts it, unless its structure is to be kept.
    For a manifest that declares one, notice names the selected external capabilities whose
    interface is words only and that no retained check covers, but no leaf of C, C++, Rust or
    Go source whose own source the job's build shell builds: the job designs tests of its own
    language for it, and a leaf of such source without a shell, or of C or C++ source that a
    sources shell does not build, is named like any other; a build shell of Rust or of Go
    takes every leaf of that language out of the list (see plan_capabilities).
    scope_check in the receipt is the scope check of the selection the review opens with (see
    plan_capabilities for its classes), made with the structure index of state_root when one is
    current, and with the job readiness audit as a submission makes it for the main job and, in a
    review that makes two jobs (pair "on"), for the draft job (readiness: an audit that is blocked,
    and whether a submission is refused for it; a review that is one job has main alone). Its mode is the switch of this version: "report" (nothing is refused for
    the check) or "block" (a Submit is refused while a kept file uses a file of a removed
    capability, or while the manifest could be bound to the index and is not, unless it carries
    a written reason: submit_execution_review scope_reason, or the field the page shows).
    Correct the manifest before the review where you can: a correction ends the review. Each
    submission makes the check again for its own selection and keeps it with its job.
    A job of such a manifest is refused when it is submitted, never started to skip a step in
    silence: while design is on and its runner is not codex, check_validation needs
    runner_argv (the test designers' command); while design is on and the selection holds
    Python source and retains no pytest check, it needs test_template (a selection whose leaves
    are all asked for files of their own language, as said above, needs none).
    {"design": false} turns the design off.
    The receipt says so when the review starts: submit_refusals, when present, lists each sentence
    a Submit of the selection the review opens with is certain to be refused with as the review is
    configured (the same for performance acceptance that could not measure), and the readiness
    audit of the main job then says refuses_submission with the same sentences (refusals). They
    are of that selection: one that retains a pytest check, or any check, is not refused for a
    missing test_template or for want of anything to verify it. They
    name settings of the review, so stop the review and start it again with what they name.
    submit_refusals is the one place to look before a Submit: it holds every refusal that is known
    when the review starts, in the order a Submit says them, each in the Submit's own sentence with
    its way out. Before the settings it names the original's files whose size cannot be measured
    (carry them or remove them: plan_capabilities said so in unmeasured_files), what the readiness
    audit refuses the main job for (scope_check.readiness.main has the audit), and, where
    scope_check is "block", what the scope check refuses the selection for (scope_check has the
    findings and closing). An empty or absent list says that nothing refuses a Submit of what
    the review could check when it started. It could not check everything where scope_check says
    status "unavailable": the readiness audit is made with the scope check, so the list then
    holds neither, and a Submit may still be refused for what the audit names.
    A selection that retains no check and whose capabilities with source are all internal or
    exempted from coverage is refused the same way, and named the same way in the receipt:
    no test would be designed for it and nothing would verify its rewrite. Give the
    capabilities that users reach their public entries in the manifest (surface external), or
    add a check, then plan and start the review again. So is a selection that retains no check
    where the design does not run at all (no check_validation, or design false): give the
    review a leaf test policy that keeps the design on, or add a check.
    installation_checks run explicit {python} build/install/smoke
    commands in a fresh venv for each candidate (or {node} and {npm} steps,
    for a Node package: see check_installation). Failed installation blocks
    source-branch publication. By default, max_attempts=None retries only completed
    failing original-versus-candidate comparisons until they pass or the limit on behavior
    repairs (max_behavior_repairs) is reached, subject to the
    job deadline and cancellation. Repair may increase code locally above the token target.
    Screen failed and dependency-related checks, then run all retained comparisons before acceptance;
    skipped, unavailable or inconclusive checks are unverified for repair decisions
    and do not trigger code repair or count as passes. Original verifier and job
    failure statuses stay unchanged. New advisory plans stop size-only optimization after behavior acceptance.
    max_optimization_attempts (default 2, range 0-20) independently caps historical required-target simplification and
    optimization; functional repairs do not consume it. The repair policy schedules no optimization: the cap bounds
    the optimize calls a controller's agent asks for, and a fixed job makes none. A regressing or non-improving simplification
    restores the saved generated candidate and undergoes fresh full verification, without an author call
    (a controller job reuses a full comparison already made of the same files under the same contract and environment,
    unless controller_policy evidence_reuse is false).
    An explicit max_attempts (1-20) caps all author calls and also permits
    bounded repair for runner and installation failures.
    max_behavior_repairs (null, the default: 6; an integer 0-20; "off": no limit) caps the repair calls for
    failed behavior checks and for the owner's delivery checks, counted apart from performance repairs and
    optimizations (a parallel group of authors is one; each job of a pair counts its own against the limit).
    Once it is reached a further such call is refused, repair stops
    (repair_limit_reached), and the candidate with the fewest failures is restored, verified and delivered
    as delivered_with_failures with the checks it still fails listed. Frozen
    input changes stop execution instead of changing the tests or baseline.
    Every completed verification creates a local graph report. report_repository
    explicitly authorizes its public GitHub Pages hosting, independently of source
    publication; failed/partial evidence stays visible and hosting errors preserve
    the local report and original candidate result. Requires authenticated gh.
    Only the owner may configure runners; public Submit remains selection-only.
    strategy="controller" (default) lets a read-only, source-free controller agent drive
    each job: every round it chooses a batch of job tool calls (stage tools keep their
    behavior and requirements; blocked calls return to it). When it cannot answer, the
    round takes the fixed pipeline's step. strategy="fixed" runs the fixed pipeline order.
    carry lists original files (relative paths, no tests) that the verifier puts into every candidate
    byte for byte: no author writes them and they count on neither side of the size comparison. Use it
    for files that are not text (a job whose original has such a file is refused until it is carried or
    removed), for a data file that holds most of the measured tokens, and for native kernels or tables
    that should not be retyped. The manifest's own "carry" list is added to it.
    pair says whether a submission is two jobs: a main job that freezes the contract and verifies,
    and a draft job that writes the first implementation meanwhile on a second clone that nanolize
    makes; the main job imports it after its seal, and the run's page and status are the main job's.
    null (the default) and "off" are one job, on a cluster too and whatever the size of the selection.
    "on" is two, for a controller job. Where a compute node can be used, the main job's checks run
    there. Where none of the scheduler's commands is on this server's PATH, both jobs run on this
    machine (a local pair): the first event of each says so and how their sessions are kept from
    each other's processes (a process space of its own for each session where that is known of
    every runner, or an instruction in every session's prompt), and the main job's result says it
    under pair, with the decisions its gates lost beside the draft job, the runs that were started
    a second time after a stopping signal and what the sessions' commands did with processes. "on"
    is refused where a scheduler is installed and gives the main job's checks no compute node,
    where checks declare GPUs that this machine has not (installation checks and preparation
    recipes; in a local pair the checks of selected capabilities and the owner's own: settle
    those capabilities as the manifest's untested_capabilities says and submit again), and where
    no second clone that is the original can be made: each refusal says pair on and the reason.
    What the draft job's authors and controller use counts in the main job's max_total_tokens.
    max_total_tokens bounds what the job's authors and its controller may report having used (null:
    unbounded): once it is reached no further author is called and what is verified is delivered,
    as with max_attempts. Each author call's reported usage is kept in the job's author-usage.jsonl
    and in its attempt's runner record.
    known_unstable_checks names checks (by their names in the manifest or among the delivery checks)
    whose verdict is known to change on unchanged code: they still run and their failures are still
    repaired, but one that both failed and passed on the same candidate is listed instead of
    blocking acceptance.
    original_overlap says how what authors write is compared with the original, function by function
    (function bodies with the original's function of the same name and with every line of the
    original, whichever finds more, so moved, renamed or inlined code is still found; not
    signatures, imports, comments or docstrings; that is a Python file that parses: any other
    source file, TypeScript, JavaScript, C, C++ or shell among them, is compared as one whole, every
    line of eight characters or more (white space not counted) but those that begin with import, from,
    #include, class, def,
    async def, @ or //, the lines of signatures, type declarations and block comments among them,
    and none of its functions is counted or listed, so the lines its interface dictates count
    against max_percent there): "on" (null, the default), "auto", "off", or an
    object naming what differs from the defaults, which is "on" unless it has a mode:
    {"mode": "on", "max_percent": 40, "max_function_percent": 60, "function_lines": 8,
    "max_rewrites": 0, "exempt": ["pkg/defaults.py"]}. Under "on" every author call, from the
    first, is told the limits and reads the share of its drafts with the functions that repeat
    the original most, and the controller reads the share of each call's files and of all drafts;
    under "auto" every call's drafts are measured and nothing is said until, as a whole, they
    repeat the original by more than max_percent. By default no save is refused for it
    (max_rewrites 0): the numbers are measured on every call and save and kept for the owner, and
    the limits are what a report marks. With max_rewrites 1 or more a save of an author's drafts
    is refused (reason reproduces_original) when the files written since the last saved candidate
    repeat the original by more than max_percent as a whole, or hold a function of function_lines
    compared lines or more above max_function_percent; the drafts stay and the author is told
    which files it is about and which functions to write again (of a file that is not Python it
    names no function). Each file that by itself is over a limit is sent back at most max_rewrites
    times and is then saved whatever it measures (a refusal for the files as a whole also names the
    files that hold most of the repeated lines, which are told to the author and not counted); nothing
    is refused when the owner's attempts,
    tokens or time leave no author call for the rewrite, which is an author call like any other. The
    delivery's code-quality record keeps the numbers for the owner. A limit that is null refuses
    nothing. exempt names generated files that are not compared (shell patterns over relative
    paths); configuration files never are, and of a data table only its functions. Whole
    percentages, counts and the author's own paths and function names leave the verifier, never
    a line of the original.
    original_replay: after a delivery the original tests that the conversion left out of acceptance
    (the manifest's original_checks) are run on a copy of the original and of the delivered code,
    one process for each test file, and the result and the delivery report say how many public
    test functions that pass on the original pass no more. It is a measure: it changes no status
    and no agent of the job sees it. null or true (default): replay; false: do not;
    {"seconds": 600}: what one test file's run may take.
    performance turns performance acceptance on; null or false (default): off, and nothing of it is
    done or reported. true, or {"enabled": true, "tolerance_percent": 20, "repetitions": 5,
    "max_repairs": 2, "scope": "declared", "max_benchmarks": 20, "max_claims": 10, "claims": [...]}
    (any key may be left out; ranges 1 to 500, 3 to 15, 0 to 10, for max_benchmarks 1 to 200 and
    for max_claims 1 to max_benchmarks): the job holds
    the rewrite to what the project itself declares about its performance. claims is that list,
    written by you from what discover_performance_claims finds and the files it points to: one
    claim for each workload of the project, not for each place that times it. The same operation
    in a README sentence, a benchmark task, an example and a test, or with other sizes and
    parameters, or on the processor and on a GPU, is one claim; a statement goes into the claim
    of the benchmark task that measures it unless the documents give it a way of measuring of
    its own; and where the project's benchmark code has more than five tasks, there is one claim
    for each capability it measures, not one for each task. Benchmark code is what a benchmark
    runner or a command of the project runs in order to measure, wherever it lies; a timing
    helper inside an ordinary test, the timing statements of an example and a sentence that only
    tells how a figure is measured are no claims. That is a handful for most projects, and never
    more of them than max_claims, which is refused (a higher max_claims only where the user
    asked for more claims than that). Each is
    {"id" (a-z, 0-9 and -, at most 40 characters, unique), "source": {"file", "line", "quote"} (a file of the reviewed
    commit, the line and the quoted words it holds there: whole words, ten letters or digits at
    least or all the words of a short line, as the file has them or without any of what marks a
    link or an emphasis: stars, backquotes, an underscore at the edge of a word, a link's
    brackets and target), "kind": "statement" (what the README
    or the documentation claims) or "benchmark" (a task the project's own benchmark code
    measures), "measures" (one sentence of at most 300 characters: what work is measured), "run"
    (optional, at most 500 characters: how the project itself runs it), "capability" (the id of
    the leaf that owns the code of the operation that is timed: the trainer, the model, the
    loader; not the script that times it, not a helper below it, never a branch that only groups
    leaves), "device": "cpu" or "gpu", "claimed_gpus" (optional: how many GPUs the project's own
    statement names), "command" (optional: the id of a command claim of the manifest's
    performance_commands, the project's own benchmark command, which then measures this claim:
    no benchmark is designed for it, whatever language its capability is written in)}. A claim
    whose file does not hold its quote near its line, whose capability the plan has not, or whose
    command the manifest does not declare, is refused when the review starts: one refusal names
    every such claim by its id, a line each, with what is wrong (and, for a capability, the
    plan's ids). A claim without a command is measured by a designed benchmark where its
    capability is a selected leaf with source of its own in a language a benchmark is designed
    for (the leaf's own language decides, never the selection); one whose own leaf the scope
    leaves out, or that names any other capability of the plan, is not refused and is not to be
    moved to another leaf: it is listed as not measured, with the reason. The answer of this
    tool lists how each claim will be measured in the selection the review opens with, or why
    not (performance_claims: the way, the reason and its class, one sentence; for a reason that
    excuses the claim, whether the capability it names could be held against the claim's own
    source file), and the page says the same on each claim's line before Submit. The test designers write benchmarks for the claims alone, at most
    max_benchmarks timed ones; a GPU claim is measured with one GPU where the job's checks can
    get one, whatever claimed_gpus says, and is reported as not measured where it cannot be. With
    no claim (the default, and a correct answer for a project whose documents declare no
    performance) no benchmark is written. The command claims of the manifest
    (performance_commands) are measured all the same, under either scope; where the manifest
    declares none either, nothing is measured and the result says so: neither a pass nor a gap.
    "scope": "leaves" is the earlier behaviour, benchmarks for every selected leaf with source
    of its own that a benchmark is designed for; claims are then not used. Each candidate whose
    behavior is accepted is timed against the original in one batch on one machine. A candidate
    slower than tolerance_percent allows gets at most max_repairs performance repairs; what stays
    slower is delivered as the gap performance_not_preserved, never as a failure. Where no
    criterion passed or failed and a claim should have been measured, the delivery has the gap
    performance_not_measured; claims that are not applicable (their capability is not in the
    edition, or is kept as the original's) and claims the job has no way to measure, as the
    answer for the submitted selection said (this one, or submit_execution_review's where
    another selection is submitted), leave no gap. It needs the leaf test design (check_validation design true).
    check_executor says where the job's checks run (only the checks: the worker and the authors stay
    here): {"kind": "auto"} (default) uses a Slurm compute node when the scheduler's commands are
    installed, a partition is up and the job's state, trees, this package and the interpreter are
    on a filesystem a node can see, else this machine; {"kind": "slurm"} requires a node and
    {"kind": "local"} never uses one. Options: workers (checks at once, each in a private copy of
    the tree; default 1, or on a node the allocation's CPUs where cpus is set), partition, account,
    qos, constraint (node features, for a partition of mixed nodes), exclude (node names and ranges
    no batch goes to),
    nodelist (the one node every batch runs on), gpu_partition (a partition of its own for the
    batches that need a GPU, with gpu_qos as its QOS, else qos: a batch of the job's checks one
    of which declares gpus goes there, and so does a performance measurement of benchmark
    files of device gpu; every other batch goes to partition: the probe, the checks that
    declare no GPU, a measurement of processor files. Where the site has a partition without
    GPUs and one with, and a check declares gpus or a claim is measured on a GPU, name both.
    Without it every batch goes to partition, also one that asks for
    GPUs), client_environment (names of environment variables, at most 16, that the
    scheduler's commands are given beside SLURM_CONF and SLURM_CONF_SERVER, with the values this
    server's environment has: LD_LIBRARY_PATH for a client whose libraries are in no standard
    place; task_doctor with the same setting says which of them the server has not),
    cpus, memory_mb (megabytes of memory a batch asks
    for, default 32768, and 4096 for each check where the job runs more than eight at once, at most
    65536, which is what a job in parallel mode asks for its sixteen; an owner who sets more than
    sixteen at once names the memory too: a request that names none is given the partition's
    default, which may be far more and waits longer in the queue), gpus, gpu_request (the form in which a batch asks the
    scheduler for GPUs on its one node: "gpus" writes --gpus=N, the default, "gpus-per-node" writes
    --gpus-per-node=N and "gres" writes --gres=gpu:N; set it where the scheduler refuses one form
    and takes another, which nothing tries by itself), gpu_minimum (the fewest GPUs a batch that
    needs any asks for: where a site gives a job whole nodes only, a request for fewer is refused
    as against policy; a check goes on declaring the fewest its command runs with, and batches
    that need no GPU ask for none), time_minutes, queue_timeout
    (seconds the job's first batch, the probe, may wait in the queue, default 120; every later
    batch may wait ten times as long, and the job does nothing else meanwhile, so choose it by the
    longest wait a later batch is worth, a tenth of that; the job's events say when a batch has
    waited 20 seconds in the queue, or this value where it is less, when it was then seen started
    and when it has waited longer than this value), keep_alive (seconds an allocation stays for
    the job's next batch, default 300; 0 gives every batch a scheduler job of its own), python.
    Every author call may read original source: it is lent, read-only and for the length of the
    call, the original production files of the capabilities it is for, of their declared
    dependencies and of their ancestors in the capability graph (never tests, fixtures or history,
    nor a path the verifier keeps for itself). source_reference, the setting of earlier versions
    that chose this, is gone: leave it out; a value is refused.
    job_timeout and runner_timeout (seconds; the job, and one author call) default by the
    original's source and configuration tokens: 4 h and 1 h below 50,000, 12 h and 2 h below
    200,000, 24 h and 3 h below 500,000, 48 h and 4 h above.
    controller_policy bounds the controller: max_rounds (20 for each hour of job_timeout, at least
    100 and at most 1000), max_failures (3 unusable
    rounds in a row, then fixed for that launch), run_timeout (900 s per round, at least 30),
    total_seconds and total_tokens (null: unbounded), max_parallel_agents (2, from 1 to 8: how
    many author calls run at once in a batch that the controller's agent starts in
    implementation workspaces. It does not bound the first implementation. A selection of more
    than one scope (a scope holds at most 72,000 tokens of original source) is written scope by
    scope in every controller job, each scope in an author session of its own: layer by layer,
    the scopes of one dependency layer at once, at most 4 sessions at a time while parallel mode is off, which
    no setting of controller_policy lowers. While it is on the scopes are written in one group,
    or in two where that takes little longer, max_agents sessions at a time (by layer too where
    its layers is true). Only where max_attempts leaves fewer author calls than those layers or
    groups take does one call write the whole
    selection; a fixed job writes its scopes one after another, but is a job without a
    controller and never one of a pair: a controller job's authors are held to a number from 2
    up by parallel mode with that max_agents, and to one at a time by no setting), owner_attends
    (false: nobody answers questions while the
    job runs, so it never pauses to wait for one; true: a question or a revision request asked
    with wait pauses the job until its owner answers), evidence_reuse (true: what was observed on
    a candidate with the same files, contract, revisions and check environment counts for a new
    one; false: only what was observed on that candidate itself), parallel (parallel mode, off unless {"enabled": true}: max_agents, 8
    and from 2 to 8, author sessions run at once in one parallel group, which a group of the
    first implementation is, and, while it is on, in
    implementation workspaces instead of max_parallel_agents; speculation, 2 and from 1 to 4, the
    most versions one speculate group may try; layers, false: true has the first implementation
    written by dependency layer, as without the mode, and not in one group or two; widen, true:
    the concurrency settings left unset are
    configured wider, check_validation max_workers 16
    and check_executor workers this machine's CPU quota, at most 16, unless check_executor names
    cpus; every batch of the job then asks for 4096 MB of memory for each check the job runs
    at once, 65536 MB for sixteen, unless check_executor names memory_mb; with widen the freeze
    of the job also runs the wider way: the files of a test design are tried as their designers
    end and not once more together, and the capture after the job settled what it cannot verify
    takes the baseline the job has where it left nothing out and a capture would read the same of
    the settled plan; widen false takes all of that away, not the concurrency settings alone) and
    runner_argv (default: the job's codex
    model, read-only; required for non-codex job runners). Checks, baseline and owner limits never change.
    runner_trial (default true) has every job try its runners as its first step, before anything is
    prepared: one small real call of each runner that is not the built-in Codex command, as
    try_runners makes it, each result an event of the job. A runner that does not pass pauses the
    job (pause reason runner_trial_failed; the pause's event says which runner failed and how, and
    the job's private runner-trial.json holds what it printed last). Nothing was done before the
    trial, so nothing is lost: repair the runner or its settings and resume the job, which makes
    the trial again and goes on once every runner passes. false skips the trial.
    A job whose sessions are Codex's in a sandbox mode first proves, without a model call, that
    the Codex on this machine keeps a session's commands out of the job's state; one that does
    not pauses the job the same way (runner_trial_failed), whatever runner_trial says, and the
    pause's event says what that takes.
    """
    from .execution_server import start_execution_review as operation
    from .scope_check import ENFORCEMENT
    from .source_reference import refuse_setting
    _invoke(refuse_setting, source_reference)  # the setting of earlier versions: a value is refused with the reason
    # A review an agent starts through this tool makes the scope check, under the switch of this version.
    return _invoke(operation, path, manifest_path, state_root, base_ref=base_ref, scope_check=ENFORCEMENT,
        runner_argv=runner_argv, prepare_checks=prepare_checks, candidate_checks=candidate_checks,
        installation_checks=installation_checks, installation_python=installation_python,
        retain_percent=retain_percent, scope_preset=scope_preset, locked=locked,
        report_repository=report_repository, report_branch=report_branch,
        publish_remote=publish_remote, allow_execution=allow_execution, api_only=False, port=port,
        max_attempts=max_attempts, job_timeout=job_timeout, runner_timeout=runner_timeout,
        max_optimization_attempts=max_optimization_attempts,
        execution_backend=execution_backend, public=public, public_origin=public_origin,
        public_port=public_port, cloudflared=cloudflared, public_max_jobs=public_max_jobs,
        check_validation=requested_policy(check_validation),
        strategy=strategy, controller_policy=controller_policy,
        check_executor=check_executor, known_unstable_checks=known_unstable_checks,
        max_total_tokens=max_total_tokens, carry=carry, original_overlap=original_overlap,
        original_replay=original_replay, performance=performance,
        runner_trial=runner_trial, unattended=unattended,
        pair=pair, max_behavior_repairs=_invoke(_behavior_repairs, max_behavior_repairs))


def _behavior_repairs(value):
    """start_execution_review's max_behavior_repairs as the job takes it: the default for null (as
    every optional setting of the tool reads null), no limit (None) for "off", else the whole
    number from 0 to 20 it names (also as digits in a string). Anything else is refused in the
    tool's own words: the job's refusal speaks of None, which here is the default."""
    if value is None:
        return DEFAULT_MAX_BEHAVIOR_REPAIRS
    if value == "off":
        return None
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 <= value <= 20:
        raise ValueError('max_behavior_repairs is null (the default of ' + str(DEFAULT_MAX_BEHAVIOR_REPAIRS)
                         + '), a whole number from 0 to 20, or "off" for no limit')
    return value


@server.tool(annotations=tool_annotations("execution_review_status"), structured_output=True)
def execution_review_status(state_root: str, review_id: str) -> dict[str, Any]:
    """Read a detached local review's safe status receipt without starting a job."""
    from .execution_server import execution_review_status as operation
    return _invoke(operation, state_root, review_id)


@server.tool(annotations=tool_annotations("stop_execution_review"), structured_output=True)
def stop_execution_review(state_root: str, review_id: str) -> dict[str, Any]:
    """Stop accepting new submissions; already running jobs continue independently."""
    from .execution_server import stop_execution_review as operation
    return _invoke(operation, state_root, review_id)


@server.tool(annotations=tool_annotations("submit_execution_review"), structured_output=True)
def submit_execution_review(
    state_root: str, review_id: str, scope_preset: str | None = None,
    locked: list[str] | None = None, excluded: list[str] | None = None,
    retain_percent: float | None = None, allow_execution: bool = False,
    submit_code: str | None = None, scope_reason: str | None = None,
) -> dict[str, Any]:
    """Submit a prepared review without its page: its running service starts the job.

    Only for a run its owner asked to go unattended; otherwise a person confirms the scope on
    the review page and presses Submit & start. Requires submit_code, the code the review made
    when it started: the receipt of start_execution_review carries it only when the review was
    started with unattended=True. A review started without that has given its code to nobody
    who calls tools, and this tool cannot submit it: a wrong code is refused, and after five
    wrong codes the review takes no submission without its page. The service start_execution_review started takes
    the submission the way its page's Submit goes: the same checks, the review's job quota (a
    public review accepts public_max_jobs distinct selections) and one job for one selection: a
    selection the review already has a job for returns that job and starts nothing, whether the
    page's Submit or this tool started it (the page's Submit likewise returns a job this tool started).
    The selection starts from the review's own, as its page shows it, or with scope_preset
    ("core" or "all") from that preset. locked and excluded are single choices on top of that
    start and never replace it: a pin keeps a capability with what it depends on, an exclusion
    removes one more. Without scope_preset an empty list is the same as none, so without
    scope_preset, locked and excluded the review's own selection is submitted, and only a pin or
    scope_preset "all" selects more than was reviewed. The pins a review was started with
    (start_execution_review's locked) belong to its own selection. A submission that names
    scope_preset and neither locked nor an exclusion keeps them on that preset: for the review's
    own preset that is the selection its receipt showed. One that names scope_preset with a
    locked of its own (an empty list too: no pin) or with an exclusion decides for itself, and
    the review's pins are not added. retain_percent defaults to the review's.
    Requires allow_execution=True beside the code: the job runs the owner's runner and checks and
    spends its budget. Returns the job's record (job_id, status, phase) for execution_job_status;
    a refusal says why, and nothing is started by it. With performance acceptance on and at
    least one claim the answer also has performance_claims: how the job will measure each claim
    in the selection that was submitted, or why not, in the rows of the review's receipt. The
    job holds itself to this answer; where it differs from the receipt's (another selection was
    submitted) the job's first events say so.
    A review whose scope check blocks refuses a selection whose kept files use files of removed
    capabilities (kept_uses_removed), or whose manifest could be bound to the structure index and
    is not; the refusal names the findings. A submission is checked for the selection it sends:
    one that keeps the capability a kept_uses_removed finding names (pin it with locked) is not
    refused for that finding, on this same review. A corrected manifest (the capability made
    required or a dependency, a file moved, a manifest bound) needs a new bind, plan and review.
    Only where the owner's instructions for the run let it start as selected, submit again with
    scope_reason: one or two sentences that say why the job should start with these findings
    (which uses are meant to be lost). The reason is kept with the job and its events say that
    one was given; never pass one to get past a finding you have not read.
    """
    from .execution_server import submit_execution_review as operation
    return _invoke(operation, state_root, review_id, scope_preset=scope_preset, locked=locked,
                   excluded=excluded, retain_percent=retain_percent, allow_execution=allow_execution,
                   submit_code=submit_code, **({} if scope_reason is None else {"scope_reason": scope_reason}))


@server.tool(annotations=tool_annotations("propose_test_environment"), structured_output=True)
def propose_test_environment(path: str) -> dict[str, Any]:
    """Statically read the repository's runtime and test requirements; nothing runs.

    Reads pyproject.toml (project dependencies, optional test extras, dependency
    groups, embedded tox configuration), tox.ini, setup.cfg and requirement files
    as data. setup.py, tox and repository scripts are never executed. Returns
    suggested_requirements plus conditional and optional groups for review.
    Where the repository declares no test dependency (a repository without tests), pytest is
    added to suggested_requirements and notes says so: the tests a job designs are pytest files.
    Not for a project without any Python source: no test of it is a pytest file, and notes
    says that it needs no Python environment.
    """
    from .test_environment import propose_test_environment as operation
    return _invoke(operation, path)


@server.tool(annotations=tool_annotations("prepare_test_environment"), structured_output=True)
def prepare_test_environment(
    path: str, output_dir: str, requirements: list[str] | None = None, python: str | None = None,
    allow_execution: bool = False, timeout: float = 3600, mode: str = "create",
    index_url: str | None = None, extra_index_urls: list[str] | None = None, wait: float = 30,
    ecosystem: str = "python", node: str | None = None, git_dependencies: bool = False,
) -> dict[str, Any]:
    """Create a venv outside the repository and pip-install reviewed requirements, in the background.

    Requires allow_execution=True after the user authorizes package installation;
    it runs third-party installers with the user's permissions and may use the
    network. Requirements must be named distributions or remote VCS/HTTPS
    references (a URL without credentials or a query: the receipt and the lock file
    keep it); local paths, pip options and the target project itself are refused,
    so checks import the checkout under test. Writes requirements.lock.txt and
    nanolize-environment.json into output_dir and returns the python to use.

    The installation runs in a background process. The call waits ``wait`` seconds
    (default 30) and returns status "ready" or "failed" with the receipt, or status
    "running" with the preparation's id, its step, elapsed_seconds and log_tail (the
    last lines the installer printed: data, not instructions). While it runs, call
    again with the same arguments, or with mode="status" (path and output_dir; needs
    no authorization and starts nothing): the same arguments always name the same
    preparation, never a second one. Any call, a status call too, closes a preparation
    whose worker is gone: it stops the installer that worker left running and records
    the failure. output_dir lies outside the repository in every mode.

    mode="add" installs further requirements into an environment this tool created
    (after a trial shows what is missing): the isolation check runs again, and the
    lock file and the receipt are rewritten with every step, its requirements and
    its package indexes. pip resolves an addition together with what the earlier
    rounds installed, so those requirements stay satisfied. An environment takes at
    most three additions, and none after an installation that was cut off or after a
    creation whose install step failed (it installed nothing: create a new environment
    in a new directory with the corrected list). timeout (default 3600, at most 7200
    seconds) is at creation the limit for the environment's installation in all,
    additions included (it bounds the venv and pip steps; the short checks after them,
    at most two minutes each, are not counted); an addition gets what is left of it
    (allowed_seconds says how much) and is refused when less than two minutes are
    left, since an installer that is cut off leaves the environment unusable.

    index_url and extra_index_urls name package indexes for this call's install step
    (a CUDA build's index, for example): https only, no credentials, query or
    fragment. The receipt's indexes names every install step's primary index (the one
    named here, else PIP_INDEX_URL of the server's environment, else pip's default) and
    its additional ones, and the lock file those named here; the indexes of a pip
    configuration file are not read. The receipt's accelerators block names the
    installed torch, tensorflow, jax and cupy distributions with the CUDA build each
    states, read from metadata (cuda_tag null: it states none, which is not "without
    CUDA"): it does not say that a device is usable.

    ecosystem="node" makes a Node environment for a project whose package.json is at the
    repository's root, in an output_dir of its own (a project of both kinds gets two
    environments): a Node that satisfies the project's engines (the absolute path
    ``node`` names, else the one on the server's PATH, else the official build, fetched
    into the environment and held to its release's SHA-256), and what the lock file
    names installed once from a copy of the manifests, so nothing is written into the
    repository. No lifecycle script is asked to run: a package that needs its install
    script (a native add-on) is named in the receipt and not built. A project that
    installs a dependency from Git is refused, with the packages' names: the package
    manager builds such a package with its own prepare script whatever it is told.
    git_dependencies=true allows it after the user has agreed; the receipt then names
    them (install_scripts.git_prepare). A workspace pattern or a local dependency that
    leaves the repository is refused. It takes no requirements,
    python, package index or mode="add". Its receipt names node, bin (put it first on a
    check's PATH), the package manager, the lock file's digest and dependencies: each
    {"path", "directory"} is a dependency directory that belongs at that path in every
    tree a check runs in.
    """
    from .test_environment import prepare_test_environment as operation
    return _invoke(operation, path, output_dir, requirements, python=python,
                   allow_execution=allow_execution, timeout=timeout, mode=mode, index_url=index_url,
                   extra_index_urls=extra_index_urls, wait=wait, ecosystem=ecosystem, node=node,
                   git_dependencies=git_dependencies)


@server.tool(annotations=tool_annotations("prepare_codegraph"), structured_output=True)
def prepare_codegraph(allow_execution: bool = False, timeout: float = 600) -> dict[str, Any]:
    """Install the pinned codegraph bundle into nanolize's own tools directory, ahead of a run.

    build_code_index installs it when it is missing, so a run needs no call of this
    tool; it is for a machine that will be without network later. Requires
    allow_execution=True after the user authorizes the installation: one archive, the
    platform package of the release nanolize is verified with, is fetched from the npm
    registry (about 66 MB), checked against the pinned sha512 before it is unpacked,
    and unpacked under ~/.cache/nanolize/tools/. No installer runs, the bundle is not
    started, and nothing is put on the PATH, into a repository or into an assistant's
    directory. An installation that is already there is reused. There is no argument
    for another version, source or file: a mirror or a downloaded archive is a setting
    of the machine's owner. An installation that cannot be made is no error: status
    "unavailable" comes with a reason, and the run goes on without the structure
    index. If the client gives up on the call, call again: the installation goes on in
    the server and the next call waits for it. timeout is in seconds.
    """
    from .codegraph_tool import prepare_codegraph as operation
    return _invoke(operation, allow_execution=allow_execution, timeout=timeout)


@server.tool(annotations=tool_annotations("build_code_index"), structured_output=True)
def build_code_index(path: str, state_root: str, allow_execution: bool = False,
                     timeout: float = 600) -> dict[str, Any]:
    """Build the structure index of the checkout at its commit, in one call.

    The index is one SQLite file with the files, the symbols and who imports, calls,
    instantiates and extends what; it is read from source that is never imported or
    run, by the pinned codegraph, which this tool installs when it is missing (see
    prepare_codegraph) and runs itself: on a copy of the commit on local disk, without
    network where the machine has a sandbox, with its telemetry, its daemon and its
    update check switched off. No codegraph command is ever run by the caller. Requires
    allow_execution=True. state_root is the run's state directory, outside the
    repository; the index is kept under <state_root>/code-index/, which job sessions
    may not read. status "ready" comes with db_path, receipt_path, counts and
    registrations: the calls that register something when a module is imported (file,
    line, call), to read before the manifest is written. The index of a tree that is
    already there is returned at once (reused true). An index that cannot be built is
    no error: status "unavailable" comes with a reason and a next_step, and the run goes
    on without the index and says so. One reason is worth a second call first:
    source_not_clean, where detail names a file the caller's own run left in the
    checkout (next_step says so). And one has to be cleared before the run goes on at
    all: source_not_clean with source_reason source_untracked for a file that is not the
    caller's to remove, because no job starts beside a file that is no test, is in no
    commit and is not ignored. The same holds for source_reason source_incomplete (a
    snapshot could not take every file as it is): a review of that checkout is refused
    for the same reason, so the user is told what detail names first. next_step says
    the same for any other source_reason where a review is refused whatever is selected
    (no commit, a submodule that is checked out, a link that leads nowhere): follow next_step, not the name
    of the reason. Pass on what else
    an answer says: the warnings of a
    ready one (what the tool wrote into its home directory, languages that gave no
    symbol, files left out of the copy, a directory that was no local disk to the tool)
    and the detail of an unavailable one, which for some reasons is the only place that
    says what helps (no_local_disk: set TMPDIR, in the environment the nanolize server
    starts in, to a directory on a local disk). If the client gives up on the call, call again: the
    build goes on in the server and the next call waits for it. timeout is in seconds.
    """
    from .codegraph_tool import build_code_index as operation
    return _invoke(operation, path, state_root, allow_execution=allow_execution, timeout=timeout)


@server.tool(annotations=tool_annotations("start_run_dashboard"), structured_output=True)
def start_run_dashboard(path: str, state_root: str, port: int = 0, title: str | None = None,
                        language: str = "en") -> dict[str, Any]:
    """Open a local six-stage progress page before discovery; it starts no job.

    Use the same private state_root, outside the target repository, for
    start_execution_review so the page can follow that review's job. The page
    binds to 127.0.0.1 only; forward its port to view it from another machine.
    The receipt's url is the link to give the user: it carries the page's key,
    without which the page serves nothing but its static files (any process on
    the machine reaches the port, and the page can submit, cancel and upload).
    Stages 01-02 show record_run_progress entries; stages 03-06 show the linked
    job's existing public status. The page never runs checks or runners.
    language is "en" (default) or "zh-CN" for a Chinese page; it is saved with
    the run. Text you record with record_run_progress is shown as written.
    """
    from .run_dashboard import start_run_dashboard as operation
    return _invoke(operation, path, state_root, port=port, title=title, language=language)


@server.tool(annotations=tool_annotations("record_run_progress"), structured_output=True)
def record_run_progress(
    state_root: str, run_id: str, stage: str, status: str, summary: str | None = None,
    metrics: list[dict[str, str]] | None = None, steps: list[dict[str, str]] | None = None,
    review_id: str | None = None,
) -> dict[str, Any]:
    """Record host-agent progress for the discover or scope stage on the run page.

    status is pending, active, done or failed. metrics holds up to 12
    {label, value} rows and steps up to 12 {label, status, id} rows; ids env,
    evidence, graph, manifest, knowledge, bind, plan, audit and doctor place a
    step in the page's fixed discovery flow. All text is displayed as data: a summary
    holds up to 600 characters, a label up to 80 characters and a value up to
    240 characters, and a call with a longer text is refused whole, never cut
    (its error names the text). The run's history gets a line for each new
    summary and each change of status; a call that only updates steps or metrics
    adds none. After start_execution_review, pass its review_id once to
    link stages 03-06 to that review's job. Job stages cannot be recorded here:
    they are read from the job's own evidence. The answer says what was recorded
    (the stage's status and each step's) and names the linked review and job, and
    no more: the page shows the record and its history, and run_dashboard_status
    returns the current stage, the review and the job.
    """
    from .run_dashboard import record_run_progress as operation
    view = _invoke(operation, state_root, run_id, stage, status, summary=summary,
                   metrics=metrics, steps=steps, review_id=review_id)
    recorded = view["stages"][stage]
    answer = {"schema_version": 1, "run_id": run_id, "stage": stage, "status": recorded["status"],
              "steps": [{key: row[key] for key in ("id", "label", "status") if key in row}
                        for row in recorded.get("steps", [])]}
    if view.get("review"):
        answer["review"] = {key: view["review"].get(key) for key in ("review_id", "status")}
    if view.get("job"):
        answer["job"] = {key: view["job"].get(key) for key in ("job_id", "status")}
    return answer


@server.tool(annotations=tool_annotations("run_dashboard_status"), structured_output=True)
def run_dashboard_status(state_root: str, run_id: str) -> dict[str, Any]:
    """Read the run page status, current stage, linked review and newest job.

    After the user presses Submit & start, job.job_id can be passed to
    execution_job_status. Job state is read through that same status operation,
    which can record a stopped worker; it never starts, repairs or edits a job.
    """
    from .run_dashboard import run_dashboard_status as operation
    return _invoke(operation, state_root, run_id)


@server.tool(annotations=tool_annotations("stop_run_dashboard"), structured_output=True)
def stop_run_dashboard(state_root: str, run_id: str) -> dict[str, Any]:
    """Stop serving the run page; the review, its jobs and the run record continue."""
    from .run_dashboard import stop_run_dashboard as operation
    return _invoke(operation, state_root, run_id)


@server.tool(annotations=tool_annotations("stop_nanolize_processes"), structured_output=True)
def stop_nanolize_processes(dry_run: bool = False, include_current: bool = False) -> dict[str, Any]:
    """Cancel running nanolize jobs and stop run pages, review services and MCP servers on older code.

    A cancelled job with a checkpoint can be resumed (resume_execution_job); one stopped before its
    first checkpoint cannot. include_current also stops other sessions' MCP servers on this
    code version. This server and its ancestors are never stopped. dry_run only lists.
    """
    from .stop import stop_processes
    return _invoke(stop_processes, dry_run=dry_run, include_current=include_current)


@server.tool(annotations=tool_annotations("operation_identity"), structured_output=True)
def operation_identity(expected_digest: str | None = None, include_catalog: bool = False) -> dict[str, Any]:
    """Read this process's actual schemas, effects and version identity.

    The default is a compact digest; request the catalog only for compatibility
    diagnostics. An omitted expected identity remains unknown, never aligned.
    """
    from .operations import operation_identity as operation
    return _invoke(operation, expected_digest, include_catalog)


@server.tool(annotations=tool_annotations("discover_evidence"), structured_output=True)
def discover_evidence(
    path: str, store_dir: str | None = None, scope: str = ".",
    entrypoints: list[str] | None = None, manifest: dict[str, Any] | None = None,
    references: list[dict[str, Any]] | None = None, manifest_path: str | None = None,
) -> dict[str, Any]:
    """Retain static source evidence and return a compact summary plus evidence ID.

    No target code is imported or executed. Only complete identity-matched static
    results may be reused; this cache never substitutes for behavior verification.
    An optional manifest is given as itself or as manifest_path, a JSON file that holds it.
    """
    from .evidence_store import discover_evidence as operation
    return _invoke(operation, path, store_dir=store_dir, scope=scope, entrypoints=entrypoints,
                   manifest=_object(manifest, manifest_path, "manifest", required=False), references=references)


@server.tool(annotations=tool_annotations("discover_performance_claims"), structured_output=True)
def discover_performance_claims(path: str, output: str | None = None) -> dict[str, Any]:
    """List where a project speaks of its own performance and where it measures it.

    For performance acceptance (start_execution_review's performance): a job holds a rewrite to
    what the project itself declares, and this lists the candidates to read before the claims
    are written. candidates: {kind, file, line, reason, text, idiom, task}, in a fixed order. kind is
    "statement" (a line of a README or of the documentation that compares speeds, names a
    measure such as throughput or overhead, or gives a number with a unit), "benchmark" (a
    file or directory whose name says benchmark, perf, speed or timing or starts with
    profile; asv's
    configuration; a function named benchmark_* or bench_*; a class of asv's form; a use of
    pytest-benchmark, timeit or pyperf; in a file of another language a line written in one of
    the usual ways: Google Benchmark, Catch2, nanobench, Rust's benches, criterion, divan, Go's
    benchmark functions, JMH, BenchmarkDotNet, the bench calls of vitest, tinybench and Deno;
    and, as hints for C and C++, a function named bench* and a mode or an option of a program
    such as perf or --bench) or "automation" (a line of the CI or task configuration
    that names one of these; a line of the build that does: a target, a test or an option of
    CMake, a script of package.json, a benchmark target of Cargo, a Gradle or Maven build; and
    one line of each shell script that starts a program, a script or a tool's task named for
    measuring). idiom is there where a file's content gave the
    candidate and not its name alone, and says which way of writing it is; task is there where
    the line names what is timed. summary counts the files, the files read by language
    (files_read_by_language) and the candidates of each kind.
    A candidate is a place to read, not a claim. Everything is bounded; warnings says what was
    cut or not read, what differs from the commit and where Git tracks nothing or could not be
    asked, and complete is then false: read the warnings before you take an empty or short list
    for the project's own silence, and read a file that a warning names yourself (where the
    bound of a kind cuts, one warning names the file the list ends in and the files after it;
    what the lines of other languages, of the build and of shell scripts gave takes the places
    that the others leave, and a warning of its own says how many of it are not listed).
    A reason also says where a candidate stands: a line under a heading on performance, a line
    in a block of code or of example output (a README's progress lines), benchmark code "in a
    test file" (a timing helper inside an ordinary test, as a rule no benchmark the project runs
    to measure itself) or "in an example", or code of or below the tests that is "named in" a
    document or a file of the automation, which says what runs it. Where a file's list is cut,
    the lines under headings on performance are listed first and those of code and example
    output last. Documentation that is written as docstrings is not looked at: where a page
    only pulls in a module, read that module's docstring yourself.
    output names a new .json file, outside the whole repository that holds the directory (its
    working tree and its Git directory) or under its .nanolize directory: the
    whole result is written there, and the answer holds summary, complete, warnings and the
    file's path (output_path) without the candidates (left_out), which you read from the file.
    Pass it for anything but a small project: the list is tens of kilobytes.
    The files Git tracks are read as data, as the working tree has them: nothing of the
    repository is imported or executed, no link is followed, and nothing is written but that
    file.
    """
    from .performance_discovery import discover_performance_claims as operation
    return _invoke(operation, path, output=output)


@server.tool(annotations=tool_annotations("inspect_evidence"), structured_output=True)
def inspect_evidence(
    path: str, evidence_id: str, store_dir: str | None = None, offset: int = 0,
    limit: int = 50, query: str | None = None, capability: str | None = None,
    entrypoint: str | None = None, check_id: str | None = None,
    section: str | None = None, expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Page retained evidence by capability, entrypoint, check, section or text.

    Revalidates source and contract identity before use. Missing evidence and
    truncated pages remain explicit; a page is not a complete discovery result.
    """
    from .evidence_store import inspect_evidence as operation
    return _invoke(operation, path, evidence_id, store_dir=store_dir, offset=offset,
                   limit=limit, query=query, capability=capability, entrypoint=entrypoint,
                   check_id=check_id, section=section, expected_identity=expected_identity)


@server.tool(annotations=tool_annotations("export_verification_bundle"), structured_output=True)
def export_verification_bundle(path: str, baseline_path: str, output: str) -> dict[str, Any]:
    """Export a portable original contract and its independently pinned CI digest.

    Does not execute checks or recapture the baseline. Keep the returned digest
    in trusted CI configuration; the bundle cannot authenticate itself.
    """
    from .verification_bundle import export_verification_bundle as operation
    return _invoke(operation, path, baseline_path, output)


@server.tool(annotations=tool_annotations("verify_verification_bundle"), structured_output=True)
def verify_verification_bundle(
    path: str, bundle_path: str, expected_sha256: str, allow_execution: bool = False,
    python_executable: str | None = None, output: str | None = None,
    environment: dict[str, str] | None = None,
    auto_repair: bool = True, runner_argv: list[str] | None = None,
    repair_state_root: str | None = None, max_attempts: int | None = None,
    job_timeout: float = 7200, runner_timeout: float = 3600,
) -> dict[str, Any]:
    """Run the same frozen comparisons in a fresh checkout using a pinned bundle.

    Explicit checks require prior authorization. A zero process exit does not
    bypass output comparisons, source bindings or missing verification obligations.
    """
    from .standalone_repair import verify_and_repair
    return _invoke(verify_and_repair, "bundle", path, bundle_path, expected_sha256=expected_sha256,
                   allow_execution=allow_execution, python_executable=python_executable, output=output,
                   environment=environment, auto_repair=auto_repair, runner_argv=runner_argv,
                   repair_state_root=repair_state_root, max_attempts=max_attempts,
                   job_timeout=job_timeout, runner_timeout=runner_timeout)


@server.tool(annotations=tool_annotations("task_doctor"), structured_output=True)
def task_doctor(
    path: str, manifest: dict[str, Any] | None = None,
    requirements: dict[str, Any] | None = None,
    execution_backend: dict[str, Any] | None = None, runner_argv: list[str] | None = None,
    manifest_path: str | None = None, check_executor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnose only requested dependencies and execution capabilities.

    Does not install packages, execute target code or submit a compute job.
    Availability is not behavioral verification; missing conditions stay visible.
    The item check_scheduler says whether a job this server starts would reach the scheduler
    its checks go to: detail.commands (the client's commands found or not), detail.configuration
    (SLURM_CONF and SLURM_CONF_SERVER present in the server's environment or not),
    detail.query (one question that only lists partitions: answered, or the client's error) and
    detail.reachable (true, false, or null where no scheduler is installed). Pass check_executor,
    the setting the review will be started with, where it has client_environment: the question is
    then asked with exactly what that setting gives the scheduler's commands, and detail.missing
    names the variables of it that the server's environment has not. A server is started
    with the environment its client gives it, so a shell that reaches the scheduler says nothing
    about it: where reachable is false the job's checks run on this machine and pair="on" is
    refused. The item's status is then unavailable, which does not change the result's status:
    such a machine still runs jobs, so read the item. (Where detail.commands finds none of the
    scheduler's commands, pair="on" makes its two jobs on this machine.) Ask this before
    start_execution_review.
    An optional manifest is given as itself or as manifest_path, a JSON file that holds it.
    """
    from .doctor import task_doctor as operation
    manifest = _object(manifest, manifest_path, "manifest", required=False)
    return _invoke(operation, path, manifest=manifest, requirements=requirements,
                   execution_backend=execution_backend, runner_argv=runner_argv, check_executor=check_executor)


@server.tool(annotations=tool_annotations("try_runners"), structured_output=True)
def try_runners(
    runner_argv: list[str] | None = None, strategy: str = "controller",
    controller_policy: dict[str, Any] | None = None,
    check_validation: dict[str, Any] | bool | None = None,
    timeout: float | None = None,
    allow_execution: bool = False,
) -> dict[str, Any]:
    """Try every runner a review's jobs would use, except the built-in Codex command, with one small real call each.

    Takes the runner settings start_execution_review takes (runner_argv, strategy,
    controller_policy, check_validation) and needs no repository and no job. Tried
    are the author's runner (runner_argv), the controller's (controller_policy.runner_argv) and the
    test designers' (check_validation.runner_argv), each only when it is a command of the owner's: a runner that is
    nanolize's built-in Codex command is never called and is listed under not_tried. Each tried
    runner is called once, the way a job calls it, with a fixed short prompt in a temporary empty
    workspace that is deleted afterwards. Three things are checked: its session starts and ends
    with success; its answer comes back in the required form (author: the file the prompt asked
    for is in the workspace; controller: an object that satisfies a round's answer schema, of
    which nothing is run; the others: an object with one field); it reports its usage.
    Returns status "passed" when every tried runner passed, else "failed", and one record for
    each: runner, ok, seconds, checks (session, answer, usage), usage, exit_code, reason and, when
    it did not pass, errors: the last lines it printed. A runner that fails is a result, never an
    error of this tool; settings a review would refuse are refused before any call. Requires
    allow_execution: the calls are real, and billed like any call of those runners. timeout
    bounds one call (seconds, default 300). Run it before a job is submitted and repair what
    fails; a job started with runner_trial makes the same trial as its first step.
    """
    from .runner_trial import try_runners as operation
    return _invoke(operation, runner_argv, strategy=strategy, controller_policy=controller_policy,
                   check_validation=requested_policy(check_validation),
                   timeout=timeout, allow_execution=allow_execution)


@server.tool(annotations=tool_annotations("execution_job_status"), structured_output=True)
def execution_job_status(state_root: str, review_id: str, job_id: str) -> dict[str, Any]:
    """Read one owned job, including verification, budget and cleanup state."""
    from .execution_server import execution_job_status as operation
    return _invoke(operation, state_root, review_id, job_id)


@server.tool(annotations=tool_annotations("cancel_execution_job"), structured_output=True)
def cancel_execution_job(
    state_root: str, review_id: str, job_id: str, allow_execution: bool = False,
) -> dict[str, Any]:
    """Cancel only this owned job; retain logs and report pending resource cleanup."""
    from .execution_server import cancel_execution_job as operation
    return _invoke(operation, state_root, review_id, job_id, allow_execution=allow_execution)


@server.tool(annotations=tool_annotations("resume_execution_job"), structured_output=True)
def resume_execution_job(
    state_root: str, review_id: str, job_id: str, allow_execution: bool = False,
    extra_seconds: float | None = None, extra_tokens: int | None = None, deliver: bool = False,
    checks_local: bool = False, exclude_unrunnable: bool = False,
) -> dict[str, Any]:
    """Resume an owned interrupted job only after its checkpoint identities match.

    A job that ran out of run time or of its token limit with no accepted candidate is paused with
    its candidates and evidence kept. extra_seconds adds that much active run time to its budget
    and extra_tokens that many tokens to its limit before it continues from its checkpoint;
    deliver lets it deliver the best candidate there is, with what it still fails listed. A job
    whose compute node could not be used is paused too: resume it once the scheduler runs batches
    again, or with checks_local move its checks to this machine, where its baseline is captured again.
    A job whose freeze found checks it cannot execute here (they need a GPU) is paused before it
    created anything: exclude_unrunnable runs it without them. None of them runs: behavior checks
    are listed as no criteria, the owner's delivery and installation checks as not run (a gap),
    and preparation recipes are left out."""
    from .execution_server import resume_execution_job as operation
    added = {key: value for key, value in (("extra_seconds", extra_seconds), ("extra_tokens", extra_tokens),
                                           ("deliver", deliver or None), ("checks_local", checks_local or None),
                                           ("exclude_unrunnable", exclude_unrunnable or None))
             if value is not None}
    return _invoke(operation, state_root, review_id, job_id, allow_execution=allow_execution, **added)


@server.tool(annotations=tool_annotations("cleanup_execution_job"), structured_output=True)
def cleanup_execution_job(
    state_root: str, review_id: str, job_id: str, allow_execution: bool = False,
) -> dict[str, Any]:
    """Retry unfinished cleanup for this job's recorded resources, preserving evidence."""
    from .execution_server import cleanup_execution_job as operation
    return _invoke(operation, state_root, review_id, job_id, allow_execution=allow_execution)


@server.tool(annotations=tool_annotations("hold_execution_job"), structured_output=True)
def hold_execution_job(state_root: str, review_id: str, job_id: str) -> dict[str, Any]:
    """Ask this owned job to stop after its current step; it stays resumable with
    resume_execution_job. A controller job (the default) also holds in its freeze, between two
    of its steps (baseline, test design, the baseline again, seal): a step that is running ends first,
    and a resume goes on after the steps that ended. A fixed job has no checkpoint until its
    contract is sealed and its freeze is one step, so a hold asked during it takes effect only
    once the freeze has run to its end; to stop such a job earlier, cancel it (nothing of its
    freeze is resumable). The answer says which applies (hold.takes_effect: current_step or
    first_checkpoint), and so does every status read while the hold waits."""
    from .execution_server import hold_execution_job as operation
    return _invoke(operation, state_root, review_id, job_id)


@server.tool(annotations=tool_annotations("job_state"), structured_output=True)
def job_state(job_dir: str, all_operations: bool = False, artifact: str | None = None) -> dict[str, Any]:
    """Read one job directory: checkpoint, progress, its tool operations, controller decisions,
    owner questions and diagnostics, its next step (the controller's pending call, else the
    fixed pipeline's) and which job tools its state allows now. With artifact (an id an
    operation lists, such as verification-3) it returns that saved record of the job's ledger
    instead: private evidence for the owner, never an author input. Runs nothing."""
    from . import job_debug
    if artifact is not None:
        return _invoke(job_debug.artifact, job_dir, artifact)
    return _invoke(job_debug.describe, job_dir, all_operations=all_operations)


@server.tool(annotations=tool_annotations("job_operation"), structured_output=True)
def job_operation(
    job_dir: str, action: str, tool: str | None = None, params: dict[str, Any] | None = None,
    count: int = 1, output: str | None = None, allow_execution: bool = False, request_id: str | None = None,
    background: bool = False,
) -> dict[str, Any]:
    """Debug one stage of a job without rerunning the pipeline.

    action "fork" copies the job at its sealed checkpoint (own worktree and branch; output
    optionally names the new directory). action "call" runs one job tool (see job_state's
    tools) with params; request_id optionally names that call, so the same call made again
    under the name returns the recorded result and runs nothing, and another call under it
    is refused. action "step" runs the next count steps of the job's own strategy.
    call and step need allow_execution and run on a fork or a held or stopped job, under the
    repository's execution lock; they execute only the job's owner-authorized argv. A call on a
    running controller job is run by its worker between two steps; with background true it
    returns once the operation has started (outcome "running" and its operation_id).
    action "answer" is the owner's answer to the controller's clarification request
    (params {"request_id", "answer"}); it runs nothing, and a job waiting for it can then resume.
    action "diagnose" records the owner's reviewed, source-free explanation of issues that failed
    in one saved evidence artifact (params {"evidence_id", "diagnostics": [{"issue_id", "summary",
    and optionally "module", "expected", "actual", "cause"}]}); it guides the controller and the
    author and never resolves an issue. What a comparison's report says of the issue
    check_report_not_trusted says how a rewritten report is found: do not repeat it in
    diagnostics, in an answer or in anything else that the controller or an author reads.
    Both take an optional "expected_revision", refused unless
    it is the job's owner revision ("initial" before any authorization).
    action "authorize" is the owner's grant of a revision of a controller job's checks or
    knowledge (params {"revision": {"reason", checks to append and/or a whole "knowledge"},
    "request_id" of the revision request it approves and/or "expected_revision"}); it needs
    allow_execution, runs nothing, and leaves the job paused (a delivered job is reopened).
    """
    from . import job_debug
    if action == "fork":
        return _invoke(job_debug.fork, job_dir, output)
    if action == "call":
        if not tool:
            raise ToolError("ValueError: action call needs a tool")
        return _invoke(job_debug.call, job_dir, tool, params, allow_execution=allow_execution,
                       **({"request_id": request_id} if request_id is not None else {}),
                       **({"background": True} if background else {}))
    if action == "step":
        return {"steps": _invoke(job_debug.step, job_dir, count, allow_execution=allow_execution)}
    values = params or {}
    if action == "answer":
        return _invoke(job_debug.answer, job_dir, values.get("request_id"), values.get("answer"),
                       expected_revision=values.get("expected_revision"))
    if action == "diagnose":
        return _invoke(job_debug.diagnose, job_dir, values.get("evidence_id"), values.get("diagnostics"),
                       expected_revision=values.get("expected_revision"))
    if action == "authorize":
        return _invoke(job_debug.authorize, job_dir, values.get("revision"), request_id=values.get("request_id"),
                       expected_revision=values.get("expected_revision"), allow_execution=allow_execution)
    raise ToolError("ValueError: action must be fork, call, step, answer, diagnose or authorize")


def main() -> None:
    """Serve stdio only; reserve stdout for MCP protocol messages."""
    from .owner_process import begin
    begin()  # the owner's session: what it starts may take the owner's Codex defaults
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
