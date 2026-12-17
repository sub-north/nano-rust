# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoring inputs and verifier-owned integration for graph rewrites.

This is a workflow boundary on a shared filesystem, not an operating-system
sandbox or a proof that an arbitrary runner cannot read unrelated files.
"""

from __future__ import annotations

import ast
import configparser
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

from . import prompts
from .records import read_object
from .repository import (AGENT_DIRECTORIES, DEPENDENCY_FILES, SKIP_DIRS, UNMEASURED_DIRS, classify,
                         collected_as_test, collected_name, fingerprint, git_directory,
                         is_private_state, is_skipped_dir, pytest_collection, pytest_naming, run_git,
                         setup_test, submodule_entries)
from .repository import node_packages as repository_node_packages
from .rewrite_policy import author_budget, policy_instructions, rewrite_policy

CONTROL = ".nanolize-rewrite"
REPORT_MAPPING = "nanolize-report-mapping.json"
# In CONTROL: the paths that are the verifier's, by name (install_verifier_files).
VERIFIER_FILES = "verifier-files.json"
MAX_VERIFIER_PATHS = 200
SKIPPED = set(SKIP_DIRS) | {CONTROL}
# In UNMEASURED_DIRS generated implementation is rejected. Original files there stay
# in the candidate unchanged as verifier-owned, unmeasured input; a virtual
# environment (an ``env`` with pyvenv.cfg) is runtime state.
# Runner build outputs at the top level of the authoring workspace are not
# delivered; they are reported and left out instead of rejecting the attempt.
TOP_LEVEL_OUTPUT_DIRS = frozenset({"build", "dist", "target", ".next"})
# What other tools run or obey when they meet it in a repository: an agent's instructions and
# settings, a CI service's workflows, an editor's tasks, hook configuration. A candidate carries
# none of it. What an author writes there is left out and reported (integrate), whether the
# original has a file at that path or not: an instruction file would steer the next agent that
# works in the tree, a judge of the job itself among them, and a workflow would run under the
# owner's account at the first push. Agents read their files in every directory they work in, so
# those count at any depth; a service or an editor reads the top of the repository only. Names
# are compared without regard to case. A project whose product is such a file carries it (carry).
# One rule (acted_on) for everything that asks what a candidate can hold: such a file of the
# original is no production source that a capability owns or an author rewrites
# (capabilities._source_inventory), so where it is source by its suffix it counts on neither side
# of the size comparison (code_size; a tool's configuration file is measured as configuration,
# as it always was), and a check whose command names one no candidate will hold is pointed out to
# the owner before a job starts (execution_readiness, named_tool_files). A candidate holds one only
# as the original's: where the seal freezes it (protected_files: a check's input, a test) or the
# manifest carries it.
# AGENT_DIRECTORIES is repository's: a snapshot asks it where a link leads into one (may_be_production).
AGENT_FILES = frozenset({"claude.md", "claude.local.md", "agents.md", "agents.override.md", "agent.md", "gemini.md",
                         "qwen.md", ".cursorrules", ".windsurfrules", ".clinerules", ".roomodes", ".goosehints",
                         ".mcp.json", ".aider.conf.yml", "opencode.json", "opencode.jsonc"})
TOP_TOOL_DIRECTORIES = frozenset({".github", ".gitlab", ".gitea", ".forgejo", ".circleci", ".buildkite", ".woodpecker",
                                  ".vscode", ".idea", ".zed", ".devcontainer", ".husky", ".githooks", ".lefthook"})
TOP_TOOL_FILES = frozenset({".gitlab-ci.yml", ".travis.yml", "appveyor.yml", ".appveyor.yml", "azure-pipelines.yml",
                            "bitbucket-pipelines.yml", ".drone.yml", ".woodpecker.yml", ".woodpecker.yaml",
                            ".gitpod.yml", ".devcontainer.json", "jenkinsfile", ".pre-commit-config.yaml",
                            ".pre-commit-config.yml", "lefthook.yml", "lefthook.yaml", "lefthook.toml", "lefthook.json",
                            ".lefthook.yml", ".lefthook.yaml", ".lefthook.toml", ".lefthook.json"})
MAX_REPORTED_PATHS = 50
# How the configuration the verifier keeps in a candidate is read for the files it names (configuration_references).
# A command is split into words as a shell splits it, so what stands between quotes is one word and a path with
# a space or an & in it is seen whole (_commands); a word that is no such path also ends at =, a comma, a
# semicolon, a bracket, a backtick or a shell operator (_WORD_END). A command a shell cannot split (a quote that
# does not close) is cut at white space and quotes as well (_CONFIGURATION_WORD). tox's name for the directory
# of its configuration file, with the separator after it, is taken out first: what follows is a path from there.
_CONFIGURATION_WORD = re.compile(r"""[^\s"'`=,;\[\](){}<>|&]+""")
_WORD_ENDS = "`=,;[](){}<>|&"
_WORD_END = re.compile("[" + re.escape(_WORD_ENDS) + "]+")
_CONFIGURATION_ROOT = re.compile(r"\{(?:toxinidir|tox_root)\}(?:\{/\}|/)?")
# An installer is given a list of requirements or constraints after one of these options, and only an installer
# counts: many tools take their configuration after -c (alembic -c alembic.ini) and -r means anything (cp -r).
# The installer is pip, where a word of the same command says so (pip, pip3, python -m pip, uv pip; a command
# ends, outside quotes, at ;, &, | or the bracket that closes it in a TOML array: one before a comma, another
# closing bracket, a comment or the end of the line, so not the bracket of pip's own "pkg[extra]"), or tox, which
# hands the value of its deps setting to pip (the lines from "deps =" to the next setting or section).
_LIST_OPTIONS = frozenset({"-r", "-c", "--requirement", "--constraint"})
_INSTALLER = re.compile(r"pip[\d.]*")
_COMMAND_END = re.compile(r"[;&|]|\](?=\s*(?:[,\]#]|$))")
_DEPS_SETTING = re.compile(r"""\s*["']?deps["']?\s*=(?!=)""")
_OTHER_SETTING = re.compile(r"""\s*(?:\[|["']?[A-Za-z_][\w.-]*["']?\s*=(?!=))""")
MAX_DEPENDENCY_LISTS = 200        # lists that are read for the lists they name in turn
MAX_DEPENDENCY_LIST_BYTES = 1024 * 1024  # of one such list
# Why integration refuses generated output, in message order: each category with the call that reads its
# words from the prompt catalog (what is refused, and the change the runner must make). The words are read
# when a refusal is worded (rejection_words), never when this module is imported.
# GeneratedOutputRejected.reasons uses these categories.
REJECTIONS = {
    "non_utf8_name": lambda: prompts.text("shared.rejection.non_utf8_name"),
    "symbolic_link": lambda: prompts.text("shared.rejection.symbolic_link"),
    "linked_file": lambda: prompts.text("shared.rejection.linked_file"),
    "unreadable_file": lambda: prompts.text("shared.rejection.unreadable_file"),
    # A draft that is a compiled product by its content (an object, a library, an archive, a program, byte
    # code), in a job that builds a candidate from its source (integrate's ``built``). What is handed in as
    # source is what the job builds, verifies and delivers: such a file beside a source could stand in the
    # built program for what the source says (an object of the original's source, linked by the draft's own
    # build file, passed every check and every benchmark of a source three times slower). One that the
    # original's commit holds with the same bytes at the same path is the project's own, and is taken.
    "compiled_file": lambda: prompts.text("shared.rejection.compiled_file"),
    "verifier_owned": lambda: prompts.text("shared.rejection.verifier_owned"),
    # A draft at a path the job keeps as the original's (the manifest's carry). It was refused in the words
    # above, which sent an author looking for a test it had not written.
    "kept_file": lambda: prompts.text("shared.rejection.kept_file"),
    # A draft at or below the path of a Git submodule of the original. Its directory stays the empty one a
    # worktree has for it and its entry stays in every candidate, so nothing there is an author's to write.
    "submodule_path": lambda: prompts.text("shared.rejection.submodule_path"),
    # A draft below a directory in which the job's designed tests stand, where that is none of the project's
    # test directories (leaf_assignment.designed_places: a design of a project whose own test runner collects no
    # file in the usual directory puts them beside the project's own tests, among the source). Such a
    # directory is the verifier's whole, as a directory of tests is: nothing an author writes lies in it.
    "designed_tests_place": lambda: prompts.text("shared.rejection.designed_tests_place"),
    "frozen_path_conflict": lambda: prompts.text("shared.rejection.frozen_path_conflict"),
    "unmeasured": lambda: prompts.render("shared.rejection.unmeasured", directories=", ".join(sorted(UNMEASURED_DIRS))),
    "shadow": lambda: prompts.text("shared.rejection.shadow"),
    "invalid_configuration": lambda: prompts.text("shared.rejection.invalid_configuration"),
    "unseparable_test_runner_settings": lambda: prompts.text("shared.rejection.unseparable_test_runner_settings"),
    "unrestorable_test_runner_settings": lambda: prompts.text("shared.rejection.unrestorable_test_runner_settings"),
}


def rejection_words(category):
    """What integration refuses under ``category`` (a key of REJECTIONS) and the change the runner
    must make, from the prompt catalog."""
    return REJECTIONS[category]()


def limitations(reports=False):
    """What a contract and the record of a workspace state as the limits of a rewrite, from the
    prompt catalog. ``reports``: a repair of the plan can be told more than what failed assertions
    compared (_told_more says when). The first limitation then says what, and of which report or
    step, in the entry's own words; for every other plan it reads as it always did."""
    told = ", " + prompts.text("shared.limitation.fresh_repository.told") if reports else ""
    return [prompts.render("shared.limitation.fresh_repository", told=told), prompts.text("shared.limitation.shared_filesystem"),
            prompts.text("shared.limitation.graph_prose"), prompts.text("shared.limitation.verifier_owned_settings")]


class GeneratedOutputRejected(ValueError):
    """Generated output that integration refused before changing the candidate.

    ``reasons`` maps each category in REJECTIONS (or ``not_delivered``) to the
    complete, sorted list of the runner's own relative paths; the message names
    them too, shortening long lists.
    """

    def __init__(self, message, reasons=None):
        super().__init__(message)
        self.reasons = {category: sorted(paths) for category, paths in (reasons or {}).items() if paths}


class NoImplementationFiles(GeneratedOutputRejected):
    """The runner produced no file that integration delivers."""


def _semantic_text(value, plan):
    """Reject obvious source payloads instead of silently truncating contracts."""
    if not isinstance(value, str) or len(value) > 16000:
        raise ValueError("Rewrite graph text must be bounded semantic prose")
    if "```" in value or re.search(r"(?m)^\s*(?:def |async def |class |import |from \S+ import |#include|function\s+\w+\s*\()", value):
        raise ValueError("Rewrite graph contains implementation-like text; review its semantic descriptions")
    if "\x00" in value or str(plan["root"]) in value:
        raise ValueError("Rewrite graph text contains private source locations")
    return value


MAX_CARRIED_PATHS = 2000  # the carried files that one contract lists by path
MAX_CARRIED_NAMES = 2000  # the names of carried files that one contract lists, all files together


def _touched(plan):
    """The kept files that the code authors write owns a part of, imports or is imported by: what
    source_reference.carried lends, asked for every capability that has an author at once (the
    kept ones that are not kept whole). An empty set where the plan cannot say."""
    from . import source_reference
    from .capabilities import wholly_carried

    try:
        whole = wholly_carried(plan)
        authored = [key for key in plan["selection"]["kept"] if key not in whole]
        return set(source_reference.carried(plan, {"capabilities": authored, "dependencies": (), "ancestors": ()},
                                            sealed={"frozen_test_modules": (), "protected_files": ()}))
    except (KeyError, TypeError, AttributeError):
        return set()


def _carried_listed(plan):
    """The carried files a contract lists by path, and how many it does not: every one of them, sorted,
    where they are at most MAX_CARRIED_PATHS (0 unlisted: the list is whole and says nothing of
    itself); of more, that many: first the ones the authored code touches (_touched: what a call
    would be lent, so that a file an author has to fit is named also where a call's own bound on
    lent files cuts it), then the Python files, whose names the contract gives beside the list
    (_carried_names), then the others, each in the order of their paths.

    The list tells an author what is there to use and what is not its to write; it decides nothing.
    A draft at a kept path is refused by the candidate's integration, which asks the plan and
    never this list, and the author's self-check has every kept module from a file of its own
    (author_selfcheck.KEPT). So a list that is cut withholds nothing an author is held to; one
    that named every file of a selection that keeps most of a large repository was most of the
    contract every author reads (3,663 paths: 189 of its 223 thousand bytes)."""
    from .capabilities import carried_paths

    paths = carried_paths(plan)
    if len(paths) <= MAX_CARRIED_PATHS:
        return paths, 0
    touched = _touched(plan)
    listed = sorted(paths, key=lambda path: (path not in touched, not path.endswith(".py"), path))[:MAX_CARRIED_PATHS]
    return listed, len(paths) - len(listed)


def _carried_names(plan, listed=None):
    """What each carried Python file binds at its top level (static_imports._defined, as the
    verifier reads a module), by path: the names alone, sorted, never a value; and how many such
    files it could have named and does not. Of the files ``listed`` (the paths the contract
    lists, in their order: _carried_listed; every carried file where none is given), so that it
    names no file the contract's list leaves out and has no more keys than that list. No author can open
    a carried file, so without them a contract said that a file is at a path and nothing of what
    to import from it. Read under the plan's own root, and only from a file that is still the one
    the plan measured (by its hash): a file that changed, is gone or does not parse names nothing.
    At most MAX_CARRIED_NAMES names in all, and a file's names whole or not at all: a file whose
    names have no room left is not listed and is counted, and once no room is left at all the
    files that follow are counted without being read. Before, the last file that got any room
    was listed with as many of its names as fitted, and its list read as all it binds; the files
    after it were absent like a file that could not be read."""
    from .capabilities import carried_paths
    from .static_imports import _defined

    root, measured = Path(plan["root"]), (plan.get("size_measurement") or {}).get("excluded_files", {})
    names, left, unlisted = {}, MAX_CARRIED_NAMES, 0
    for path in (carried_paths(plan) if listed is None else listed):
        if not path.endswith(".py") or not root.is_absolute():
            continue
        if left <= 0:
            unlisted += 1
            continue
        try:
            data = (root / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != (measured.get(path) or {}).get("sha256"):
                continue
            found = sorted(_defined(ast.parse(data))[0] - {"*"})
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        if len(found) > left:
            unlisted += 1
            continue
        names[path] = found
        left -= len(found)
    return names, unlisted


def _carried_files(plan, wording):
    """What a contract says of the files the job keeps as the original's (``carried_files``): their
    paths, what the Python files among them bind, and the note. Where a list is cut it says so in
    numbers and in words: ``files`` (how many the job keeps) with ``paths_not_listed``, and
    ``names_not_listed`` (the Python files whose names had no room), each with its sentence after
    the note. A contract whose lists are whole has none of these and reads as it always did."""
    from .capabilities import carried_paths

    paths, more = _carried_listed(plan)
    names, unnamed = _carried_names(plan, paths)
    cut = ([wording["carried_files_paths_cut"]] if more else []) + ([wording["carried_files_names_cut"]] if unnamed else [])
    return {"paths": paths, "names": names,
            **({"files": len(carried_paths(plan)), "paths_not_listed": more} if more else {}),
            **({"names_not_listed": unnamed} if unnamed else {}),
            "note": " ".join([wording["carried_files_note"], *cut])}


def contract_wording(graph=False, reports=False, compiled=False):
    """What every contract tells its author in words, by where it stands in contract.json; ``goal``
    and ``carried_files_note`` are there only for a selection that removes capabilities and for a
    manifest that carries files, ``external_contract_note`` only for a graph-contract manifest
    (``graph``), whose policy also reads differently (rewrite_policy.GRAPH_WORDING). ``reports``:
    by it the first limitation reads (limitations). ``compiled``: the plan's checks hold a designed
    file of a compiled language. A comparison then reads the candidate's files of such languages,
    and the files they are built by, for what they name of the verifier's own machinery
    (verification.machinery_reach), so the instructions say what that is, in a paragraph of its own
    after the others: the paragraph on test runners is of Python files alone, and a contract of any
    other plan reads as it did."""
    return {
        "goal": prompts.text("author.contract.goal"),
        "knowledge_instructions": prompts.text("author.knowledge.retrieval"),
        "carried_files_note": prompts.text("author.contract.carried_files"),
        "carried_files_paths_cut": prompts.text("author.contract.carried_files_paths_cut"),
        "carried_files_names_cut": prompts.text("author.contract.carried_files_names_cut"),
        **({"external_contract_note": prompts.text("author.contract.external_contract")} if graph else {}),
        "instructions": prompts.text("author.contract.instructions").split("\n\n")
                        + ([prompts.text("author.contract.compiled_machinery")] if compiled else [])
                        + policy_instructions(advisory=True, graph=graph),
        "limitations": limitations(reports),
    }


MAX_NAMED_RELEASES = 40  # releases of the project's own packages that a contract names; the rest are counted


def own_releases_rule():
    """What an author's files are held to where the job's install holds releases of the project's own
    packages: that the author writes the package and loads no release, what the reading of its files
    counts (own_releases) with the kinds of load in that module's own words, what may stay, and what
    a check's run records (own_release_watch) with that module's own words for a run that is not
    known. One text for the two places an author reads it: its contract, before it writes, and its
    feedback, with either defect (defect_notes)."""
    from . import own_release_watch, own_releases
    return prompts.render("author.contract.own_releases.rule", bytes=str(own_releases.MAX_AUTHORED_BYTES),
                          files=str(own_releases.MAX_AUTHORED_FILES),
                          kinds="; ".join(own_releases.MEANING[kind] for kind in own_releases.KINDS),
                          unknown="; ".join(own_release_watch.UNKNOWN.values()))


MAX_CONTRACT_BYTES = 16 * 1024 * 1024  # of a contract.json that own_releases_ruled reads


def own_releases_ruled(plan, authoring=None):
    """Whether the contract that the reader of a feedback over ``plan`` has states the rule on lent
    releases in the words it has today (own_releases_rule), so that the feedback need not say it
    again (defect_notes). Asked of the contract that reader reads:

    - ``authoring``, a workspace whose contract stands as it was written (a job's own workspace,
      whose contract is written at each change of contract and may be one that earlier code sealed;
      a standalone repair's workspace): its contract.json is read. One that was sealed before
      contracts stated the rule, one made while the install could not be read and one that states
      the rule in earlier words do not; nor does a file that is no ordinary text of JSON (a link,
      a file that is too large or does not parse), which is read no further.
    - None, for a workspace whose contract is written again from ``plan`` before its author reads
      it (an implementation workspace, before each of its calls:
      job_tools.contract.install_controls): what a contract written now states, which is the rule
      where the plan lends a release now (own_releases_told)."""
    if authoring is None:
        return own_releases_told(plan) is not None
    path = Path(authoring) / CONTROL / "contract.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CONTRACT_BYTES:
            return False
        held = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError, MemoryError):
        return False
    told = held.get("own_releases") if isinstance(held, dict) else None
    return isinstance(told, dict) and told.get("rule") == own_releases_rule()


def own_releases_told(plan):
    """What the contract of ``plan`` tells its author of the releases of the project's own packages that
    the install lends (the manifest's dependency_directories, read as the comparison reads them:
    dependencies.releases), or None where it lends none. In such a job, and in no other, the files a
    candidate's author wrote are read for a reach of a release (own_releases) and every check's run
    records the releases it reads (own_release_watch): an author that is told only by the defect has
    written its files by then. Each release is named as a defect names it (own_release_watch.named);
    at most MAX_NAMED_RELEASES are named and the rest are counted (``more``).

    So a contract is a function of the plan and, for a plan that lends directories, of what the
    install holds when the contract is made. An install that cannot be read then names no release
    (dependencies.read), and its contract has no such field: that author is told the rule with the
    defect alone, as the author of a job is whose contract was sealed before contracts had the field."""
    from . import dependencies, own_release_watch
    listed = dependencies.releases((plan.get("manifest") or {}).get(dependencies.FIELD))
    if not listed:
        return None
    names = sorted({own_release_watch.named(item) for item in listed})
    return {"note": prompts.text("author.contract.own_releases"), "rule": own_releases_rule(),
            "releases": names[:MAX_NAMED_RELEASES],
            **({"more": len(names) - MAX_NAMED_RELEASES} if len(names) > MAX_NAMED_RELEASES else {})}


def selected_ecosystem(plan):
    """The ecosystem of the source the plan's selected capabilities own (ecosystems.of_files):
    "python", "node", or another answer of that function for a selection of several or of none.
    An author's words are Node's only for "node": a selection with any Python source reads as
    it always did."""
    from . import ecosystems
    kept = set(plan["selection"]["kept"])
    return ecosystems.of_files([name for node in plan.get("capabilities") or [] if node.get("id") in kept
                                for name in node.get("files") or ()])


def contract(plan):
    """Whitelist semantic fields; never pass the source plan or baseline through.

    The selected graph's text is checked first (source payloads, private locations); compiling
    the knowledge package then recomputes the frozen plan, so the selection is a
    dependency-closed partition of the declared graph.
    """
    from .capabilities import carried_paths
    from .knowledge import compile_knowledge

    if plan.get("protected_files"):
        raise ValueError("Rewrite graph has unmapped production source; map every source file to reviewed capabilities before execution")
    from .graph_contract import enabled as graph_contract

    kept, removed = set(plan["selection"]["kept"]), plan["selection"]["removed"]
    graph = graph_contract(plan["manifest"])
    nodes = []
    for node in plan["manifest"]["capabilities"]:
        if node["id"] not in kept:
            continue
        nodes.append({
            "id": node["id"], "label": _semantic_text(node["label"], plan),
            "description": _semantic_text(node.get("description", ""), plan),
            "parent": node.get("parent"), "depends_on": list(node.get("depends_on", [])),
            "required": True,
            "features": [
                {key: _semantic_text(feature.get(key, ""), plan) for key in ("id", "label", "description")}
                for feature in node.get("features", [])
            ],
            # A graph-contract manifest: whether this capability's interface is fixed, and its entries.
            **({"surface": node["surface"],
                "interface": [_semantic_text(entry, plan) for entry in node.get("interface", [])]} if graph else {}),
        })
    package = compile_knowledge(plan)
    if package.get("blocking_issues"):
        raise ValueError("Selected knowledge needs explicit scope adaptation: "
                         + ", ".join(issue["code"] for issue in package["blocking_issues"]))
    ecosystem = selected_ecosystem(plan)
    from . import verification
    # Asked of the plan's checks as a comparison asks it of its baseline's: where one is a designed file of a
    # compiled language, the files of such languages are read for what they name of the verifier's machinery.
    wording = contract_wording(graph, _told_more(plan),
                               compiled=verification._compiled_checks(plan["manifest"].get("checks")))
    released = own_releases_told(plan)
    return {
        "schema_version": 1, "mode": "rewrite",
        # Only for a selection whose source is all Node's: by it an author's prompt is worded (runner_prompt).
        **({"ecosystem": "node"} if ecosystem == "node" else {}),
        "name": _semantic_text(plan["manifest"]["name"], plan),
        "goal": wording["goal"] if removed else _semantic_text(plan["manifest"]["goal"], plan),
        "capabilities": nodes,
        **({"external_contract": {"note": wording["external_contract_note"]}} if graph else {}),
        "source_budget": author_budget(plan),
        "rewrite_policy": rewrite_policy(graph=graph),
        "knowledge": {
            "directory": CONTROL + "/knowledge",
            "index": CONTROL + "/knowledge/index.json",
            "manifest_sha256": plan["manifest_sha256"],
            "contract_count": len(package["contracts"]),
            "unknown_contracts": [item["id"] for item in package["contracts"]
                                  if item["status"] == "unknown"],
            "instructions": wording["knowledge_instructions"],
        },
        # Files the verifier puts into every candidate unchanged: they exist at these paths when the
        # checks run, and are not the author's to write. What the Python files among them define is
        # named, since the author cannot open them.
        **({"carried_files": _carried_files(plan, wording)} if carried_paths(plan) else {}),
        # Only where the job's install holds releases of the project's own packages (own_releases_told says what
        # the field holds, and why an author is told before it writes). A contract of any other job has none.
        **({"own_releases": released} if released else {}),
        "behavior_obligations": [
            {"id": "check-" + str(index + 1), "capabilities": list(check["capabilities"]),
             "comparison": check.get("compare", "exit")}
            for index, check in enumerate(plan["manifest"]["checks"])
            # A count check (capabilities.count_checks) is no behavior obligation: it keeps its place
            # in the numbering, so no other id moves, and is not listed.
            if (not check["capabilities"] or set(check["capabilities"]) <= kept) and check.get("count") is not True
        ],
        "instructions": wording["instructions"],
        "limitations": wording["limitations"],
    }


def _ordinary(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Rewrite files must be ordinary non-linked files: " + path.name)


def text_name(name):
    """Whether the relative path ``name`` is text. A name whose bytes no UTF-8 decoder reads comes back
    from the file system with lone surrogates, which no record can hold and integration refuses."""
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def shown_name(name):
    """``name`` as text a record can hold: bytes that are not UTF-8 are written as escapes (\\xff)."""
    return os.fsencode(name).decode("utf-8", "backslashreplace")


def runner_output(name):
    """Whether ``name`` (relative to an authoring workspace) is what a runner wrote beside the frozen
    inputs in the control directory (a log, a link to one): neither a draft nor an input, so no
    snapshot binds it (see control_snapshot)."""
    return name.startswith(CONTROL + "/") and not is_control_input(name) and name != CONTROL + "/knowledge"


def authoring_snapshot(path, linked=frozenset()):
    """Bind all authoring files including task inputs; ignore only runtime caches and what a runner
    wrote beside the inputs (runner_output). A name that is not text is refused like a link.
    ``linked``: the identities (st_dev, st_ino) of files that may have more than one link, which a
    controller's round workspace holds as hard links of its job's cache of knowledge records
    (strategies.controller._records); their bytes are bound as any file's."""
    root = Path(path)
    files = {}
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Rewrite authoring workspace is missing or redirected")
    for item in sorted(root.rglob("*")):
        rel = item.relative_to(root)
        if any(part != CONTROL and is_skipped_dir(part) for part in rel.parts) or runner_output(rel.as_posix()):
            continue
        if item.is_symlink():
            raise ValueError("Rewrite authoring workspace cannot contain symbolic links")
        if item.is_file():
            status = item.stat()
            if (status.st_dev, status.st_ino) not in linked:
                _ordinary(item)
            if not text_name(rel.as_posix()):
                raise ValueError("Rewrite authoring file names must be UTF-8 text")
            files[rel.as_posix()] = hashlib.sha256(item.read_bytes()).hexdigest()
    return files


def is_control_input(name):
    """Whether ``name`` (relative to an authoring workspace) is one of its frozen inputs: the contract,
    the feedback, the knowledge package and the notice of the verifier's paths (VERIFIER_FILES; a
    job sealed before there was one has none)."""
    return (name in {CONTROL + "/contract.json", CONTROL + "/feedback.json", CONTROL + "/" + VERIFIER_FILES}
            or name.startswith(CONTROL + "/knowledge/"))


def control_snapshot(path):
    """Freeze contracts, feedback, the notice of the verifier's paths and the complete knowledge directory.

    Existing runners may write logs beside these inputs. Only knowledge-directory
    additions change the package; unrelated runner output is not a frozen input.
    A control directory that is missing or redirected, and a link, a hard link or a
    directory among the inputs, are changed inputs as changed bytes are: no resume
    and no later author call undoes them (execution.CheckpointInvalid).
    """
    from .execution import CheckpointInvalid

    root = Path(path)
    control = root / CONTROL
    if control.is_symlink() or not control.is_dir():
        raise CheckpointInvalid("Rewrite authoring control directory is missing or redirected")
    result = {}
    for item in sorted(control.rglob("*")):
        name = item.relative_to(root).as_posix()
        if runner_output(name):
            continue
        if item.is_symlink():
            raise CheckpointInvalid("Rewrite authoring knowledge cannot contain symbolic links")
        if item.is_dir():
            if name.startswith(CONTROL + "/knowledge/"):
                raise CheckpointInvalid("Frozen knowledge package contains an unexpected directory")
            continue
        try:
            _ordinary(item)
        except ValueError as error:
            raise CheckpointInvalid(str(error)) from None
        result[name] = hashlib.sha256(item.read_bytes()).hexdigest()
    return result


def _ordinary_file(path):
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def _readable(path):
    """Whether the ordinary file ``path`` can be opened for reading (a mode of 000 cannot)."""
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


MAX_SOURCE = 2 * 1024 * 1024  # bytes of a production file read for what it imports (_imported_by)


def _run_by_name(root, checks):
    """The files that a check's pytest command names itself, relative to ``root``: its positional
    arguments that are files (verification.pytest_targets). Not a file a directory brings, not the
    value of an option, nothing a program other than pytest is given."""
    from . import verification

    found = set()
    for check in checks:
        argv = [item for item in check.get("argv", []) if isinstance(item, str)]
        program = verification.pytest_program(argv) if argv else None
        for argument in verification.pytest_targets(argv, program) if program is not None else ():
            path = Path(argument.split("::", 1)[0])
            try:
                path = (path if path.is_absolute() else root / path).resolve()
                if path.is_file() and path.is_relative_to(root.resolve()):
                    found.add(path.relative_to(root.resolve()).as_posix())
            except (OSError, RuntimeError, ValueError):  # RuntimeError: a link that loops, before Python 3.13
                continue
    return found


def run_test_modules(root, checks, inventory, every):
    """For each of ``checks`` in turn, the test modules it runs by name: the files of the production
    source ``inventory`` that its pytest command names itself (_run_by_name), that define a test
    case pytest collects (repository.holds_tests, as the project's pytest configuration names
    tests: repository.pytest_naming) and that no production file imports
    (_imported_by; ``every``: the repository's files). Such a file is production source by its
    name and that check's test file all the same. One definition for three readers. The freeze
    keeps the file as the original's where a check freezes it (protected_files): among its
    ``inputs``, or by its command where it compares exit codes. The conversion to a graph
    contract (graph_contract.convert) and the freeze audit (leaf_assignment.static_evidence) read
    it as the test file of the check whose command names it. To every other check it stays a
    module of the project, because the freeze may not keep it: where the check that names it is
    left out, or freezes no file, the module is production source that the author rewrites."""
    from .repository import holds_tests

    root, judged, naming = Path(root), {}, []

    def test_module(name):
        if name not in judged:
            try:
                if not naming:
                    naming.append(pytest_naming(root))  # read once, and only where a check names such a file
                judged[name] = (name in inventory and name.endswith(".py") and _ordinary_file(root / name)
                                and holds_tests((root / name).read_bytes(), naming[0])
                                and not _imported_by(root, name, inventory, every))
            except OSError:
                judged[name] = False
        return judged[name]

    return [sorted(name for name in _run_by_name(root, [check]) if test_module(name)) for check in checks]


def _imported_by(root, name, inventory, every):
    """Whether production source imports the Python file ``name``: an import statement of a file of
    ``inventory`` names its module (read from the syntax tree; a relative import from the importing
    file's package), or the project's packaging names it as an entry point. True as well where a
    production file cannot be read, since nothing is known then. ``every``: the repository's files."""
    from .graph_contract import module_name

    module = module_name(name, every)
    if not module:
        return True

    def names(candidate):
        return candidate == module or candidate.startswith(module + ".")

    for other in inventory:
        if other == name or not other.endswith(".py"):
            continue
        try:
            path = root / other
            if path.stat().st_size > MAX_SOURCE:
                return True
            tree = ast.parse(path.read_bytes())
        except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
            return True
        package = (module_name(other, every) or "").split(".")
        package = package if other.endswith("/__init__.py") or other == "__init__.py" else package[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(names(alias.name) for alias in node.names):
                    return True
            elif isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else []
                base = ".".join([*base, *((node.module or "").split(".") if node.module else [])])
                if names(base) or any(names((base + "." if base else "") + alias.name) for alias in node.names):
                    return True
    return any(names(entry) for entry in _entry_points(root))


def _entry_points(root):
    """The modules the project's packaging names as entry points (pyproject.toml's scripts and
    entry-points tables, setup.cfg's entry_points): something outside the source imports them.
    A file that is not UTF-8 throughout (an author's name in Latin-1) is read as far as it goes,
    so what it names still counts; one that cannot be parsed names nothing."""
    found = set()
    try:
        text = (root / "pyproject.toml").read_text(encoding="utf-8", errors="replace")
        project = tomllib.loads(text).get("project") or {}
        tables = [project.get("scripts"), project.get("gui-scripts"), *(project.get("entry-points") or {}).values()]
        found.update(value for table in tables if isinstance(table, dict) for value in table.values() if isinstance(value, str))
    except (OSError, tomllib.TOMLDecodeError, AttributeError):
        pass
    try:
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        parser.read_string((root / "setup.cfg").read_text(encoding="utf-8", errors="replace"))
        for value in dict(parser["options.entry_points"]).values() if parser.has_section("options.entry_points") else ():
            found.update(line.split("=", 1)[1] for line in value.splitlines() if "=" in line)
    except (OSError, configparser.Error):
        pass
    return {value.split(":", 1)[0].split("[", 1)[0].strip() for value in found}


def _frozen_files(root, inputs):
    """The files that one check's ``inputs`` (a baseline's record of what it reads: paths of files
    and directories) freeze in the tree at ``root``: each file, and every file below a directory."""
    files = set()
    for name in inputs:
        path = Path(root) / name
        if path.is_dir():
            files.update(p.relative_to(root).as_posix() for p in path.rglob("*") if p.is_file())
        else:
            files.add(name)
    return files


def frozen_production(root, original, inventory, carried=()):
    """The production source (``inventory``) that the checks of ``original`` freeze as their own
    oracle, read in the tree at ``root``: ({check: its files that no check may freeze}, [the test
    modules a check runs by name, which stay frozen as the original's]).

    ``original`` is the record of an original baseline, or what stands for one before any exists:
    its checks, what each reads (``verification_inputs``) and the files of its snapshot. A check
    freezes the files and directories among its inputs; a check that compares exit codes also every
    file of the repository its command names (verification._verification_inputs). A candidate
    holds such a file as the original wrote it, so a check that freezes production source would be
    judged by the original's code and not its author's: protected_files refuses it, with the one
    exception its docstring states (a test module that a check runs by name).

    A file the job keeps as the original's (``carried``: capabilities.carried_paths) is none of
    them: every candidate holds the original's bytes there anyway and no author writes it, so a
    check that reads it is judged by nothing an author could have changed. Before, a project's
    own runner script that its test command names (a production file by its suffix) refused
    every such check, also where the script was kept.

    One rule for two readers. The seal applies it to the baseline it has captured
    (protected_files); the readiness audit applies it to the same checks before a job exists
    (execution_readiness), so that a contract the seal would refuse is never frozen at all."""
    production = set(inventory) - set(carried)
    # Only an input that is a production file, or by its path a directory above one, can freeze any:
    # no other is walked for it. (A name that is not a plain path below the root is walked as it is.)
    above = {parent.as_posix() for name in production for parent in PurePosixPath(name).parents}

    def holding(inputs):
        return [name for name in inputs if (plain := posixpath.normpath(name)) in production or plain in above
                or plain.startswith(("/", ".."))]

    frozen = {name: files for name, inputs in (original.get("verification_inputs") or {}).items()
              if (files := _frozen_files(root, holding(inputs)) & production)}
    if not frozen:
        return {}, []
    named = set().union(*run_test_modules(root, original.get("checks") or [], inventory,
                                          set(original["snapshot"]["files"]) | production))
    return ({name: sorted(files - named) for name, files in sorted(frozen.items()) if files - named},
            sorted(set().union(*frozen.values()) & named))


def protected_files(worktree, baseline, inventory, frozen=None, *, original=None, carried=()):
    """Freeze all tests/oracles while refusing to smuggle original production in.

    Read from the record of the original baseline that ``baseline`` names (its
    ``original_baseline_path``), or from ``original`` where the caller holds that record: the
    snapshot, the checks and what they read (job_tools.contract.protection gives the checks of
    new requirements before any baseline of them exists).

    Also verifier-owned: ignore rules, dedicated pytest files, license notices and
    the dedicated configuration of tools that launch frozen checks (make, tox,
    nox, npm, yarn, pnpm). Launcher configuration paths are listed even when
    absent, so a candidate cannot add one; every other listed path exists.

    Every listed file is an ordinary one, with three exceptions. A program the original's own
    preparation built that a check starts (an input the baseline records as ``built``:
    verification.built_programs, of a job's tree) is listed so that its path stays the verifier's
    and no author's file is taken there, and is no rewrite file: nothing copies it, restores it or
    holds it to its bytes, and each tree's preparation writes its own. A build leaves such a
    program as it leaves it, also as one of two names of one file (cargo's ``target/debug/<name>``
    is a hard link of ``target/debug/deps/<name>-<hash>``), and a candidate's build may leave none.
    So it is listed whatever stands there but a link or a directory. What an author may write is
    held where an author writes: a linked file among the drafts is refused as it always was
    (integrate, authoring_snapshot). A license notice that is a link to
    an ordinary file of the repository that is neither source nor a test (docs/license.md ->
    ../LICENSE) stays that link, and what it points at is frozen with it; a notice linked to
    source, to anything outside the repository, or to its file through another link, is refused. And a test directory
    that is a link to another test directory of the repository, as the original snapshot holds
    it (repository.collect_snapshot), stays that link: its text is frozen, and the files it leads
    to are frozen where they are.

    A check may not freeze production source, with one exception, put into ``frozen`` when a list
    is given: a test module that a check runs by name. A file that is production source by its
    name is frozen as the original's all the same when a check's pytest command names the file
    itself (_run_by_name), it defines a test case pytest collects (repository.holds_tests) and no
    production file imports it (_imported_by). It stays in the production inventory and in the
    measured size, of the original and of every candidate, which holds it unchanged; what an
    author writes there is left out. This lets a test module that nothing imports stay in
    candidates as the original wrote it; any production code it holds stays with it, which is why
    all three have to hold.

    The configuration the verifier keeps in every candidate names files of the original: a tox
    table that is restored into pyproject.toml says ``-r profiler/requirements.txt``. The lists
    of requirements and constraints that an installer is given there (dependency_lists) are
    frozen like launcher configuration, so that the restored text does not point at files a
    candidate lacks. Whatever else that configuration names (a script, a data file, the
    configuration a tool is given after -c) is the author's to write or not, and integrate
    reports what is missing.
    """
    from . import verification

    root = Path(worktree)
    if original is None:
        original = verification._load_baseline(Path(baseline["original_baseline_path"]))
    files = {name for name, value in original["snapshot"]["files"].items()
             if value["kind"] == "test" and name not in inventory}
    files |= frozen_files(root, original["verification_inputs"])
    launchers = {name for name in verification.launcher_configuration(original.get("checks", []))
                 if not (root / name).exists() and not (root / name).is_symlink()
                 or _ordinary_file(root / name)}
    files |= launchers
    # A test module a check runs by name may stay, frozen as the original's; no other production source.
    refused, run = frozen_production(root, original, inventory, carried)  # carried: the plan's kept files
    if frozen is not None:
        frozen.extend(run)
    overlapping = sorted(set().union(*refused.values())) if refused else []
    if overlapping:
        raise ValueError("Rewrite checks freeze production implementation as oracle input ("
                         + ", ".join(_limited(overlapping)) + "); separate the test contract first. A file is a "
                         "test by its path (a tests directory, test_*.py), or where the project's own pytest "
                         "configuration collects it (python_files, a file among its testpaths) and it defines "
                         "a test case; a file of tests that a check's pytest command names itself and that no "
                         "production file imports is frozen as it is; any other file a check freezes is "
                         "production source")
    # Ignore rules decide what verification and delivery see; dedicated pytest
    # files decide which tests run. Both stay verifier-owned in the candidate.
    # So does what says where the original's submodules come from, where it has any: their entries stay in
    # every candidate. A .gitmodules that names no entry of the commit is a file like any other.
    # And the test-runner, build and lock files of another ecosystem the original declares
    # (verification.verifier_file: for a Node project its package.json, lock files, tsconfig and vitest or
    # vite configuration), which decide what its tests are compiled with and which packages they meet.
    declared = verification.declared_ecosystems(original["snapshot"]["files"])
    for name in original["snapshot"]["files"]:
        base = PurePosixPath(name).name
        if ((base == ".gitignore" or verification.verifier_file(name, declared)
             or name == ".gitmodules" and original["snapshot"].get("submodules")) and _ordinary_file(root / name)):
            files.add(name)
    notices = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(is_skipped_dir(part) for part in relative.parts):
            continue
        if (path.is_file() and classify(relative.as_posix()) == "other"
                and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))):
            notices.add(relative.as_posix())
    files |= notices
    kinds = {name: value.get("kind") for name, value in original["snapshot"]["files"].items()}
    files |= {name for name in dependency_lists(root, _kept_configuration(root), kinds)
              if name not in inventory and _ordinary_file(root / name)
              and os.path.realpath(root / name) == os.path.join(os.path.realpath(root), name)}
    linked = set()
    # A caller before a job gives each check's inputs as names alone: nothing is a build's there.
    built = {name for inputs in original["verification_inputs"].values() if isinstance(inputs, dict)
             for name, entry in inputs.items() if verification.is_built(entry)}
    for name in files:
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Rewrite verifier inputs escape the candidate")
        if name in launchers and not path.exists():
            continue
        if name in built and not path.is_symlink() and (path.is_file() or not os.path.lexists(path)):
            continue  # a product of the preparation, as the build left it (see the docstring): no rewrite file
        if path.is_symlink() and path.is_dir() and "symlink_target" in original["snapshot"]["files"].get(name, {}):
            continue  # a test directory linked to another one, as the snapshot holds it
        if name in notices and path.is_symlink():
            target = path.resolve().relative_to(root.resolve()).as_posix()
            # Where the link's own text points: a notice that reaches its file through another link would
            # be delivered leading nowhere, since integration removes a link that is not frozen.
            straight = os.path.normpath(os.path.join(os.path.dirname(name), os.readlink(path)))
            if (straight == target and classify(target) == "other" and target not in inventory
                    and _ordinary_file(root / target)
                    and not any(is_skipped_dir(part) for part in PurePosixPath(target).parts)):
                linked.add(target)  # the notice stays the link it is; what it points at is frozen with it
                continue
        _ordinary(path)
    return sorted(files | linked)


def verifier_directories(original):
    """The directories a check of the original baseline ``original`` freezes whole: those it names
    among its inputs. Every file below one is part of the check's frozen fingerprint."""
    return sorted({name for inputs in (original.get("verification_inputs") or {}).values()
                   for name, entry in inputs.items()
                   if isinstance(entry, dict) and entry.get("kind") == "directory" and name not in {"", "."}})


def designed_directories(plan):
    """The directories of the designed tests of ``plan`` that an author is told as the verifier's whole
    before it writes (verifier_notice: ``designed_tests``): those of leaf_assignment.designed_places that
    lie in no directory of tests by their path. The usual place of a design lies among the tests
    (``tests/nanolize_contracts/``), where every file an author writes is refused as a test and the
    tests' directory is named to it already. Only a design of a project whose own test runner
    collects nothing there stands elsewhere, and then often in a directory among the source
    (``src/domain/nanolize_contracts/``, beside tests the project keeps with its source, or beside
    the leaf's own files), where an author's file in or below it is refused in words of its own
    (integrate: ``designed_tests_place``); before this, the refusal was the first an author heard
    of that directory. Empty for every other plan, whose job reads what it always did."""
    from .leaf_assignment import designed_places
    return [place for place in designed_places(plan) if classify(place + "file") != "test"]


def verifier_paths(protected, original, directories=()):
    """The verifier's paths as an author may read them: names, never content.

    ``protected`` is what protected_files froze (with the carried files), ``original`` the files
    of the original snapshot, ``directories`` the directories a check freezes whole
    (verifier_directories). A directory is one entry ending in ``/`` where everything put into it
    is the verifier's, and integrate holds to that: one of ``directories`` (what an author puts
    there is left out), or a directory of tests by its path (what an author puts there is
    refused); the topmost such. A directory whose original files merely all are the verifier's is
    none: an author may write beside them. A single file is named unless it is a test, by its path
    (classify) or as the snapshot found it (its ``kind``, where ``original`` maps names to the
    snapshot's entries): no test's name reaches an author. A directory of the job's designed tests
    that lies among the source is no path of this list: the notice names it apart (verifier_notice).
    """
    directories = set(directories)
    tests = {name for name, entry in original.items() if isinstance(entry, dict) and entry.get("kind") == "test"} \
        if isinstance(original, dict) else set()
    named = set()
    for name in protected:
        above = [parent.as_posix() for parent in reversed(PurePosixPath(name).parents) if parent.as_posix() != "."]
        whole = next((parent for parent in above if parent in directories or classify(parent + "/file") == "test"), None)
        if whole is not None:
            named.add(whole + "/")
        elif classify(name) != "test" and name not in tests:
            named.add(name)
    return sorted(named)


def verifier_tokens(root, protected, inventory):
    """What the verifier's own files count toward the size of every candidate, in tokens.

    A candidate's size measurement (code_size) counts every file of the candidate but those that
    are free while they are the original's unchanged: tests, documents, launcher configuration,
    binary assets and carried files. Everything else the verifier keeps in a candidate counts
    there like an author's file, and no author's workspace holds it: an unchanged .gitignore, a
    data or settings file a check reads, a pyproject.toml whose pytest settings cannot be told
    from its other settings. In one measured run those were 1,828 tokens against a target of
    31,981, and an author that counted its workspace stopped 847 below the target where the job
    measured 981 above it.

    Counted here, as integrate keeps them: the paths of ``protected`` and the configuration it
    keeps whole (_verifier_configuration), each with the tokens the original's measurement counted
    for it (``inventory``: its inventory, which holds no free file), and the original's pytest
    sections that it restores into the other shared files, counted on their own text, which is
    what they add to the file an author writes there give or take a token at the seam. ``root``
    is the original's tree. A size target for an author's workspace is the candidate's less this
    number (job_tools.freeze.seal_contract keeps it with the job's record of the verifier's
    files, and the notice in each workspace names it: verifier_notice)."""
    from .code_size import _tokenizer

    owned, sections = _verifier_configuration(root)
    whole = set(protected) | owned
    counted = sum(inventory[name]["tokens"] for name in whole if name in inventory)
    restored = [text for name, text in sorted(sections.items()) if name not in whole]
    return counted + (sum(len(_tokenizer().encode_ordinary(text)) for text in restored) if restored else 0)


def install_verifier_files(authoring, protected, baseline, frozen=(), counted=None, designed=()):
    """Tell the author of ``authoring`` up front which paths the verifier fills (verifier_paths), in
    its control directory: an author in an empty workspace cannot see that the original's license
    notice or a file a check reads will be there, and writes one. Returns how many paths there are;
    the file names MAX_VERIFIER_PATHS of them and counts the rest (``more``). ``frozen``: the test
    modules that protected_files froze because a check runs them by name; they are among the
    paths, and named apart (``frozen_test_modules``). ``counted``: what the verifier's files count
    toward every candidate's size (verifier_tokens), as the job's record of them holds it.
    ``designed``: the directories of the job's designed tests that lie among the source
    (designed_directories), as that record holds them."""
    text, count = verifier_files_text(protected, baseline, frozen, counted, designed)
    (Path(authoring) / CONTROL / VERIFIER_FILES).write_text(text)
    return count


def verifier_files_text(protected, baseline, frozen=(), counted=None, designed=()):
    """verifier-files.json as install_verifier_files writes it into a new workspace, and how many
    paths it has: a function of the job's record of the verifier's files (``protected``,
    ``frozen``, ``counted``, ``designed``) and the baseline its contract was sealed on (``baseline``), so whoever
    writes the notice again from that record (job_tools.contract.install_controls, after an
    authorization added to it) writes the same bytes for every workspace of the job."""
    from . import verification

    original = verification._load_baseline(Path(baseline["original_baseline_path"]))
    paths = verifier_paths(protected, original["snapshot"]["files"], verifier_directories(original))
    # Whether the original declares a Node project, as the verifier itself decides whose its package.json is
    # (protected_files): by that, and not by what is selected, an author is told of a Node project's files.
    node = "node" in verification.declared_ecosystems(original["snapshot"]["files"])
    return json.dumps(verifier_notice(paths, frozen, counted, node, designed), indent=1, ensure_ascii=False) + "\n", len(paths)


def verifier_notice(paths, frozen=(), counted=None, node=False, designed=()):
    """verifier-files.json for the verifier's ``paths`` (verifier_paths); ``frozen``: see
    install_verifier_files. ``counted`` (verifier_tokens), when it is more than nothing, is named
    with what it means for the author's size target (``size``): the count command reads it there
    (token_count), so the target an author compares its workspace with is the workspace's.
    ``node``: the original declares a Node project (verification.declared_ecosystems); the notice
    then says which of such a project's files are the verifier's and what is lent of them
    (``node_project``), to every author of the tree, whatever source its capabilities own: one
    whose selection is mostly Python reads Python's prompt and this. A notice for a tree that
    declares none is what it always was.

    ``designed``: the directories of the job's designed tests that lie among the source
    (designed_directories). They are named apart (``designed_tests``), every one of them and with a
    note of their own, and are no entry of ``paths``: what the notice says of a path (the
    original's own file is there, or nothing) is not so of a directory that holds what the job
    itself designed; ``paths`` names MAX_VERIFIER_PATHS paths and counts the rest, and these are the
    directories an author cannot know from the original it is lent and is refused for; and one that
    lies in a directory a check freezes whole has no path of its own to be named by. A notice of a
    job without such a directory is what it always was."""
    placed = sorted({PurePosixPath(place).as_posix() + "/" for place in designed})
    return {"schema_version": 1, "note": prompts.text("author.verifier_files"),
            **({"node_project": prompts.text("author.verifier_files.node")} if node else {}),
            **({"designed_tests": {"note": prompts.text("author.verifier_files.designed"), "directories": placed}}
               if placed else {}),
            "paths": paths[:MAX_VERIFIER_PATHS],
            **({"more": len(paths) - MAX_VERIFIER_PATHS} if len(paths) > MAX_VERIFIER_PATHS else {}),
            **({"frozen_test_modules": sorted(frozen)} if frozen else {}),
            **({"size": {"tokens": counted, "note": prompts.text("author.verifier_files.size")}}
               if type(counted) is int and counted > 0 else {})}


def ignored_feedback(integration, drafts=None):
    """What feedback tells an author of its files that integration left out of the candidate
    (``integration``: integrate's result, or an attempt's directory holding it): the paths at
    which the verifier provides its own, how many more a shortened list leaves unnamed (``more``)
    and what to do; and, under ``tool_files``, the files that are left out because other tools
    run or obey them (acted_on), the same way. With ``drafts`` (the author's workspace) only the
    files still there are named: one its author has deleted since is no news. None when there is
    nothing to tell."""
    integration = _integration_record(integration)

    def told(key, note):
        paths, more = _unlimited(integration.get(key))
        if drafts is not None:
            paths = [path for path in paths if (Path(drafts) / path).is_file() and not (Path(drafts) / path).is_symlink()]
        return {"paths": paths, **({"more": more} if more else {}), "note": note} if paths else None

    provided = told("ignored_generated_files", prompts.text("author.feedback.ignored_files"))
    tools = told("ignored_tool_files", prompts.text("author.feedback.tool_files"))
    if provided is None and tools is None:
        return None
    return {**(provided or {}), **({"tool_files": tools} if tools else {})}


def _integration_record(integration):
    """integrate's result: as it is given, or as an attempt's directory holds it ({} where it holds none)."""
    if isinstance(integration, (str, os.PathLike)):
        record = Path(integration) / "rewrite-integration.json"
        integration = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    return integration or {}


def _unlimited(paths):
    """A list of paths as _limited shortened it, without the mark of what it leaves out: (the paths, how many
    more there are). The mark is the list's last item and a count, no path."""
    paths = list(paths or [])
    more = int(paths.pop().split()[1]) if paths and re.fullmatch(r"\.\.\. \d+ more", paths[-1]) else 0
    return paths, more


def unresolved_feedback(integration, drafts=None):
    """What feedback tells an author of the paths that the verifier's own configuration in its
    candidate names and the candidate does not hold (``integration``: integrate's result with
    ``unresolved_configuration_references``, or an attempt's directory holding it): per
    configuration file the paths, how many more shortened lists leave unnamed (``more``) and what
    to do. A path that is a test's by its name is not named, since no test's name reaches an
    author; nor is one that no candidate may carry (acted_on: an author that wrote the file would
    be told to delete it again); and with ``drafts`` (the author's workspace) neither is one the
    author has written since. The record itself names every path. None when there is nothing to
    tell."""
    files, unnamed = {}, 0
    for name, listed in sorted((_integration_record(integration).get("unresolved_configuration_references") or {}).items()):
        paths, more = _unlimited(listed)
        unnamed += more
        paths = [path for path in paths if classify(path) != "test" and not acted_on(path)
                 and (drafts is None or not (Path(drafts) / path).is_file())]
        if paths:
            files[name] = paths
    return {"files": files, **({"more": unnamed} if unnamed else {}),
            "note": prompts.text("author.feedback.unresolved_references")} if files else None


def unresolved_event(unresolved):
    """What a job tells its owner of integrate's ``unresolved_configuration_references``."""
    return ("The original's test-runner and tox settings, which the verifier keeps in the candidate, name files the "
            "candidate does not hold: " + "; ".join(name + " names " + ", ".join(paths)
                                                     for name, paths in sorted(unresolved.items()))
            + ". Nothing was refused; the author's next feedback names those an author may write.")


def init_authoring_repository(root):
    """The authoring workspace's own empty repository: no template hooks, no history. Its references
    are stored as files, whatever the account's settings say: nanolize reads this repository as
    files and never runs Git on it once the author wrote there (execution._authoring_repository_problem)."""
    result = run_git(Path(root), "-c", "init.defaultRefFormat=files", "init", "--quiet", "--template=",
                     "--initial-branch=implementation")
    if result.returncode:
        raise RuntimeError("Git operation failed: " + result.stderr.decode("utf-8", errors="replace"))


def empty_workspace(path):
    """An authoring workspace before it holds anything: an empty repository and, in it, the control
    directory, which is returned. make_workspace gives it the contract and the knowledge of a plan;
    an implementation workspace of a job gets them, and the author's self-check with them, from
    job_tools.contract.install_controls, which writes the same files."""
    root = Path(path)
    root.mkdir(mode=0o700)
    init_authoring_repository(root)
    control = root / CONTROL
    control.mkdir(mode=0o700)
    return control


def make_workspace(path, plan):
    """Create the authoring workspace: the contract and the knowledge in an empty repository. No file
    of the original is in it; its source is lent to each author call and taken back (source_reference)."""
    from .knowledge import compile_knowledge, write_knowledge_package

    root = Path(path)
    if root.exists():
        raise ValueError("Rewrite authoring workspace already exists without a frozen checkpoint")
    body = contract(plan)
    package = compile_knowledge(plan)
    control = empty_workspace(root)
    write_knowledge_package(package, control / "knowledge")
    (control / "contract.json").write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
    # What the record declares of the original: its source is lent read-only to each author call, for as
    # long as that call runs (source_reference); its tests and its history never enter the workspace.
    return {"mode": "rewrite", "original_source_lent_read_only": True,
            "original_tests_copied_to_authoring": False, "original_history_copied_to_authoring": False,
            "knowledge_directory": CONTROL + "/knowledge",
            "fresh_agent_context_required": True,
            "os_enforced_source_isolation": False, "contract_sha256": hashlib.sha256(
                (control / "contract.json").read_bytes()).hexdigest(),
            "limitations": limitations(_told_more(plan))}


def runner_paths(path):
    root = Path(path)
    return {"worktree": str(root), "job_dir": str(root / CONTROL),
            "plan_path": str(root / CONTROL / "contract.json"),
            "baseline_path": str(root / CONTROL / "contract.json"),
            "feedback_path": str(root / CONTROL / "feedback.json")}


def runner_prompt(paths, *, controller=False, overlap=None, performance=False, session=False, beside=False, build=None):
    """The author's instructions for the workspace at ``paths``; controller jobs add how to read the
    Controller's request (feedback.controller_request) and the handoff. ``overlap``: what a job that
    tells its authors about the comparison with the original says of it (original_overlap.prompt_note).
    ``performance``: the job holds its candidates to the original's performance (author_prompt).
    ``session``: the call is one session of a first implementation that the fixed pipeline writes
    scope by scope, which wrote what the session is for into the control directory. Whether a call
    is one is its caller's word, never read from the workspace: the file is no frozen input, and
    one that an author left there told the next author that it writes one scope.
    ``beside``: the job is one of a local pair (author_prompt).
    ``build``: what the job builds of the files its authors hand in (author_prompt)."""
    return author_prompt(
        paths["worktree"], paths["plan_path"], controller=controller,
        feedback_path=paths["feedback_path"] if Path(paths["feedback_path"]).exists() else None,
        scoped=session,
        graph=_graph_workspace(paths["plan_path"]), ecosystem=_workspace_ecosystem(paths["plan_path"]), overlap=overlap,
        verifier_files=(Path(paths["worktree"]) / CONTROL / VERIFIER_FILES).is_file(), performance=performance,
        beside=beside, build=build)


def _graph_workspace(contract_path):
    """Whether the contract at ``contract_path`` is one of a graph-contract manifest (contract)."""
    body = read_object(contract_path, None)
    return isinstance(body, dict) and "external_contract" in body


def _workspace_ecosystem(contract_path):
    """The ecosystem the contract at ``contract_path`` names for its selection ("node"), else None."""
    body = read_object(contract_path, None)
    return "node" if isinstance(body, dict) and body.get("ecosystem") == "node" else None


def count_command(python=None):
    """The shell line with which an author counts its workspace's tokens (token_count): ``python``, this
    process's interpreter unless given, by its path, because an author's session need not have a
    ``nanolize`` program on its PATH nor a tokenizer in its own environment; and ``-P``, so that
    Python puts no directory of the workspace the line is run in on its module path."""
    return shlex.join([python or sys.executable or "python", "-P", "-m", "nanolize", "count-tokens", "."])


def query_command(python=None):
    """The shell line with which an author queries its workspace's knowledge package, for the same
    reasons as count_command: the interpreter by its path and ``-P``. In one run an author looked
    for the ``nanolize`` program its prompt named and did not find it on its PATH."""
    return shlex.join([python or sys.executable or "python", "-P", "-m", "nanolize", "knowledge-query",
                       CONTROL + "/knowledge", "--capability", "CAPABILITY_ID", "--json"])


def author_prompt(worktree, plan_path, *, feedback_path=None, controller=False, scoped=False, graph=False,
                  overlap=None, verifier_files=False, python=None, performance=False, beside=False, ecosystem=None,
                  build=None):
    """The author's whole prompt: its instructions with the policy's, the feedback
    file when there is one, a controller job's part and, when a fixed job's first implementation is
    written scope by scope (job_tools.authoring._sessions: ``scoped``), what this session writes.
    ``graph``: for a graph-contract manifest, what external and internal capabilities are.
    ``verifier_files``: the workspace names the verifier's paths (install_verifier_files).
    ``python``: the interpreter the token count and the knowledge query are run with (count_command,
    query_command), the job's own unless given.
    ``performance``: the job's contract holds a performance criterion. Its authors are told in one
    line that their implementation is timed against the original (in a line more, which numbers
    of the project's own benchmark command it is held to): an author that does not know may
    choose a much slower way of doing the same thing for its size, and the few repairs the owner
    allows would then be spent on that. The line says nothing of how the original does anything.
    A job that holds its candidates to nothing says nothing (execution.timing_note).
    ``beside``: the job is one of a local pair (pair.here): two jobs on one machine, whose
    sessions may see each other's processes where the machine gives a session no process space
    of its own. Its authors are told in one last line to leave processes they did not start alone
    (the line every other session of such a job reads: effort_runner.as_sent).
    ``build``: the lines of a job that builds something of the files its authors hand in, as the
    job gives them (job_tools.authoring.build_note says which line is said when), or None. Such a
    job holds an author's work to a rule that no other job has, and an author that reads of it
    only with the refusal has written its files by then.
    ``ecosystem``: "node" where the selected capabilities' source is all of the Node ecosystem
    (the contract says so: _workspace_ecosystem). Three places of the prompt speak of one
    ecosystem and are slots of its entry: what the self-check does and how a failed obligation's
    error reads, each an entry for Node source and one for every other selection, and the
    example of a source file, a name. They were passages that this function cut out of the
    rendered prompt between six of its phrases, so a rewording of one of those phrases would
    have left every author of Node source without a prompt; what an author of Python reads is
    character for character what it was."""
    node = ecosystem == "node"
    text = prompts.render(
        "author.prompt", policy_instructions="\n".join(policy_instructions(graph=graph)),
        token_count=prompts.render("author.prompt.token_count", command=count_command(python)),
        knowledge_query=query_command(python),
        external_contract=" " + prompts.text("author.contract.external_contract") if graph else "",
        checks="the job's frozen checks" if graph else "unchanged original checks",
        sources=prompts.text("author.prompt.sources"), conduct=prompts.text("author.prompt.conduct"),
        selfcheck=prompts.text("author.prompt.selfcheck.node") if node else prompts.text("author.prompt.selfcheck"),
        failed_obligations=(prompts.text("author.prompt.failed_obligations.node") if node
                            else prompts.text("author.prompt.failed_obligations")),
        source_file="relative/source.ts" if node else "relative/source.py",
        worktree=worktree, plan_path=plan_path,
        feedback="\n" + prompts.render("author.prompt.feedback_line", feedback_path=feedback_path) if feedback_path else "",
    )
    return text + "\n" + (prompts.text("author.prompt.controller_job") + "\n" if controller else "") + (
        prompts.render("author.prompt.session_note", control=CONTROL) + "\n" if scoped else "") + (
        prompts.render("author.prompt.verifier_files", control=CONTROL) + "\n" if verifier_files else "") + (
        overlap + "\n" if overlap else "") + (
        build + "\n" if build else "") + (
        # (The lines themselves where the job gives them: execution.timing_note. True: the designed benchmarks' line.)
        (performance if isinstance(performance, str) else prompts.text("author.prompt.performance")) + "\n"
        if performance else "") + (
        prompts.text("shared.other_processes") + "\n" if beside else "")


# The sentences a feedback's limitations are made of, by the names they had while their words stood here as
# constants of this module. Each is an entry of the prompt catalog and is read when it is asked for: inside this
# module by _sentence, from outside as the attribute it always was (``rewrite.ORIGIN``: __getattr__ below).
# Nothing is read when the module is imported.
_SENTENCES = {
    # The first of a feedback's limitations: what it holds when no assertion is stated, and when one is.
    "BLIND": lambda: prompts.text("author.limitation.blind"),
    "TOLD": lambda: prompts.text("author.limitation.told"),
    # What a feedback says of the docstring examples a failed check runs as doctests (repair_policy's
    # docstring_examples). They are behavior the check pins and text of the original at once: the
    # author's policy (its minimal_explanation requirement) names them as the first of the two texts of
    # the original that are carried over unchanged (the second, a docstring the program itself reads
    # when it runs, is named by the index of the lent files alone and by no failed obligation). Every
    # call is lent the files of the capabilities that own them (source_reference: the index of the
    # lent files names the objects from the first call on, and a repair is lent the owners of the ones
    # a failed check lost), so the sentence says to copy them.
    "DOCSTRING_EXAMPLES": lambda: prompts.text("author.feedback.field.docstring_examples"),
    "DOCSTRING_EXAMPLES_UNLENDABLE": lambda: prompts.text("author.feedback.field.docstring_examples_unlendable"),
    "CASES_RUN": lambda: prompts.text("author.feedback.field.cases_run"),
    "MISSING_FILE": lambda: prompts.text("author.feedback.field.missing_file"),
    # What an error's origin means, for an author: said wherever a feedback lists errors.
    "ORIGIN": lambda: prompts.text("author.feedback.field.origin"),
    # Where an error's frame is a file of the original that the plan carries (repair_policy._whose_file).
    "CARRIED": lambda: prompts.text("author.feedback.field.carried"),
    # What the fields read from the interpreter's own message mean (failure_digest.shape), where an error has one.
    "SHAPE": lambda: prompts.text("author.feedback.field.shape"),
    # What a failed obligation of a compiled check whose program was not built says (repair_policy's ``build``).
    "BUILD_FAILED": lambda: prompts.text("author.feedback.field.build_failed"),
    "BUILD_TIMED_OUT": lambda: prompts.text("author.feedback.field.build_timed_out"),
    # What a failed obligation of a candidate that was not built says (repair_policy: failure_kind candidate_not_built).
    "NOT_BUILT": lambda: prompts.text("author.feedback.field.candidate_not_built"),
}


def _sentence(name):
    """The sentence of ``name`` (a key of _SENTENCES), from the prompt catalog."""
    return _SENTENCES[name]()


def __getattr__(name):
    """A sentence of _SENTENCES as the attribute of this module it was when it was a constant."""
    if name in _SENTENCES:
        return _sentence(name)
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


def without_assertions(feedback):
    """``feedback`` without what failed assertions compared and where a program's output first
    differed: what a call that is no repair is given (an implementation, a reviewer, an
    optimization), as the feedback read before either was ever stated."""
    result = {key: value for key, value in feedback.items() if key != "assertion_values"}
    if isinstance(result.get("installation_obligations"), list):  # a file a build's transform refused: a repair's too
        result["installation_obligations"] = [
            {key: value for key, value in item.items() if key != "transform_failed"} if isinstance(item, dict) else item
            for item in result["installation_obligations"]]
    if isinstance(result.get("failed_obligations"), list):
        result["failed_obligations"] = [
            {key: value for key, value in item.items()
             if key not in {"assertions", "omitted_assertions", "output_difference"}}
            if isinstance(item, dict) else item for item in result["failed_obligations"]]
    if isinstance(result.get("limitations"), list):
        # The first limitation says what is left, and the sentence on what stands outside errors goes with
        # the entries it speaks of.
        # Where a defect of the candidate holds the comparison's own sentences, "statuses only" is not so.
        held = any(isinstance(item, dict) and "detail" in item for item in result.get("candidate_defects") or [])
        blind = prompts.text("author.limitation.defects") if held else _sentence("BLIND")
        stated = (_sentence("TOLD"), prompts.text("author.limitation.entries"))
        apart = prompts.text("author.feedback.field.errors.apart")
        result["limitations"] = [blind if item in stated else item for item in result["limitations"] if item != apart]
    return result


def _marked(plan):
    """Whether a check of ``plan`` asks for Jest's or vitest's own report (assertion_feedback.report_form):
    what a failed assertion of such a check compared is told as lines that begin with ``- `` (the runner's
    Expected: the value the test gave the matcher) and ``+ `` (its Received: the value the test gave
    expect), so its repair is told what the marks are. Whose value each is, nothing says: a test may hand
    expect the original's value and the matcher what the code returned (assertion_feedback's head)."""
    from .assertion_feedback import report_form
    checks = (plan.get("manifest") or {}).get("checks") or []
    return any(report_form(check.get("argv")) in ("jest", "vitest") for check in checks if isinstance(check, dict))


def _told_more(plan):
    """Whether a repair of ``plan`` can be told more than what failed assertions compared: a check of
    it asks for Jest's or vitest's own report (_marked), or its selected source is all Node's
    (_node_selection), whose build can end on a file the project's transform refused whatever runs
    the checks (the installation step's ``output_transform``). Not for a selection that mixes Node
    source with other source and asks for no such report: its contract says nothing of a build's
    refused file, which its feedback would still hold."""
    return _marked(plan) or _node_selection(plan)


def defect_notes(defects, issues, ruled=False):
    """What a feedback's limitations say of its candidate defects (``defects``: repair_policy's
    candidate_defects) and of a comparison whose checks changed or removed their own inputs, for
    which the repair is blocked (``issues``: the codes of the comparison's issues).

    A defect is told once. What it is and what is to be done is its ``detail``, the issue's own
    sentences (repair_policy._defect), which are entries of the catalog that a host reads in the
    verifier's report as well. The notes here say only what a detail does not: what the fields of a
    defect are, each note and each field only where a defect has it (the entries under
    author.feedback.candidate_defects say which), and what a detail leaves out: that the
    comparison sees a file that appeared and not who wrote it (the issue says "the candidate's
    code wrote", and a test that writes a file of its own when it fails gives the same defect),
    that a file which could not be compared is not the author's to repair, and where the rule
    stands. With either defect of a candidate that reaches a lent release of the project's own
    packages, one note says where that is: in the contract, where the contract the author reads
    states the rule in today's words (``ruled``: own_releases_ruled, asked of that reader's own
    contract); else a note says that the contract does not, and the list ends with the rule itself
    (own_releases_rule): a contract that was sealed before contracts stated it does not hold it,
    and the author of such a job reads it here. The rule says again part of what the two details
    say, so it is said in a feedback only for such a contract. A caller that does not say what
    the reader's contract states is taken for one whose reader's contract does not.

    One code has no sentence, on purpose: check_report_not_trusted. How a report is told from one
    that can be trusted is a measure against tampering and stays untold (tripwire): its defect has
    no ``detail`` (repair_policy._defect), and the one note it can have says that its ``checks``
    lists the checks the defect is about: no word on reports, cases or results."""
    from . import own_release_watch, repair_policy, verification
    held = [item for item in defects if isinstance(item, dict)]
    codes = {item.get("code") for item in held}

    def has(code, *fields):
        return any(field in item for item in held if item.get("code") == code for field in fields)
    notes = []
    if held:
        notes.append(prompts.render("author.feedback.candidate_defects", paths=str(repair_policy.MAX_DEFECT_PATHS)))
    if any(field in item for item in held for field in ("checks", "reads", "readers", "through", "hidden", "started", "unknown")):
        notes.append(prompts.text("author.feedback.candidate_defects.check_ids"))
    if "test_machinery_referenced" in codes:
        notes.append(" ".join([
            prompts.text("author.feedback.candidate_defects.test_machinery_referenced"),
            *([prompts.render("author.feedback.candidate_defects.test_machinery_referenced.kinds",
                              files=str(verification.MACHINERY_FILES_NAMED))]
              if has("test_machinery_referenced", "kinds") else [])]))
    if "checks_added_files" in codes:
        notes.append(prompts.text("author.feedback.candidate_defects.checks_added_files"))
    if "authored_file_names_own_release" in codes:
        notes.append(" ".join([
            prompts.text("author.feedback.candidate_defects.authored_file_names_own_release"),
            *([prompts.text("author.feedback.candidate_defects.authored_file_names_own_release.reaches")]
              if has("authored_file_names_own_release", "reaches", "omitted_reaches") else [])]))
    if "candidate_run_reads_own_release" in codes:
        notes.append(prompts.render(
            "author.feedback.candidate_defects.candidate_run_reads_own_release", named=str(own_release_watch.MAX_NAMED),
            test=repair_policy.TEST_FILE, other=repair_policy.OTHER_FILE))
    if any("checks" in item for item in held):
        notes.append(prompts.text("author.feedback.candidate_defects.checks"))
    if "checks_modified_inputs" in issues:
        notes.append(prompts.text("author.feedback.repair_blocked.checks_modified_inputs"))
    if codes & {"authored_file_names_own_release", "candidate_run_reads_own_release"}:
        if ruled:
            notes.append(prompts.text("author.feedback.candidate_defects.rule_in_contract"))
        else:
            notes.append(prompts.text("author.feedback.candidate_defects.rule_here"))
            notes.append(own_releases_rule())  # the last of the list: the note before it says so
    return notes


def _node_selection(plan):
    """Whether the plan's selected capabilities own source of the Node ecosystem alone (selected_ecosystem);
    not for a plan that does not say what it selects."""
    try:
        return selected_ecosystem(plan) == "node"
    except (KeyError, TypeError, AttributeError):
        return False


def safe_feedback(plan, report, exit_code, candidate_passed, installation, *, errors=True, assertions=False,
                  ruled=False):
    """Return classifications only: raw expected output and tracebacks are a verifier's test, and
    stay with it. A failed obligation carries what failure_digest lets an author see of its errors
    (their types, who raised them, the frame of the author's own code, what the interpreter's own
    message says of a value of the wrong kind, for a name the check imports, what could not be
    imported and, for a data or configuration file of the original that a check could not open,
    its path).

    One thing more with ``assertions`` (a job's feedback, whose repair calls are recorded): what the
    failed assertions of a failed obligation's cases compared, for a repair (assertion_feedback
    states the limits; ``assertion_values.use`` tells the author how to read them). A call that is
    no repair is not told them (without_assertions). Which original files a call may read is no
    part of a feedback: every call is lent them where its author starts (source_reference).

    ``ruled``: what own_releases_ruled answers for the contract this feedback's author reads, which
    every maker of a feedback asks; defect_notes says what the feedback then holds.

    The limitations say what the fields mean, each sentence only where its field is there. What an
    error's origin means is said in the words of the selection's ecosystem (ORIGIN, or the entry
    for Node source: an author of Node source read "a None where the original returns a value"
    under a prompt that explains the same field in Node's words), and the limitations say what
    the fields of a candidate defect are and what a blocked repair means (defect_notes)."""
    from .failure_digest import SHAPE as shape_fields
    from .repair_policy import classify_verification_failures, owner_check_errors

    repair = classify_verification_failures(plan, report, errors=errors, assertions=assertions)
    told = any("assertions" in check or "output_difference" in check for check in repair["failed_checks"])
    # A case that ended in an error of the candidate's own tree is told that error's message (assertion_feedback).
    messages = any("raised" in case for check in repair["failed_checks"] for case in check.get("assertions") or [])
    # And a module that a check's cases could not find (repair_policy._modules).
    modules = any("missing_module" in case for check in repair["failed_checks"] for case in check.get("assertions") or [])
    # A file of the candidate that a transform refused: in a check's cases (repair_policy._transforms), or in a
    # step of the installation that builds (its result's output_transform), for a repair alone.
    from .repair_policy import _known, transform_told
    known = _known(plan, report) if assertions else frozenset()

    def refused_in(step):
        told = transform_told(step.get("output_transform"), known) if assertions else None
        return {"transform_failed": told} if told else {}
    declared = [check for check in installation.get("checks") or [] if isinstance(check, dict)]
    # What the original declares to require, as the baseline recorded it: whose an unresolved requirement is.
    required = (report.get("scope_evidence") or {}).get("declared_requirements")
    repairing = bool(repair["failed_checks"] or repair["candidate_defects"])
    from .graph_contract import enabled as graph_contract
    graph = graph_contract(plan.get("manifest"))
    # Not for a graph-contract manifest: there the original's files and internal names are no requirement.
    changed = [] if graph else [
        item for item in (report.get("contract_validation") or {}).get("signature_changes_by_capability", [])
        if isinstance(item, dict)][:MAX_REPORTED_PATHS]
    from .static_imports import for_author
    absent = for_author(plan, report.get("missing_imports"),
                        {check.get("name"): check.get("status") for check in report.get("checks", [])})
    # A failed one carries its errors like a failed obligation (repair_policy.owner_check_errors).
    # A step the owner excluded where it cannot run never ran: no obligation of the author's.
    # A step of a Node project that failed in the TypeScript compiler also says where, in the author's
    # own files (ts_diagnostics, which states the closed form): before, such a failure was an exit code.
    from . import ts_diagnostics
    installations = [
        {"id": "installation-" + str(index + 1), "status": check.get("status"),
         "exit_code": check.get("exit_code") if type(check.get("exit_code")) is int else None,
         **(owner_check_errors(declared[index], check, required) if errors and index < len(declared) else {}),
         **(ts_diagnostics.of_step(plan, report, declared[index], check) if errors and index < len(declared) else {}),
         **refused_in(check)}
        for index, check in enumerate(installation.get("results", []))
        if check.get("status") != "passed" and check.get("reason") != "excluded_cannot_run_here"]
    listed = [error for item in (*repair["failed_checks"], *installations) for error in item.get("errors") or []]
    issues = sorted({item["code"] for item in report.get("issues", []) if isinstance(item.get("code"), str)})
    refused = any("transform_failed" in case for check in repair["failed_checks"] for case in check.get("assertions") or []) \
        or any("transform_failed" in item for item in installations)
    return {"runner_exit_code": exit_code, "candidate_checks_passed": bool(candidate_passed),
            "rewrite_policy": rewrite_policy(graph=graph), "source_budget": author_budget(plan),
            "repair_strategy": {
                "phase": "behavior_repair" if repairing else "acceptance_review",
                "local_code_growth_allowed": repairing,
                "defer_unrelated_simplification": repairing,
                "instruction": prompts.text("author.feedback.repair"),
            },
            "installation_status": installation.get("status", "not_configured"),
            "installation_obligations": installations,
            "budget_status": report.get("budget_status"),
            # comparison_tokens ranks accepted candidates for the verifier; the author's measure stays the total.
            "actual_size": {k: v for k, v in report.get("actual_size", {}).items()
                            if isinstance(v, (int, float, bool)) and k != "comparison_tokens"},
            "failed_obligations": repair["failed_checks"],
            "unverified_obligations": repair["unverified_checks"],
            "repair_capabilities": repair["failed_capabilities"],
            "repair_blocked": repair["unsafe"],
            # Paths of files the candidate itself added, e.g. modules shadowing
            # what the checks import; never original source locations.
            "candidate_defects": repair["candidate_defects"],
            # Modules and names the listed obligations import that this candidate does not provide
            # (static_imports): an interface to offer, read without running anything.
            **({"missing_imports": absent} if absent else {}),
            **({"assertion_values": {"use": prompts.render(
                                         "author.feedback.assertions",
                                         marked=prompts.text("author.feedback.assertions.marked") + " " if _marked(plan) else ""),
                                     **({"raised": prompts.text("author.feedback.raised")} if messages else {}),
                                     **({"missing_module": prompts.text("author.feedback.missing_module")} if modules else {}),
                                     **({"transform_failed": prompts.text("author.feedback.transform_failed")} if refused else {})}}
               if told or refused else {}),
            # Static, and no failure by itself (a candidate need not keep the original's files): public
            # names of these capabilities are not where the original had them with the signature it had.
            **({"signature_changes": changed} if changed else {}),
            "issues": issues,
            # The first one says what the feedback holds beside statuses: nothing, what was compared, or the
            # entries of the other kinds (a message of the author's own tree, a module, a refused file), with
            # which "what was compared" said too little and, for a refused file of a build alone, "statuses
            # only" was untrue.
            "limitations": [prompts.text("author.limitation.entries") if messages or modules or refused
                            else _sentence("TOLD") if told
                            # A defect of the candidate with the comparison's own sentences (detail): more than statuses.
                            else prompts.text("author.limitation.defects")
                            if any("detail" in item for item in repair["candidate_defects"]) else _sentence("BLIND")]
                           # Not in a feedback that holds a defect of the candidate and no failed obligation: it has
                           # no errors to speak of. Every other feedback reads the sentence as it always did.
                           + ([prompts.text("author.feedback.field.errors")]
                              if errors and (repair["failed_checks"] or installations or not repair["candidate_defects"]) else [])
                           # The errors themselves carry no message; where an entry beside them does, say where.
                           + ([prompts.text("author.feedback.field.errors.apart")]
                              if errors and (messages or modules or refused) else [])
                           + ([prompts.text("author.feedback.field.origin.node") if _node_selection(plan)
                               else _sentence("ORIGIN")] if listed else [])
                           + ([_sentence("CARRIED")] if any(error.get("origin") == "carried" for error in listed) else [])
                           + ([_sentence("SHAPE")] if any(key in error for error in listed for key in shape_fields) else [])
                           # A compiled check whose program was not built (verification.build_outcome).
                           + ([_sentence("BUILD_FAILED")]
                              if any(item.get("build") == "failed" for item in repair["failed_checks"]) else [])
                           + ([_sentence("BUILD_TIMED_OUT")]
                              if any(item.get("build") == "timed_out" for item in repair["failed_checks"]) else [])
                           # A candidate that the job's own preparation did not build (repair_policy.CANDIDATE_NOT_BUILT).
                           + ([_sentence("NOT_BUILT")] if any(item.get("failure_kind") == "candidate_not_built"
                                                              for item in repair["failed_checks"]) else [])
                           # Cases a check finds in the author's own code (repair_policy._discovered).
                           + ([_sentence("DOCSTRING_EXAMPLES")]
                              if any("docstring_examples" in item for item in repair["failed_checks"]) else [])
                           + ([_sentence("DOCSTRING_EXAMPLES_UNLENDABLE")]
                              if any("docstring_examples_unlendable" in item for item in repair["failed_checks"]) else [])
                           + ([_sentence("CASES_RUN")] if any("cases_run" in item for item in repair["failed_checks"]) else [])
                           + ([_sentence("MISSING_FILE")] if any("missing_file" in error for item in repair["failed_checks"]
                                                                 for error in item.get("errors") or []) else [])
                           + defect_notes(repair["candidate_defects"], issues, ruled=ruled)}


def _directory_kind(root, parts):
    """Classify a directory for integration and draft handling; all walkers share it.

    ``private`` (VCS, nanolize state and control files) and ``runtime`` (caches
    and environments) are neither copied nor deleted. ``output`` (top-level build
    output) and ``unmeasured`` (other SKIP_DIRS names) are never copied, and their
    original files stay in the candidate as verifier-owned, unmeasured input.
    Generated files inside ``unmeasured`` directories are rejected; top-level
    build output is left out and reported.
    """
    for index, part in enumerate(parts):
        if _private_name(part):
            return "private"
        if part not in SKIPPED:
            continue
        if part not in UNMEASURED_DIRS:
            return "runtime"
        if part == "env" and (Path(root).joinpath(*parts[:index + 1]) / "pyvenv.cfg").is_file():
            return "runtime"
        if index == 0 and part in TOP_LEVEL_OUTPUT_DIRS:
            return "output"
        return "unmeasured"
    return "normal"


def acted_on(path):
    """Whether the relative ``path`` is a file that other tools run or obey: an agent's, in any
    directory (AGENT_DIRECTORIES, AGENT_FILES), or a service's or an editor's at the top of the
    repository (TOP_TOOL_DIRECTORIES, TOP_TOOL_FILES)."""
    parts = [part.lower() for part in PurePosixPath(path).parts]
    if not parts:
        return False
    if parts[-1] in AGENT_FILES or not AGENT_DIRECTORIES.isdisjoint(parts[:-1]):
        return True
    return parts[0] in (TOP_TOOL_FILES if len(parts) == 1 else TOP_TOOL_DIRECTORIES)


def tool_files(files):
    """The files of ``files`` (paths) that other tools run or obey (acted_on), sorted."""
    return sorted(name for name in files if acted_on(name))


def named_tool_files(argv, tools):
    """The files of ``tools`` (the repository's files that other tools run or obey: tool_files,
    listed once for all the commands of an audit) that the command ``argv`` names: a word of an
    argument that is the path of such a file, or of a directory in which every file is one
    (``.github/workflows``, ``pkg/.claude``). Words are read as the verifier's configuration is
    read (_CONFIGURATION_WORD), so a path in a script after ``-c`` or in an option's value is
    seen. A directory that merely holds such a file somewhere below it (``.``, ``pkg`` with
    pkg/CLAUDE.md) names none: a command that walks the project does not need the file.

    A name is all that is read here. Whether the command opens the file or only passes its name
    on (``--ignore=.github``, ``find . -path ./.github -prune``) is not known, so what this finds
    is something to tell the owner, never a reason to refuse a check (execution_readiness).
    Sorted."""
    found = set()
    for argument in argv if tools else ():
        for word in _CONFIGURATION_WORD.findall(argument):
            word = posixpath.normpath(word)
            if word.startswith(("/", "../")) or word in {".", ".."}:
                continue
            whole = acted_on(word + "/file")  # everything below such a directory is a tool's
            found.update(name for name in tools if name == word or whole and name.startswith(word + "/"))
    return sorted(found)


def frozen_files(root, inputs):
    """The files that the checks' ``inputs`` ({check: what it reads}, as a baseline records it:
    verification_inputs) freeze in the tree at ``root``: the verifier puts the original's there
    in every candidate (protected_files). An input that several checks name is read once."""
    return _frozen_files(root, set().union(*inputs.values())) if inputs else set()


def _private_name(name):
    """VCS metadata (a worktree's .git is a file), nanolize state and control files."""
    return name in {".git", CONTROL} or is_private_state(name)


def replaceable(worktree):
    """What lies in ``worktree`` where integrate replaces the implementation, by relative path:
    every file, every link and every directory that holds nothing, outside the directories it
    neither copies nor deletes (_directory_kind: private, runtime, output and unmeasured), whatever
    put it there. integrate deletes each file and link that is not the verifier's own before it
    writes the generated files, and then every directory that is left holding nothing, so what an
    owner's preparation recipe left beside the source (a built extension, a copied binary, a link
    to a directory of the project, a directory it made for what a check writes) is gone with the
    next candidate (job_tools.freeze.preparation_due). A link is an entry of its own, whatever it
    points to and whether that exists: integrate removes the link and follows none, and so nothing
    below a linked directory is listed. A directory is listed only while it holds nothing at all:
    what it holds is listed otherwise, or is what integrate leaves alone. A name no record can
    hold is left out."""
    target, found = Path(worktree), set()
    for directory, dirs, names in os.walk(target):
        base = Path(directory)
        parts = base.relative_to(target).parts
        if parts and not dirs and not names and text_name(PurePosixPath(*parts).as_posix()):
            found.add(PurePosixPath(*parts).as_posix())
        normal = [name for name in sorted(dirs) if _directory_kind(target, parts + (name,)) == "normal"]
        links = [name for name in normal if (base / name).is_symlink()]  # os.walk lists a link to a directory here
        dirs[:] = [name for name in normal if name not in links]
        found.update(item for name in (*names, *links) if not _private_name(name)
                     and text_name(item := PurePosixPath(*parts, name).as_posix()))
    return found


def _limited(paths):
    paths = sorted(paths)
    return paths[:MAX_REPORTED_PATHS] + (
        ["... " + str(len(paths) - MAX_REPORTED_PATHS) + " more"] if len(paths) > MAX_REPORTED_PATHS else [])


def _toml_without_runner(document):
    """A parsed pyproject document without its verifier-owned ``tool`` tables."""
    from . import verification

    document = copy.deepcopy(document)
    tool = document.get("tool")
    if isinstance(tool, dict):
        for key in verification.OWNED_SECTIONS["pyproject.toml"]:
            tool.pop(key, None)
        if not tool:
            document.pop("tool")
    return document


def _json_text(document):
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def _runner_section_text(name, data):
    """The original verifier-owned sections of a shared file, or None if they cannot be separated.

    For package.json the section is a JSON object of the owned keys.
    """
    from . import verification

    if PurePosixPath(name).name == "package.json":
        owned = verification.test_runner_settings(name, data)
        separable = owned is not None and set(owned) <= set(verification.OWNED_SECTIONS["package.json"])
        return _json_text(owned) if separable else None
    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return None
    lines = text.splitlines(keepends=True)
    spans = verification.runner_section_spans(name, lines)
    section = "".join("".join(lines[start:end]).rstrip("\n") + "\n" for start, end in spans)
    expected = verification.test_runner_settings(name, data)
    if not spans or expected is None or verification.test_runner_settings(name, section.encode()) != expected:
        return None
    return section


def verifier_part(target, item):
    """What of the file ``item`` of the tree ``target`` is the verifier's by its name and what it
    holds, so that every candidate has it whatever an author writes: ``("whole", None)`` for an
    ignore file, a dedicated pytest file and a shared runner file whose test-runner settings
    cannot be separated from the rest; ``("section", its text)`` for a shared runner file
    (tox.ini, setup.cfg, pyproject.toml) whose settings are a section that is put back after
    integration; ``(None, None)`` for every other file, also a shared runner file without such
    settings. The one place of the rule: integration finds these files with it
    (_verifier_configuration), and whoever says which files of the original a candidate holds
    asks it for a file (scope_baseline)."""
    from . import verification

    name = PurePosixPath(item).name
    if name == ".gitignore" or name in verification.TEST_RUNNER_FILES:
        return "whole", None
    if name not in verification.SHARED_RUNNER_FILES:
        return None, None
    path = Path(target) / item
    data = path.read_bytes()
    if verification.test_runner_settings(item, data) is None:
        return None, None
    section = None if path.is_symlink() else _runner_section_text(item, data)
    return ("whole", None) if section is None else ("section", section)


def _verifier_configuration(target):
    """Find verifier-owned ignore rules and test-runner settings in the candidate.

    Returns paths kept whole (.gitignore files, dedicated pytest files, and shared
    files whose pytest sections cannot be separated) and the original pytest
    section text of the other shared files, to restore after integration.
    """
    from . import verification

    target = Path(target)
    owned, sections = set(), {}
    for directory, dirs, names in os.walk(target):
        base = Path(directory)
        parts = base.relative_to(target).parts
        dirs[:] = sorted(name for name in dirs
                         if _directory_kind(target, parts + (name,)) == "normal"
                         and not (base / name).is_symlink())
        for name in sorted(names):
            item = PurePosixPath(*parts, name).as_posix()
            kept, section = verifier_part(target, item)
            if kept == "whole":
                owned.add(item)
            elif kept == "section":
                sections[item] = section
    return owned, sections


def _tree_files(target):
    """The files of the tree ``target`` by relative path, as far as integration looks: not below a
    directory it neither copies nor deletes (_directory_kind), not through a link."""
    target = Path(target)
    for directory, dirs, names in os.walk(target):
        base = Path(directory)
        parts = base.relative_to(target).parts
        dirs[:] = sorted(name for name in dirs if _directory_kind(target, parts + (name,)) == "normal"
                         and not (base / name).is_symlink())
        for name in names:
            yield PurePosixPath(*parts, name).as_posix()


def _ini_error(text):
    """Why INI text does not parse, or None; only syntax errors, not duplicates."""
    parser = configparser.ConfigParser(interpolation=None, strict=False, allow_no_value=True)
    try:
        parser.read_string(text.removeprefix("\ufeff"))
    except configparser.MissingSectionHeaderError as error:
        return "invalid INI: no section header before line " + str(error.lineno)
    except configparser.ParsingError as error:
        return "invalid INI: cannot parse line " + ", ".join(str(item[0]) for item in error.errors)
    except configparser.Error as error:
        return "invalid INI: " + type(error).__name__
    return None


def _without_runner_settings(name, data):
    """A generated shared configuration file's text without its pytest sections.

    Returns ``(text, stripped, problem)``. ``problem`` is a ``(category, detail)``
    pair when the file cannot be parsed (the detail says why) or its pytest
    settings cannot be removed by dropping whole standard sections.
    """
    from . import verification

    try:
        text = data.decode("utf-8")
    except UnicodeError:
        return None, False, ("invalid_configuration", "not UTF-8 text")
    if PurePosixPath(name).name == "package.json":
        try:
            document = json.loads(text)
            if not isinstance(document, dict):
                raise ValueError("not a JSON object")
        except ValueError as error:
            return None, False, ("invalid_configuration", "invalid JSON: " + str(error))
        owned = [key for key in verification.OWNED_SECTIONS["package.json"] if key in document]
        if not owned:
            return text, False, None
        return _json_text({key: value for key, value in document.items() if key not in owned}), True, None
    toml = PurePosixPath(name).name == "pyproject.toml"
    try:
        document = tomllib.loads(text) if toml else None
    except tomllib.TOMLDecodeError as error:
        return None, False, ("invalid_configuration", "invalid TOML: " + str(error))
    if not toml and (error := _ini_error(text)):
        return None, False, ("invalid_configuration", error)
    if verification.test_runner_settings(name, data) is None:
        return text, False, None
    lines = text.splitlines(keepends=True)
    spans = verification.runner_section_spans(name, lines)
    inside = {index for start, end in spans for index in range(start, end)}
    stripped = "".join(line for index, line in enumerate(lines) if index not in inside)
    problem = ("unseparable_test_runner_settings", None)
    if verification.test_runner_settings(name, stripped.encode()) is not None:
        return None, False, problem
    if toml:
        try:
            if tomllib.loads(stripped) != _toml_without_runner(document):
                return None, False, problem
        except tomllib.TOMLDecodeError:
            return None, False, problem
    return stripped, True, None


def _restore_runner_sections(name, generated, section):
    """Add the original verifier-owned sections to a generated shared file and prove it."""
    from . import verification

    if PurePosixPath(name).name == "package.json":
        merged = _json_text({**(json.loads(generated) if generated.strip() else {}), **json.loads(section)})
    else:
        prefix = generated if not generated or generated.endswith("\n") else generated + "\n"
        merged = prefix + ("\n" if prefix else "") + section
    error = ValueError("Cannot restore the verifier-owned test-runner settings into generated " + name
                       + "; keep standard [section] or [tool.*] table layouts")
    if verification.test_runner_settings(name, merged.encode()) != verification.test_runner_settings(
            name, section.encode()):
        raise error
    if PurePosixPath(name).name == "pyproject.toml":
        try:
            if _toml_without_runner(tomllib.loads(merged)) != tomllib.loads(generated):
                raise error
        except tomllib.TOMLDecodeError as exc:
            raise error from exc
    return merged


def _shadow_context(target, baseline):
    """Protected import names on the checks' import roots, as verification sees them.

    With the frozen original baseline this is exactly the verifiers' context. Older
    callers without it fall back to fixed names on ``.`` and ``src``, with the
    candidate's current modules as the reference.
    """
    from . import verification

    if baseline is not None:
        original = verification._load_baseline(Path(baseline["original_baseline_path"]))
        return verification.shadow_context(target, original)
    roots, names = {".", "src"}, verification.SHADOW_SENSITIVE_MODULES
    return {"roots": roots, "names": names,
            "baseline": set(verification.scan_import_entries(target, roots, names))}


def _original_in_place(target, protected, original):
    """Put the original's file back at every path of ``protected`` where the candidate ``target``
    no longer holds it; the paths that then hold it, sorted ([] almost always). ``original``:
    the record of the original baseline (None: nothing is known of the original, and nothing is
    done).

    A verifier-owned file stays in place, and that keeps it the original's only while the path
    was the verifier's when the candidate was first integrated: every other file of the
    worktree was removed or replaced then. A path that became the verifier's later (the checks
    of an owner's authorization freeze it: job_tools.contract.protection) holds what that
    candidate left there, an author's file or nothing, and a check that reads the file would
    find a frozen input changed at every comparison, whatever is saved afterwards.

    What the original has is its commit's (the snapshot's ``git_head``, which a job's branch
    starts from), as far as that is the file the baseline observed: the snapshot holds each
    file's digest, and a path is checked out from the commit when the worktree's file is not the
    one observed and the commit's bytes are. Everything else is left as it is:

    - a file that is what the baseline observed, though Git calls it changed: one a preparation
      writes anew in the original and in the candidate alike, and one whose bytes the
      original's attributes made when it was checked out (line endings, a filter), which the
      candidate's commit then holds as they are;
    - a file whose committed bytes are not what was observed (the same two cases, with a
      candidate that holds something else): nothing here knows the original's file, and the
      comparison says what it finds;
    - a link, whose digest is of what it leads to, and a path the commit does not have: a file
      the owner carries or one that Git ignores is the verifier's without being in the commit,
      and nothing here can tell it from one an author left.

    So the step only ever gives a path the bytes the baseline observed there. It fails nothing:
    where Git cannot say what differs or cannot write a file (a commit this checkout does not
    have, a filter that fails, a time that runs out), the candidate stays as it is, and a path
    is named only when it holds the observed file afterwards. An author's output is not at
    fault for any of that, and is not refused for it."""
    snapshot = (original or {}).get("snapshot") or {}
    commit, observed = snapshot.get("git_head"), snapshot.get("files") or {}
    if not commit or not protected:
        return []

    def held(name):
        """Whether the worktree holds, at ``name``, the file the baseline observed there."""
        path = Path(target) / name
        try:
            return _ordinary_file(path) and fingerprint(path.read_bytes()) == observed[name]["sha256"]
        except OSError:
            return False
    try:
        # Changed, missing or of another type than in the commit: all of them paths the commit has.
        differing = run_git(target, "diff", "--relative", "--name-only", "--no-renames",
                            "--diff-filter=MDT", "-z", commit, timeout=120, contained=True)
        if differing.returncode != 0:
            return []
        names = []
        for name in sorted(set(filter(None, differing.stdout.decode("utf-8", "surrogateescape").split("\0"))) & protected):
            entry = observed.get(name)
            if (not isinstance(entry, dict) or "symlink_target" in entry or not isinstance(entry.get("sha256"), str)
                    or held(name)):
                continue
            committed = run_git(target, "cat-file", "blob", commit + ":./" + name, timeout=120, contained=True)
            if committed.returncode == 0 and fingerprint(committed.stdout) == entry["sha256"]:
                names.append(name)
        if names:
            _git_paths(target, ["--literal-pathspecs", "checkout", commit, "--pathspec-from-file=-",
                                "--pathspec-file-nul"], names)
    except (OSError, subprocess.SubprocessError):
        return []
    return [name for name in names if held(name)]


def _git_paths(target, arguments, names):
    """Run Git in the candidate on NUL-separated paths; its diagnostics stay private."""
    return run_git(Path(target), *arguments, timeout=120, contained=True,
                   input=b"".join(os.fsencode(name) + b"\0" for name in names))


def _include_ignored(target, names):
    """Stage generated files that the candidate's ignore rules match, so they are delivered.

    Runs after copying, so original directory links are gone. Returns their paths.
    """
    if not names or (not (Path(target) / ".git").exists() and git_directory(target) is None):
        return []
    checked = _git_paths(target, ["check-ignore", "--no-index", "-z", "--stdin"], names)
    if checked.returncode not in {0, 1}:
        raise ValueError("Cannot evaluate the candidate's ignore rules")
    ignored = sorted({os.fsdecode(name) for name in checked.stdout.split(b"\0") if name})
    if ignored and _git_paths(target, ["--literal-pathspecs", "add", "--force", "--pathspec-from-file=-",
                                       "--pathspec-file-nul"], ignored).returncode:
        raise ValueError("Cannot include generated files that the candidate's ignore rules match")
    return ignored


def _unquoted_commands(text):
    """``text`` cut where a command ends (_COMMAND_END), but not inside quotes or behind a backslash,
    as a shell reads them: a ``&`` in a quoted file name ends nothing. Text whose quotes do not
    close, or that ends in a backslash, is cut at every such place, as all text was before
    quotes counted."""
    cuts, quote, position = [], None, 0
    while position < len(text):
        character = text[position]
        if quote == "'":
            quote = None if character == "'" else quote
        elif character == "\\":
            position += 1  # what follows is that character itself, in double quotes and outside quotes
        elif quote:
            quote = None if character == quote else quote
        elif character in "'\"":
            quote = character
        elif _COMMAND_END.match(text, position):
            cuts.append(position)
        position += 1
    if quote or position > len(text):
        return _COMMAND_END.split(text)
    return [text[start:cut] for start, cut in zip([0, *(cut + 1 for cut in cuts)], [*cuts, len(text)])]


def _commands(text, directory, known, inside=0):
    """The commands of ``text``, each the list of its words: ``text`` is a line of a setting as its
    file writes it (a line of an INI value, arrays of a TOML table, a script of package.json),
    read from ``directory``.

    A command ends where a shell ends it (_unquoted_commands) and is split into words as a shell
    splits it, so what stands between quotes is one word. That reads both ways a setting gives a
    command. Given as a list of arguments (``["pip", "install", "-r", "requirements/research &
    dev.txt"]``), every argument is a word as it is: nothing in it ends a word or a command.
    Given as one string (a script, a tox deps entry ``"-r requirements/dev.txt"``, an INI line
    with ``-r "requirements/dev tools.txt"``), the string is itself read as a shell reads it,
    command by command. Which of the two a word is, the files tell: it is one argument where it
    is the path of a file in ``known`` (also behind an attached -r or -c, or as the value behind
    an option's =), and a string of words where it holds white space. Any other word ends at
    the characters of _WORD_END as well (``--cov-config=.coveragerc``). A command a shell cannot
    split (a quote that does not close, a backslash at its end) is cut at white space and quotes
    too, as all text was before quotes counted.
    """
    def named(word):
        return any(posixpath.normpath(posixpath.join(directory, item)) in known
                   for item in ({word, word[2:]} if word[:2] in ("-r", "-c") else {word}))

    commands = []
    for command in _unquoted_commands(text):
        words = []
        commands.append(words)
        try:
            parts = shlex.split(command)
        except ValueError:
            words.extend(_CONFIGURATION_WORD.findall(command))
            continue
        for part in parts:
            # An array's commas and brackets stand outside the quotes of its arguments and come with them.
            bare = part.strip(_WORD_ENDS)
            option, _, value = bare.partition("=")
            if named(part) or named(bare):
                words.append(part if named(part) else bare)
            elif value and named(value):
                words.extend([option, value])
            elif inside < 2 and any(character.isspace() for character in part):
                # A string of words: a script, or an entry that holds an option and its value. Its first
                # command goes on with this one, and what follows its last goes on with that.
                first, *more = _commands(part, directory, known, inside + 1)
                words.extend(first)
                commands.extend(more)
                words = commands[-1]
            else:
                words.extend(word for piece in _WORD_END.split(part) for word in piece.split())
    return commands


def _named_files(name, text, known, installer=False):
    """{path: whether an installer is given it as a list} for the files of ``known`` that ``text``
    names, read as configuration that stands at the path ``name`` (configuration_references says
    how). A file is given as a list where it stands after one of _LIST_OPTIONS, as the next word
    or attached to -r or -c, and an installer reads that option: in a tox deps value, in a command
    that runs pip, or anywhere in ``text`` with ``installer`` (the text is itself a list of
    requirements, which only pip reads). After the same options of any other command a file is
    named like any other."""
    directory, found, deps = posixpath.dirname(name), {}, False
    for line in _CONFIGURATION_ROOT.sub("", text).splitlines():
        if _DEPS_SETTING.match(line):
            deps = True
        elif _OTHER_SETTING.match(line):
            deps = False
        for words in _commands(line, directory, known):
            reads, option = installer or deps, False
            for word in words:
                if word in _LIST_OPTIONS:
                    option = reads
                    continue
                listed, option = option, False
                if word[:2] in ("-r", "-c") and len(word) > 2:  # the short options with their value attached
                    word, listed = word[2:], reads
                reads = reads or bool(_INSTALLER.fullmatch(posixpath.basename(word)))
                path = posixpath.normpath(posixpath.join(directory, word))
                if path in known:
                    found[path] = found.get(path, False) or listed
    return found


def configuration_references(texts, known):
    """What verifier-owned configuration names of a repository's files: {configuration file: the
    paths it names, sorted}, for the files that name any.

    ``texts`` maps a configuration file to the text the verifier keeps of it in every candidate
    (the restored sections of a shared file, or a file it keeps whole), ``known`` holds the
    repository-relative paths of the files that count. Nothing of tox, pytest or npm is parsed.
    The text is split into words (_commands), and a word counts when, read from the
    directory of its configuration file, it is the path of a file in ``known``: ``-r`` and ``-c``
    attached before a path are options and no part of it, and ``{toxinidir}/`` is that directory.
    So a word that only looks like a path names nothing, a directory names nothing, and what a
    tool makes while it runs (``dist/``, a coverage report) is no file of the repository.
    """
    return {name: sorted(named) for name, text in sorted(texts.items()) if (named := _named_files(name, text, known))}


def _dependency_list(path, listed, kind):
    """Whether a file that verifier-owned configuration names is a list of requirements or
    constraints that stays with it: one an installer is given as such (``listed``, see
    _named_files) that is neither source nor a test (``kind``: the snapshot's). Nothing else is
    one, whatever its name: a requirements.txt that a command merely mentions, a configuration
    file a tool is given after -c, a data file. The build, lock and launcher files that are
    dependencies by their names (DEPENDENCY_FILES: pyproject.toml, setup.py, a Makefile) are
    none either: an author writes its own, or other rules keep them."""
    return listed and kind in ("dependency", "other") and PurePosixPath(path).name not in DEPENDENCY_FILES


def _followed_references(root, texts, known, kinds, kept=None):
    """configuration_references of ``texts`` and of the dependency lists they lead to, in the tree
    ``root``: ({file: paths}, the lists).

    A list of requirements names lists in turn (``-r base.txt``, ``-c ../constraints.txt``, read
    from its own directory, as pip does), so each list found (_dependency_list; ``kinds`` maps a
    path to its kind in the original snapshot, else its name decides) is read as what pip reads.
    With ``kept`` only the lists among those paths are followed: the ones a candidate holds as
    the verifier's. At most MAX_DEPENDENCY_LISTS lists are read, each up to
    MAX_DEPENDENCY_LIST_BYTES.
    """
    references, lists, pending = {}, set(), [(name, text, False) for name, text in sorted(texts.items())]
    while pending:
        name, text, installer = pending.pop(0)
        named = _named_files(name, text, known, installer)
        if named:
            references[name] = sorted(named)
        for path in sorted(named):
            if (path in lists or path in texts or len(lists) >= MAX_DEPENDENCY_LISTS
                    or kept is not None and path not in kept
                    or not _dependency_list(path, named[path], kinds.get(path) or classify(path))):
                continue
            lists.add(path)
            file = Path(root) / path
            if _ordinary_file(file) and file.stat().st_size <= MAX_DEPENDENCY_LIST_BYTES:
                pending.append((path, file.read_text(encoding="utf-8", errors="replace"), True))
    return references, lists


def _kept_configuration(target, found=None):
    """{file: text} of the test-runner and tox settings the verifier keeps in a candidate of
    ``target``, as far as they can name files: the sections it restores into shared files, and
    the files it keeps whole (dedicated pytest files, shared files whose sections cannot be
    separated). Ignore rules name patterns, not files, and the configuration of a tool that
    launches a check is that check's own matter: what it includes is not inferred
    (verification.LIMITATIONS). ``found``: _verifier_configuration's result, where the caller
    has it."""
    owned, sections = found or _verifier_configuration(target)
    texts = dict(sections)
    for name in owned:
        if PurePosixPath(name).name != ".gitignore" and name not in texts:
            try:
                texts[name] = (Path(target) / name).read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass  # a file that cannot be read names nothing that can be followed
    return texts


def dependency_lists(root, texts, kinds):
    """The lists of requirements and constraints that the verifier-owned configuration ``texts``
    names among the files of the original snapshot (``kinds``: path to kind), followed through
    the lists themselves (_followed_references), as the tree ``root`` holds them."""
    return _followed_references(root, texts, set(kinds), kinds)[1]


def _rejection(problems, details):
    shown = []
    for category in REJECTIONS:
        paths = sorted(problems.get(category, []))
        if paths:
            named = [path + (" (" + details[path] + ")" if path in details else "") for path in paths]
            shown.append(rejection_words(category) + ": " + ", ".join(_limited(named)))
    return GeneratedOutputRejected(
        "Generated output was rejected. It contains " + "; and ".join(shown) + ".", problems)


def _foreign_product(path, name, item, original):
    """Whether the draft file at ``path`` (``item``: its path in the drafts, ``name``: its own name) is a
    compiled product by its first bytes (performance_commands.compiled_kind: the rule by which a built command
    claim's candidate is swept) that the original's commit does not hold with the same bytes at the same path
    (``original``: the frozen original's baseline, whose snapshot has every file's digest; without one no file
    is the original's)."""
    from . import performance_commands
    if performance_commands._kind_of(str(path), name) is None:
        return False
    entry = (((original or {}).get("snapshot") or {}).get("files") or {}).get(item)
    return not (isinstance(entry, dict) and entry.get("sha256") is not None
                and entry["sha256"] == performance_commands._digest(str(path)))


def integrate(authoring, worktree, protected, *, baseline=None, carried=(), restore=True, submodules=None, designed=(),
              built=False):
    """Replace the verifier's implementation with generated files only.

    Copy, delete and draft handling classify directories identically (see
    ``_directory_kind``). Verifier-owned files stay in place: frozen tests and
    inputs, ``.gitignore`` files, ``.gitmodules``, dedicated pytest files, the test-runner, build and
    lock files of another ecosystem the original declares (verification.verifier_file), launcher configuration,
    original files in unmeasured directories and a frozen link from one test
    directory to another. So does the empty directory of every Git submodule of the
    worktree: its entry stays in the candidate's commit at the commit the original pins
    it at, and a generated file at or below its path is refused in words of its own
    (``submodule_path``). Generated copies of verifier-owned configuration are
    left out and reported; generated pytest sections are
    stripped from shared files and the original sections restored. Generated
    files that the ignore rules match are included explicitly. ``baseline``
    (``{"original_baseline_path": ...}``) gives the verifiers' shadowing context.

    A generated file at a path where the verifier provides its own (a license
    notice, a file a check reads: ``protected``) is left out and reported like
    generated configuration, never copied: the original is what the candidate
    holds either way, and an author in an empty workspace cannot see it will be
    there. So is, with ``baseline``, any file put into a directory that a check
    freezes whole (verifier_directories): it would change that check's frozen
    fingerprint. Where the candidate does not hold the original's file at a
    verifier-owned path (one that became the verifier's after the candidate was
    first integrated, see _original_in_place), the original's is put back first,
    and the result names the paths (``restored_verifier_files``, only when there
    is one). That is a job's rule (``restore``): a candidate that is repaired
    outside a job is its owner's own tree, whose verifier-owned files the owner
    may have changed, and it is left as it comes. Two kinds stay a refusal: a
    file that is a test by its path and
    no production file of the drafts (a new test, or one written over an
    original; a file at a frozen test's path that the drafts hold as production
    is left out like any other frozen path) or a test because the original's
    pytest configuration collects it (repository.collected_as_test), and a file
    the contract carries
    (``carried``), which its author was given to build on, so that code written
    for other data does not fail unexplained. A third is a file in or below a
    directory in which the job's designed tests stand (``designed``: the plan's
    leaf_assignment.designed_places, which a job gives): the usual one lies
    among the tests, where every file is refused as a test, but a design of a
    project whose own test runner collects nothing there puts its files into a
    directory beside the project's own tests, among the source, and a file an
    author wrote there that is no test by its name would be taken into the
    candidate beside the verifier's own. It is refused in words of its own
    (``designed_tests_place``): the directory is the verifier's whole. A
    directory of the same name that holds no designed test of the plan is like
    any other, the original's own included.

    A generated file that other tools run or obey (acted_on: an agent's
    instructions and settings, CI workflows, editor tasks, hook configuration)
    is never copied either, whether the original has one there or not, and the
    result names it (``ignored_tool_files``, only when there is one). Nothing
    is refused for it: a command line may leave such a file in a workspace by
    itself. A path the verifier owns or carries is the verifier's as before.

    The settings the verifier keeps or restores name files of the original (a
    tox table: a script it runs, a data file). The lists of requirements among
    them are the verifier's and stay (protected_files); the other paths are an
    author's to write. Those at which the candidate holds no file once it is
    written are named in the result, per configuration file
    (``unresolved_configuration_references``, only when there are any): what
    counts as a path is read from the frozen original's files with
    ``baseline``, else from the files this call replaces.

    Output that cannot be integrated raises GeneratedOutputRejected before
    anything of it is written (the verifier's files that were put back stay; a
    job's save returns its worktree to the candidate it held), with every
    offending path by category: names that are not
    text (shown_name), links, files that cannot be read, tests and check
    inputs, files at kept paths (``carried``: the refusal says that the file is
    kept as the original's and is not to be written), files at or below the
    path of a submodule, unmeasured directories,
    shadowing modules and configuration whose
    pytest settings cannot be separated. NoImplementationFiles means nothing
    deliverable was produced.

    ``built``: the job builds a candidate from its source (a selected leaf of a compiled language,
    whose designed files the verifier builds against every tree, or a command claim with a build).
    A draft that is a compiled product by its content is then refused too (``compiled_file``),
    unless the original's commit holds the same bytes at the same path (_foreign_product): no
    candidate's commit holds a compiled file the original does not, so every build of a
    candidate, of its designed tests, its benchmark files and its command claims, compiles what
    its source says, and the delivered branch holds what was verified. A job that builds nothing
    takes such a file as the data it is, as it always did.
    """
    from . import verification
    from .capabilities import source_inventory

    source, target = Path(authoring), Path(worktree)
    protected, carried = set(protected), set(carried)
    original = None if baseline is None else verification._load_baseline(Path(baseline["original_baseline_path"]))
    whole = [] if original is None else verifier_directories(original)
    # Before anything of the candidate is read: its verifier-owned files are the original's.
    restored = _original_in_place(target, protected, original) if restore else []
    # The original's pytest configuration stays in force in the candidate.
    collection, naming = pytest_collection(target), pytest_naming(target)
    production = source_inventory(source)
    owned, sections = _verifier_configuration(target)
    settings = _kept_configuration(target, (owned, sections))  # what may name files, read before anything changes
    # The ecosystems the original declares (the candidate's tree, where no baseline says): what their
    # tables call the verifier's stays in place, and an author's file of such a name is left out.
    held = original["snapshot"]["files"] if original is not None else list(_tree_files(target))
    declared = verification.declared_ecosystems(held)
    # Where the original declares a Node package, what its test run loads beside the tests is a test by its
    # name at or below that package (repository.setup_test): an author's file of such a name is refused.
    node_packages = repository_node_packages(held)
    # Frozen verifier inputs are kept byte-for-byte and never merged into; nor is a file that is the
    # verifier's whole (a Node project's package.json: its scripts are no section to restore).
    sections = {name: text for name, text in sections.items()
                if name not in protected and not verification.verifier_file(name, declared)}
    shadow = _shadow_context(target, baseline)
    # The entries of the commit that are directories here, and stay. Git must say which: an empty answer
    # for want of one would have the directories removed and the drafts written into them.
    # (``submodules``: the answer, where the caller asked before it changed anything.)
    submodules = submodule_entries(target, strict=True) if submodules is None else submodules
    dedicated = verification.TEST_RUNNER_FILES | {".gitignore"}
    configuration = verification.LAUNCHER_CONFIG_NAMES | verification.SHARED_RUNNER_FILES | dedicated
    generated, runtime, dropped, stripped, texts, tools = [], [], [], [], {}, []
    # (``compiled_file`` has its list only where a draft is one: a rejection's categories are a record, and one
    # of a job that has no such draft reads as it always did.)
    problems, details = {category: [] for category in REJECTIONS if category != "compiled_file"}, {}
    # The directories of the job's designed tests, each as a path that ends with its separator.
    places = sorted({place.rstrip("/") + "/" for place in designed if isinstance(place, str) and place.strip("/")})
    for directory, dirs, names in os.walk(source):
        base = Path(directory)
        parts = base.relative_to(source).parts
        kept = []
        for name in sorted(dirs):
            kind = _directory_kind(source, parts + (name,))
            if kind in {"private", "runtime", "output"}:
                if kind != "private":
                    runtime.append(PurePosixPath(*parts, name).as_posix())
                continue
            if not text_name(name):  # and nothing below it is named in text
                problems["non_utf8_name"].append(shown_name(PurePosixPath(*parts, name).as_posix()))
                continue
            if (base / name).is_symlink():
                problems["symbolic_link"].append(PurePosixPath(*parts, name).as_posix())
                continue
            kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            path = base / name
            item = PurePosixPath(*parts, name).as_posix()
            if _private_name(name):
                continue
            if not text_name(item):  # no record can name it, and the candidate's commit would carry it
                problems["non_utf8_name"].append(shown_name(item))
                continue
            if path.is_symlink():
                problems["symbolic_link"].append(item)
                continue
            if not path.is_file():
                continue
            if path.stat().st_nlink != 1:
                problems["linked_file"].append(item)
                continue
            if item == REPORT_MAPPING:
                continue
            held = next((entry for entry in submodules if item == entry or item.startswith(entry + "/")), None)
            above = next((entry for entry in submodules if entry.startswith(item + "/")), None)
            if held is not None or above is not None:
                # Nothing of a submodule is the author's: its directory stays, and stays empty. A file at a
                # folder above it would have to be written where that directory is.
                problems["submodule_path"].append(item)
                details[item] = "the submodule at " + held if held is not None else (
                    "a file where the folder of the submodule at " + above + " is")
                continue
            if _directory_kind(source, parts) == "unmeasured":
                problems["unmeasured"].append(item)
                continue
            if (name in dedicated or item in owned or item == ".gitmodules" and submodules
                    or verification.verifier_file(item, declared)
                    or (item in protected and name in configuration)):
                # Verifier-owned configuration stays in force; generated copies are
                # left out and reported, never used.
                dropped.append(item)
                continue
            if acted_on(item) and item not in protected and item not in owned and item not in carried:
                tools.append(item)  # what other tools would run or obey: no candidate holds an author's
                continue
            if not _readable(path):  # refused here, before the worktree loses a file to a copy that fails
                problems["unreadable_file"].append(item)
                continue
            if built and _foreign_product(path, name, item, original):
                problems.setdefault("compiled_file", []).append(item)  # the job builds from source: no compiled draft
                continue
            if item in carried:
                problems["kept_file"].append(item)  # the original's, kept: said as that, and not as a test
                continue
            if (classify(item) == "test" and item not in production or setup_test(item, node_packages)
                    or collected_name(item, collection) and collected_as_test(item, path.read_bytes(), collection, naming)):
                problems["verifier_owned"].append(item)
                continue
            if any(item.startswith(place) for place in places):
                problems["designed_tests_place"].append(item)  # where the job's designed tests stand: the verifier's whole
                continue
            if item in protected or any(item.startswith(directory + "/") for directory in whole):
                dropped.append(item)  # the verifier's own path, or its own directory: the author's file is never used
                continue
            if any(item.startswith(p + "/") or p.startswith(item + "/") for p in protected):
                problems["frozen_path_conflict"].append(item)
                continue
            data = path.read_bytes() if name in verification.SHARED_RUNNER_FILES else None
            if data is not None and (item in sections
                                     or verification.test_runner_settings(item, data) is not None):
                text, removed, problem = _without_runner_settings(item, data)
                if problem is not None:
                    problems[problem[0]].append(item)
                    if problem[1]:
                        details[item] = problem[1]
                    continue
                texts[item] = text
                if removed:
                    stripped.append(item)
            identity = verification.import_identity(item, shadow["roots"])
            if (identity is not None and identity not in shadow["baseline"]
                    and verification.shadows(identity, shadow["names"])):
                problems["shadow"].append(item)
                continue
            generated.append((path, PurePosixPath(*parts, name)))
    for name, section in sorted(sections.items()):
        try:
            texts[name] = _restore_runner_sections(name, texts.get(name, ""), section)
        except ValueError:
            problems["unrestorable_test_runner_settings"].append(name)
    if any(problems.values()):
        raise _rejection(problems, details)
    if not generated:
        undelivered = sorted(dropped + runtime + tools)
        raise NoImplementationFiles(
            "The rewrite runner produced no implementation files"
            + ("; it wrote only files that are not delivered: " + ", ".join(_limited(undelivered))
               if undelivered else ""),
            {"not_delivered": undelivered})
    keep = protected | owned
    files, directories, unmeasured = [], [], []
    for directory, dirs, names in os.walk(target):
        base = Path(directory)
        parts = base.relative_to(target).parts
        descend = []
        for name in sorted(dirs):
            path = base / name
            kind = _directory_kind(target, parts + (name,))
            if kind in {"private", "runtime"}:
                continue
            if kind in {"output", "unmeasured"}:
                # Original files nanolize never measures stay as verifier-owned input.
                unmeasured.append(PurePosixPath(*parts, name).as_posix())
                continue
            if path.is_symlink():
                if PurePosixPath(*parts, name).as_posix() not in keep:  # a frozen link to a test directory stays
                    files.append(path)
                continue
            if PurePosixPath(*parts, name).as_posix() in submodules:
                continue  # the empty directory of a submodule stays, and with it the entry in the commit
            descend.append(name)
            directories.append(path)
        dirs[:] = descend
        files.extend(base / name for name in names
                     if not _private_name(name) and PurePosixPath(*parts, name).as_posix() not in keep
                     and not verification.verifier_file(PurePosixPath(*parts, name).as_posix(), declared))
    kinds = {} if original is None else {name: value.get("kind") for name, value in original["snapshot"]["files"].items()}
    known = set(kinds) if original is not None else keep | {path.relative_to(target).as_posix() for path in files}
    for path in files:
        path.unlink()
    for path in sorted(directories, key=lambda p: len(p.parts), reverse=True):
        if not any(path.iterdir()):
            path.rmdir()
    written = {}
    for path, relative in generated:
        written[relative.as_posix()] = path
    for name in texts:
        written.setdefault(name, None)
    for name, path in sorted(written.items()):
        destination = target / name
        if any(parent.is_symlink() for parent in destination.parents[:len(PurePosixPath(name).parts)]):
            raise ValueError("Generated destination is redirected by a symbolic link")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name in texts:
            destination.write_bytes(texts[name].encode("utf-8"))
        else:
            shutil.copyfile(path, destination)
        if path is not None:
            destination.chmod(path.stat().st_mode & 0o777)
    included = _include_ignored(target, [relative.as_posix() for _, relative in generated])
    named = _followed_references(target, settings, known, kinds, kept=protected)[0]
    unresolved = {name: _limited(missing) for name, paths in sorted(named.items())
                  if (missing := [path for path in paths if not (target / path).is_file()])}
    return {"generated_files": len(generated),
            "preserved_verifier_files": sum((target / name).is_file() for name in protected),
            "verifier_owned_files": _limited(owned),
            "restored_test_runner_sections": sorted(sections),
            "stripped_test_runner_settings": sorted(stripped),
            "ignored_runtime_directories": _limited(runtime),
            "ignored_generated_files": _limited(dropped),
            **({"ignored_tool_files": _limited(tools)} if tools else {}),
            **({"restored_verifier_files": _limited(restored)} if restored else {}),
            **({"unresolved_configuration_references": unresolved} if unresolved else {}),
            "included_ignored_files": _limited(included),
            "preserved_unmeasured_directories": _limited(unmeasured)}
