# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a job does with the selected capabilities its freeze cannot verify on this machine.

A capability that ends a freeze without a valid test was rewritten all the same, and the delivery
said so as a gap: in one job six of eight capabilities were written again with nothing that would
notice a mistake. The owner's policy (capabilities.UNTESTED: keep, rewrite, drop; the manifest's
``untested_capabilities``) now says what becomes of such a capability, and the job applies it itself
once, before its seal (job_tools.freeze.settle_untested):

- why it could not be verified is its cause, one reason of capabilities.REASONS, and the cause's
  group decides with the policy. What the test environment is to blame for (a check that fails on
  the original, a check that ran no case there) is always kept as the original's, with the advice to
  repair the environment and run again, unless the policy is rewrite. What this machine's hardware
  cannot run, and what simply has no valid test, follow the policy;
- keep: the capability's files join the manifest's ``carry``, so every candidate holds them as the
  original's and no author writes them;
- drop: the capability leaves the job's selection, as one its user deselected, EXCEPT where
  something that stays needs it: then it is kept, with the reason needed_by_kept. What stays needs
  it when a capability that stays depends on it; when a file that stays imports a file of it (the
  plan's table of imports, the package files a staying file is imported through, and compiled
  sources that build a module a staying file imports); and when a check that stays needs it (a
  check that also names a capability that stays, which a drop would leave "mixed"; a check or a
  designed test of a staying capability that imports a file of it, or loaded one at the baseline).
  What a staying file or check written in JavaScript or TypeScript needs is read as what a
  Python one needs is (es_imports.runtime_needs: its imports, by the files they name).
  What the step cannot decide it keeps: a check of which nothing says what it reads, and a
  staying file that may import more than could be read. A required capability, and one a file of
  which the reviewed manifest already carries, is kept too;
- rewrite: nothing changes here, and the seal says which capabilities are rewritten with no test.

The decision is the job's own record (RECORD in its directory), not a change of the reviewed
manifest: every plan the job makes afterwards applies it (applied, through execution._replan),
whichever manifest it plans, so that a plan made for a designed test, an authorization or a dropped
design holds the same kept files and the same selection.
"""

from __future__ import annotations

import ast
import copy
import os
import re
from pathlib import Path

RECORD = "untested-settled.json"  # in the job directory: what the job kept and left out, and why
# What the manifest's note says of a capability the job itself kept, apart from one its host declared.
NOTE = "found unverifiable at the end of the freeze"


# The environment's causes a check's own run can show (_of_check), in the order one of them is named for
# a leaf whose checks show several: what is most plainly repaired first.
_ENVIRONMENT = ("original_check_failed", "check_stopped", "skipped_for_missing_package", "no_case_on_original",
                "cause_not_readable", "gpu_not_in_time")


def _of_check(check, row):
    """What the run of ``check`` on the original (``row``, its result in the baseline) says of why
    it is no test here, as a reason of capabilities.REASONS; None for a check without a row, one
    that did not run for something else, and one that ran cases and passed (what makes that one no
    valid test is the test, not the machine or the environment).

    - It was not run because it cannot be executed where the job's checks run (it declares GPUs,
      this machine has none and no partition gives one; its owner excluded it for that): needs_gpu.
    - Its batch got no GPUs: needs_gpu where the scheduler refused the request for want of them,
      gpu_not_in_time where the batch only did not start in time, and where the row does not say
      which (a baseline of before the cause was kept): a busy queue says nothing of the machine.
    - A stopping signal ended both of its starts (a job of a local pair starts such a run once more,
      and this is the second run, stopped again: check_executor.twice_if_stopped): check_stopped. A
      run that another process stopped did not fail, and says nothing about the original.
    - It ran and did not pass: original_check_failed.
    - It passed and executed no case: what its skipped cases state (capabilities.skipped_cause)."""
    from . import capabilities
    from .check_executor import EXCLUDED, NO_GPU, REFUSED, stopped_twice
    status = row.get("status")
    if stopped_twice(row):
        return "check_stopped"
    if status == "not_run":
        if row.get("reason") == EXCLUDED:
            return "needs_gpu"
        if row.get("reason") == NO_GPU:
            return "needs_gpu" if row.get("cause") == REFUSED else "gpu_not_in_time"
        return None
    if status is None:
        return None
    if status != "passed":
        return "original_check_failed"
    cases = row.get("cases")
    if isinstance(cases, dict) and not cases.get("executed"):
        return capabilities.skipped_cause(cases, row.get("case_skips"), check.get("gpus") or 0)
    return None


def causes(plan, baseline, leaves, failed=None):
    """Why each of ``leaves`` (selected capabilities ``baseline`` leaves without a valid test) could
    not be verified, as one reason of capabilities.REASONS: {leaf: reason}.

    ``failed`` ({leaf: code}, execution._failed_in_capture): the leaves of which the capture after a
    design took a designed file out again because the file's own check did not pass there. That
    check is not in ``baseline`` any more. It is read as what it was while such a check stayed in
    the baseline: a check of the leaf that did not pass on the original (not_passing_on_original),
    or one that did not repeat (not_repeated_identically), so that the leaf is the environment's
    and kept, and not one that nothing was designed for.

    From what each check of the leaf did on the original (_of_check: the baseline's own rows) and
    from the baseline's leaf coverage (``why_missing``: the problems of the leaf's checks). The
    policy drop leaves out of the edition what this machine's hardware cannot run, so hardware
    is said only where every check of the leaf says so, and whatever is in doubt is the
    environment's, which is kept:

    - the environment first, because a second run can change it: a check of the leaf that did not
      pass on the original, or skipped every case for a package that is not installed, or ran no
      case, or skipped every case for a cause that cannot be read, or whose batch did not get its
      GPUs in time (_ENVIRONMENT, in that order);
    - hardware, where EVERY check of the leaf says it: needs_gpu where one of them could not be
      given its GPUs at all, else all_cases_skipped (each skipped every case with reasons that
      name a device). A leaf with another check that runs here has code that runs here;
    - original_check_failed where a check of the leaf did not pass or did not repeat (the
      coverage's codes: a check that ran once, or prints something else each time);
    - gpu_not_in_time where a check ran and passed and the batch of its knockouts got no GPU: the
      device was there for the check itself;
    - everything else is no_valid_test: its checks pass with the leaf knocked out, none could be
      designed, or no check names it."""
    from . import capabilities
    from .leaf_test_validity import NO_GPU
    why = (baseline.get("leaf_coverage") or {}).get("why_missing") or {}
    results = {item.get("name"): item for item in baseline.get("checks") or [] if isinstance(item, dict)}
    found = {}
    for leaf in leaves:
        codes = set(why.get(leaf) or ())
        said = [_of_check(check, results.get(check["name"]) or {}) for check in plan["checks"]["retained"]
                if leaf in (check.get("capabilities") or ())]
        gone = (failed or {}).get(leaf)  # how a designed file of the leaf ended that a capture took out again
        if gone == "not_passing_on_original":
            said.append("original_check_failed")
        elif gone:
            # A file that varied passed, with cases: its row said nothing of the machine (None), so not EVERY
            # check of the leaf said hardware, and the coverage's code made the leaf the environment's.
            codes.add(gone)
            said.append(None)
        environment = [reason for reason in _ENVIRONMENT if reason in said]
        if environment:
            found[leaf] = environment[0]
        elif said and all(capabilities.reason_group(reason) == "hardware" for reason in said):
            found[leaf] = "needs_gpu" if "needs_gpu" in said else "all_cases_skipped"
        elif codes & {"not_passing_on_original", "not_repeated_identically"}:
            found[leaf] = "original_check_failed"
        elif NO_GPU in codes:
            found[leaf] = "gpu_not_in_time"
        else:
            found[leaf] = "no_valid_test"
    return found


def _imported(tree, package):
    """The dotted names a module imports by a static import, anywhere in it: of ``import a.b`` the
    name; of ``from a import b`` the module and each name under it, which may be a submodule; a
    relative import resolved against ``package`` (the dotted package the file is in). A name built
    at run time is none."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[:len(parts) - (node.level - 1)] if node.level - 1 <= len(parts) else []
                base = ".".join([*parts, *([base] if base else [])])
            if base:
                found.add(base)
            found.update((base + "." if base else "") + alias.name for alias in node.names if alias.name != "*")
    return found


def static_needs(root, plan, sources, candidates):
    """``(needed, unread)``: the files among ``candidates`` that the Python files ``sources`` of the
    tree ``root`` need by a static import, and the sources that could not be read or parsed.

    Beside a Python file a source imports, two needs that are no row between two Python files in
    the plan's table of imports: the ``__init__.py`` of every package a source imports from or
    through (importing ``pkg.sub`` runs ``pkg/__init__.py``), and a source of compiled code that
    builds the module a source imports (``from pkg import _fast`` or ``import pkg._fast`` where no
    Python file is that module and a file ``pkg/_fast.<suffix>`` is a candidate). One job's drop
    would have left out a kernel written in C that the staying Python code imports."""
    from .check_scope import _modules
    modules = _modules(Path(root), plan)
    names = {}
    for module, paths in modules.items():
        for path in paths:
            names.setdefault(path, module)
    stems = {}
    for path in candidates:
        if not path.endswith(".py") and "." in path.rsplit("/", 1)[-1]:
            stems.setdefault(path.rsplit(".", 1)[0], set()).add(path)
    needed, unread = set(), []
    for source in sorted(sources):
        if not source.endswith(".py"):
            continue
        try:
            tree = ast.parse((Path(root) / source).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError, ValueError):
            unread.append(source)
            continue
        module = names.get(source, "")
        package = module if source.rsplit("/", 1)[-1] == "__init__.py" else module.rpartition(".")[0]
        for dotted in _imported(tree, package):
            parts = dotted.split(".")
            for size in range(1, len(parts) + 1):
                needed.update(path for path in modules.get(".".join(parts[:size]), ()) if path in candidates)
            if dotted in modules:
                continue
            parent, _, leaf = dotted.rpartition(".")
            for path in modules.get(parent, ()) if parent else ():
                if path.rsplit("/", 1)[-1] == "__init__.py":
                    needed |= stems.get(path[:-len("__init__.py")] + leaf, set())
            if not parent:
                needed |= stems.get(leaf, set()) | stems.get("src/" + leaf, set())
    return needed, unread


def _read_by(check, root=None):
    """The files of ``check`` that are read for what they import: its declared inputs that are
    Python or JavaScript and TypeScript source (a directory among them is not opened), and, with
    the tree ``root``, the JavaScript and TypeScript files its command names (a relative path
    among its words that is a file there: a test runner's test file). A Python file a command
    names is not among them, as it never was: what a Python check needs is known from its test
    nodes and from what it loaded."""
    from .es_imports import reads
    found = {name for name in check.get("inputs") or ()
             if isinstance(name, str) and (name.endswith(".py") or reads(name))}
    if root is not None:
        for word in check.get("argv") or ():
            if isinstance(word, str) and word.startswith("-") and "=" in word:
                word = word.partition("=")[2]  # an option's value (--import=./setup.mjs) is a file the run loads
            if isinstance(word, str) and reads(word) and not os.path.isabs(word) and ".." not in Path(word).parts \
                    and (Path(root) / word).is_file():
                found.add(Path(word).as_posix())
    return found


def _unread_words(check, root, sources):
    """Whether the command or the inputs of ``check`` name something of the tree ``root`` that was
    not read for what it imports (``sources``: what was): a directory, a pattern of files, or a
    JavaScript, TypeScript or Python file that is none of the sources. A word is what stands
    alone or behind the ``=`` of an option (``--import=./setup.mjs``); a word that names nothing
    of the tree (an option, a test's name, a number) says nothing."""
    from .es_imports import reads
    for word in (*(check.get("argv") or ())[1:], *(check.get("inputs") or ())):
        if not isinstance(word, str):
            continue
        value = word.partition("=")[2] if word.startswith("-") and "=" in word else None if word.startswith("-") else word
        if not value or os.path.isabs(value):
            continue
        if ".." in Path(value).parts:  # tests/../tests/more names what tests/more names; one that leaves the tree, nothing
            value = os.path.normpath(value) + ("/" if value.endswith("/") else "")
            if value.split(os.sep)[0] == os.pardir:
                continue
        code = value.endswith(".py") or reads(value)
        if any(mark in value for mark in "*?[") and ("/" in value or code):
            return True  # a pattern of files: which ones it names is the runner's to say
        place = Path(root) / value
        if place.is_dir() or code and place.is_file() and Path(value).as_posix() not in sources:
            return True
    return False


# Options of node that load a file before the program, or change how every import is resolved: in a check's
# NODE_OPTIONS any of them, and in its command the second kind, say that the run loads more than was read.
_LOADS = ("--import", "--require", "-r", "--loader", "--experimental-loader")
_RESOLVES = ("--loader", "--experimental-loader")
# What a test runner's configuration holds that no reader here follows: the configurations of other
# projects, and a configuration it extends or merges in.
_NOT_FOLLOWED = re.compile(r"\b(?:projects|workspace|extends|mergeConfig|defineWorkspace)\b")
# What stands after a key of setup files where the reader of a configuration sees every file: one string, or a
# list of strings and nothing else.
_PLAIN = re.compile(r"""(?:(['"])[^'"`$\\]*\1|\[\s*(?:(['"])[^'"`$\\]*\2\s*,?\s*)*\])""")


def _node_check(check, sources):
    """Whether ``check`` is one of a Node project's: its program is node or a launcher of that
    ecosystem, or one of the files it is known by (``sources``) is JavaScript or TypeScript."""
    from . import ecosystems
    from .es_imports import reads
    argv = check.get("argv") or ()
    program = argv[0] if argv and isinstance(argv[0], str) else ""
    return (ecosystems.NODE in (ecosystems.interpreter_of(program), ecosystems.launcher_of(program))
            or any(reads(path) for path in sources))


def _configured(check, root, plan):
    """``(loaded, unplaced)`` for a check of a Node project (_node_check): the files its run loads
    that no word of it names, and whether something it loads cannot be placed.

    ``loaded``: the configuration files of a test runner at the tree's root that are TypeScript or
    JavaScript (repository.SETUP_CONFIGURATIONS: vitest's, vite's, jest's), and the files those
    name as files to run before the tests (repository.configured_setup_files: plain strings under
    ``setupFiles``, ``globalSetup`` and jest's keys). Which runner the check starts is not asked:
    what a configuration at the root loads is counted for every such check, so a check of
    another runner is known by a little more than it loads, never by less.

    ``unplaced``: the check's NODE_OPTIONS load a file or a loader, or its command names a loader
    (what that one resolves is not what was read); its command names a configuration (``--config``,
    ``-c``) that is none of those at the root; a configuration at the root cannot be read, names
    its setup files in another way than as plain strings, names one that is a file of the tree
    and that the reader did not find, or holds what is not followed (the configurations of
    projects or of a workspace, one it extends or merges in). What such a check loads nobody
    knows here."""
    import fnmatch
    import json

    from . import repository
    from .es_imports import reads

    def named(option, words):
        return any(word == option or word.startswith(option + "=") for word in words)
    words = [word for word in check.get("argv") or () if isinstance(word, str)]
    environment = check.get("env") if isinstance(check.get("env"), dict) else {}
    if any(named(option, str(environment.get("NODE_OPTIONS") or "").split()) for option in _LOADS) \
            or any(named(option, words) for option in _RESOLVES):
        return set(), True
    measured = plan.get("size_measurement") or {}
    names = {*(plan.get("inventory") or ()), *(measured.get("inventory") or ()), *(measured.get("excluded_files") or ())}
    try:
        names |= {entry.name for entry in os.scandir(root) if entry.is_file(follow_symlinks=False)}
    except OSError:
        return set(), True
    top = sorted(name for name in names if "/" not in name
                 and any(fnmatch.fnmatchcase(name, pattern) for pattern in repository.SETUP_CONFIGURATIONS))
    for index, word in enumerate(words):
        value = (word.partition("=")[2] if word.startswith(("--config=", "-c=")) else
                 words[index + 1] if word in ("--config", "-c") and index + 1 < len(words) else None)
        if value is not None and os.path.normpath(value) not in top:
            return set(), True  # a configuration elsewhere: what it names as setup files is not read
    loaded, written = set(), []
    for name in top:
        try:
            place = Path(root) / name
            if place.stat().st_size > repository.MAX_CONFIGURATION_BYTES:
                return set(), True
            content = place.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return set(), True
        if name == "package.json":
            try:
                jest = json.loads(content).get("jest")
            except (ValueError, RecursionError, AttributeError):
                return set(), True
            if isinstance(jest, dict):
                values = [jest[key] for key in repository.SETUP_KEYS if key in jest]
                if "projects" in jest or any(not (isinstance(value, str) or isinstance(value, list)
                                                  and all(isinstance(item, str) for item in value)) for value in values):
                    return set(), True
                written += [item for value in values for item in ([value] if isinstance(value, str) else value)]
            continue
        if name.startswith("vitest.workspace.") or _NOT_FOLLOWED.search(content):
            return set(), True
        for key in re.finditer(r"\b(?:%s)\b[\"']?\s*:\s*" % "|".join(repository.SETUP_KEYS), content):
            plain = _PLAIN.match(content, key.end())
            if plain is None:
                return set(), True
            written += re.findall(r"""['"]([^'"]*)['"]""", plain.group())
        if reads(name):
            loaded.add(name)
    found = repository.configured_setup_files(root, names)
    for item in written:
        # A name the reader did not find and that is a file of the tree all the same (one the plan measured
        # under no name, a suffix the reader does not try): what it imports was not read.
        item = item.replace("\\", "/")
        item = os.path.normpath(item[len("<rootDir>/"):] if item.startswith("<rootDir>/") else item)
        if item.startswith((os.pardir, os.sep)):
            continue
        there = [item + suffix for suffix in ("", *repository.SETUP_SUFFIXES) if (Path(root) / (item + suffix)).is_file()]
        if there and not set(there) & found:
            return set(), True
    return loaded | found, False


def check_needs(plan, baseline, root=None):
    """What each check of ``plan`` needs of the tree, for the question whether a check that stays
    needs a capability that would go: ``[{"name", "capabilities", "files", "unknown"}]``.

    ``files``: the files of the tree the check's own test files import (the baseline's scope
    evidence, where the check was inspected), the files it loaded when the baseline ran it (its
    runtime audit's modules), and, with the original's tree ``root``, what its test files, its
    declared inputs and the JavaScript or TypeScript files its command names need by what they
    import (_read_by, es_imports.runtime_needs). ``unknown``: nothing of that can be said of the
    check (it was not inspected, declares no input that can be read, names no such file, and has
    no record of what it loaded) or one of its files could not be read whole: what such a check
    needs nobody knows here.

    A check of a test runner of another ecosystem (``node ... tests/a.test.ts``) is inspected by
    nobody and loads no recorded module, so before it was always unknown, and every capability
    that would have gone beside it was kept undecided. Now the files it names, and the inputs it
    declares, are read for what they import. Such a check is known only when every word of it
    that names something of the tree was read: one that also names a directory, a pattern of
    files, or a file that is not read runs more than was read, and stays unknown (_unread_words).
    Read means read by a reader: a JavaScript or TypeScript file that is of no Node package (no
    package.json in its directory or above) is asked by nobody (es_imports.not_asked), and a
    check that names one, or declares one, is unknown as it was before such files were read at
    all: what would go beside it is kept.

    A check of a Node project also loads what no word of it names: the configuration of its test
    runner, and the files that one runs before the tests. They are read with the files the check
    names, and what they import is among the check's needs; where something the run loads cannot
    be placed (_configured), the check is unknown."""
    inventory = set(plan.get("inventory") or ())
    base = str(plan.get("root") or "").rstrip("/") + "/"
    inspected = {item.get("name"): item for item in (baseline.get("scope_evidence") or {}).get("checks") or ()
                 if isinstance(item, dict)}
    ran = {item.get("name"): item for item in baseline.get("checks") or () if isinstance(item, dict)}
    found = []
    for check in plan["manifest"]["checks"]:
        evidence, result = inspected.get(check["name"]) or {}, ran.get(check["name"]) or {}
        files = {path for entry in evidence.get("imports") or () for path in entry.get("paths") or ()}
        loaded = (result.get("runtime") or {}).get("modules")
        for module in loaded if isinstance(loaded, list) else ():
            for path in (module.get("origin"), *(module.get("paths") or ())) if isinstance(module, dict) else ():
                if isinstance(path, str) and path.startswith(base):
                    files.add(path[len(base):])
        sources = {node.split("::", 1)[0] for node in evidence.get("test_nodes") or ()} | _read_by(check, root)
        unread, passed_over, unplaced = [], [], False
        if root is not None and sources:
            from .es_imports import not_asked, runtime_needs
            if _node_check(check, sources):
                # What the run loads that no word of the check names: the test runner's configuration and
                # the files it runs before the tests. They are read as the files the check names are.
                configured, unplaced = _configured(check, root, plan)
                sources |= configured
            needed, unread = runtime_needs(root, plan, sources, inventory)
            files |= needed
            # A JavaScript or TypeScript file of no Node package is read by nobody (a script of a project of
            # another kind): naming it says nothing of what the check needs.
            passed_over = not_asked(root, plan, sources)
        known = evidence.get("status") == "inspected" or isinstance(loaded, list) or (
            root is not None and bool(sources) and not passed_over and not unplaced
            and not _unread_words(check, root, sources))
        found.append({"name": check["name"], "capabilities": set(check.get("capabilities") or ()),
                      "files": files & inventory, "unknown": not known or bool(unread)})
    return found


def decide(plan, baseline, root=None, keep_all=False, failed=None):
    """What a job keeps and leaves out of ``plan`` for want of verification, by ``baseline`` (the
    baseline of that plan), as its record (RECORD), or None when there is nothing to settle: the
    policy is rewrite, or no selected capability that an author would write lacks a valid test.
    ``root``: the original's tree, read for what staying files and checks import (static_needs,
    check_needs); without it only the plan and the baseline speak. ``keep_all``: nothing is left
    out; what would be is kept as needed (for a plan a drop made unusable: settle_untested).
    ``failed``: the leaves of which a capture took a designed file out again for the file's own
    failure, each with how it ended (causes).

    The capabilities: selected, owning files, not wholly carried already, without a valid test by
    the baseline's leaf coverage (or with no check at all), and settled: one whose test only awaits
    a knockout that the baseline's time ran out before is left as it is (a time limit is not
    "cannot be verified here").

    The record: ``policy``; ``carried``, each ``{"capability", "reason", "group", "files"}`` (the
    files that join ``carry``) with ``cause`` beside the reason needed_by_kept and ``shared`` for
    the files it shares with a capability an author still writes, which stay that capability's;
    ``dropped``, each ``{"capability", "reason", "group", "files", "tokens", "paths"}`` (how many
    files it alone owned, their tokens, and which they are); ``left``, the capabilities that stay an author's though the
    policy would keep them (``why``: every file of theirs is shared, or the list of kept files
    would pass its bound), where there is one; ``undecided_checks``, the checks that stay of
    which nothing says what they need, where that kept what would have gone (each such entry of
    ``carried`` says ``undecided``: nothing was found that needs it, and nothing could be read);
    ``undecided_files``, the staying files of another language than Python that may import more
    than could be read (a computed import, a file that could not be read whole), where that kept
    a capability with source of the same ecosystem that would have gone, marked the same way (a
    capability without such source is decided as it would have been without the file);
    ``selected_tokens`` (the tokens of the selected
    capabilities' files that the job counts: what the manifest already carried is outside its
    size figure and weighs nothing here) and ``unverified_tokens`` (of them, what is now kept or
    left out for want of verification); and ``nothing_left``: no selected capability is left for
    an author to write."""
    from . import capabilities
    from .leaf_coverage import awaiting_knockout
    manifest = plan["manifest"]
    policy = capabilities.untested_policy(manifest)
    if policy == "rewrite":
        return None
    coverage = baseline.get("leaf_coverage") or {}
    nodes = {node["id"]: node for node in plan["capabilities"]}
    files = {name: set(node.get("files") or ()) for name, node in nodes.items()}
    # What the plan carries, as every reader asks it (capabilities.carried_paths: the manifest's list
    # without the files a selection left out with their capability), and the capabilities carried whole.
    kept, carry = set(plan["selection"]["kept"]), set(capabilities.carried_paths(plan))
    whole = capabilities.wholly_carried(plan) & kept
    waiting = set(awaiting_knockout(coverage.get("why_missing") or {}))
    leaves = sorted(name for name in ((set(coverage.get("missing") or ()) | set(plan.get("unverified_capabilities") or ()))
                                      & kept) - whole - waiting if files[name])
    if not leaves:
        return None
    reasons = causes(plan, baseline, leaves, failed)
    fixed = capabilities._closure(nodes, {name for name, node in nodes.items() if node.get("required")}
                                  | set(plan.get("locked") or ()))
    keep, drop = {}, set()
    for leaf in leaves:
        # Kept whatever the policy: the environment's (repair it and run again), what no selection leaves
        # out, and a capability a file of which its owner (or the owner's rule) already keeps.
        if (policy == "keep" or capabilities.reason_group(reasons[leaf]) == "environment" or leaf in fixed
                or files[leaf] & carry):
            keep[leaf] = reasons[leaf]
        else:
            drop.add(leaf)
    imports = plan.get("file_imports")
    if not isinstance(imports, dict):
        # A plan without the table of imports cannot say what staying code needs: nothing is left out by it.
        keep.update({leaf: reasons[leaf] for leaf in drop})
        drop = set()
    protected = set(plan.get("protected_files") or ())
    checks = check_needs(plan, baseline, root) if drop else []
    undecided, unread, opaque = set(), set(), set()
    while drop:
        staying = kept - drop
        there = protected | set().union(*(files[name] for name in staying)) if staying else protected
        gone = {leaf: files[leaf] - there for leaf in drop}
        # What the staying files need that is no row of the table: package files and compiled modules, and
        # what a staying JavaScript or TypeScript file imports. Of those, the files that may import more than
        # was read (dim): with one among what stays, "nothing that stays needs this" is not known. A Python
        # file that does not parse is not among them, as it never was.
        from .es_imports import runtime_needs
        static, dim = runtime_needs(root, plan, there, set().union(*gone.values())) if root is not None else (set(), [])
        dim = sorted(path for path in dim if not path.endswith(".py"))
        # The checks that stay: one that names a capability that stays, or no capability at all.
        live = [check for check in checks if not check["capabilities"] or check["capabilities"] & staying]
        # A check that stays and of which nothing says what it needs: what would go is not decided, and kept.
        blind = sorted(check["name"] for check in live if check["unknown"])
        needed = {leaf for leaf in drop
                  if keep_all
                  or any(leaf in (nodes[other].get("depends_on") or ()) or nodes[other].get("parent") == leaf
                         for other in staying)
                  or any(set(imports.get(path) or ()) & gone[leaf] for path in there)
                  or gone[leaf] & static
                  # A check that names it beside a capability that stays would be left mixed by the drop; one
                  # that imports a file of it, or loaded one at the baseline, would fail without it.
                  or any(leaf in check["capabilities"] or check["files"] & gone[leaf] for check in live)}
        if blind:
            # Nothing was read of what those checks need: what nothing else needs is kept all the same, and
            # said apart (``undecided``), so that nobody reads "kept code needs it" where nothing was read.
            undecided.update(blind)
            unread |= drop - needed
            needed = set(drop)
        elif dim:
            # A staying file may import more than was read. What it could import is source of its own
            # ecosystem (a JavaScript file imports no Python module): a capability that holds such source
            # is kept, not decided; every other one is decided as it would have been without the file.
            from . import ecosystems
            kinds = {ecosystems.of_path(path) for path in dim} - {None}
            reached = {leaf for leaf in drop - needed if any(ecosystems.of_path(path) in kinds for path in gone[leaf])}
            if reached:
                opaque.update(dim)
                unread |= reached
                needed |= reached
        if not needed:
            break
        keep.update({leaf: capabilities.NEEDED_BY_KEPT for leaf in needed})
        drop -= needed
    authors = kept - drop - set(keep) - whole  # the capabilities an author still writes
    written = set().union(*(files[name] for name in authors)) if authors else set()
    # The bound is the planner's, which counts the manifest's whole list (also the files a selection left out).
    carried, left, listed = [], [], set(carry) | set(manifest.get("carry") or ())
    for leaf in sorted(keep):
        own = sorted(files[leaf] - written)
        why = ("every_file_shared" if not own else
               "carry_limit" if len(listed | set(own)) > capabilities.MAX_CARRIED else None)
        if why:
            left.append({"capability": leaf, "why": why})
            continue
        listed |= set(own)
        shared = sorted(files[leaf] & written)
        carried.append({"capability": leaf, "reason": keep[leaf],
                        **({"cause": reasons[leaf]} if keep[leaf] == capabilities.NEEDED_BY_KEPT else {}),
                        "group": capabilities.reason_group(keep[leaf], reasons[leaf]), "files": own,
                        **({"shared": shared} if shared else {}), **({"undecided": True} if leaf in unread else {})})
    tokens = (plan.get("size_measurement") or {}).get("inventory") or {}

    def weight(paths):
        return sum(int((tokens.get(path) or {}).get("tokens") or 0) for path in paths)
    staying = kept - drop
    there = protected | (set().union(*(files[name] for name in staying)) if staying else set())
    dropped = [{"capability": leaf, "reason": reasons[leaf], "group": capabilities.reason_group(reasons[leaf]),
                "files": len(files[leaf] - there), "tokens": weight(files[leaf] - there),
                "paths": sorted(files[leaf] - there)} for leaf in sorted(drop)]
    if not carried and not dropped:
        return None
    selected = set().union(*(files[name] for name in kept)) if kept else set()
    gone = set().union(*(files[leaf] - there for leaf in drop)) if drop else set()
    unverified = {path for entry in carried for path in entry["files"]} | gone
    return {"schema_version": 1, "policy": policy, "carried": carried, "dropped": dropped,
            **({"left": left} if left else {}),
            # The checks that stay of which nothing says what they need: for them everything was kept.
            **({"undecided_checks": sorted(undecided)} if undecided else {}),
            # The staying files that may import more than was read: for them everything was kept as well.
            **({"undecided_files": sorted(opaque)} if opaque else {}),
            "selected_tokens": weight(selected), "unverified_tokens": weight(unverified),
            # What stays an author's though the policy would keep it (left) is written too.
            "nothing_left": not any(capabilities.left_to_write(files[name], listed, plan.get("inventory"))
                                    for name in authors | {entry["capability"] for entry in left})}


def keep_for_checks(record, names, plan):
    """``record`` with the capabilities ``names`` that it left out kept instead, as what stays needs
    them (needed_by_kept, with the cause they were left out for): what a capture after the settle
    measured (a check that stays fails on the original without them: job_tools.freeze's capture),
    where decide could only read. ``plan``: the job's plan now (the one that leaves them out).

    Each is kept as decide keeps a capability: the files that join ``carry`` are those of it that no
    capability an author writes also owns, and the others are named under ``shared`` and stay that
    capability's (an entry with ``shared`` is not declared in the manifest, whose validation takes
    a declared capability to be kept whole: apply). Before, the entry held the files the capability
    alone had owned and no ``shared``, so a capability that shares a file with written code was
    declared, the manifest was refused, and every later plan of the job raised: the job could
    neither go on nor be resumed. A capability every file of which is shared, or whose files would
    pass the bound of the list of kept files, stays an author's (``left``, as in decide).
    ``kept_for_checks`` names them from then on. Returns the new record; ``record`` is not changed."""
    from . import capabilities
    moved = [entry for entry in record["dropped"] if entry["capability"] in set(names)]
    if not moved:
        return record
    files = {node["id"]: set(node.get("files") or ()) for node in plan["capabilities"]}
    # What authors write: the files of the selected capabilities that are kept neither whole (by the manifest)
    # nor by this record, and that the record does not leave out (whichever plan of the job this is).
    authors = (set(plan["selection"]["kept"]) - capabilities.wholly_carried(plan)
               - {entry["capability"] for entry in (*record["carried"], *record["dropped"])})
    written = set().union(*(files.get(name, set()) for name in authors)) if authors else set()
    listed = (set(capabilities.carried_paths(plan)) | set((plan.get("manifest") or {}).get("carry") or ())
              | {path for entry in record["carried"] for path in entry["files"]})
    carried, left = list(record["carried"]), list(record.get("left") or ())
    for entry in moved:
        mine = files.get(entry["capability"]) or set(entry["paths"])
        own, shared = sorted(mine - written), sorted(mine & written)
        if not own or len(listed | set(own)) > capabilities.MAX_CARRIED:
            left.append({"capability": entry["capability"], "why": "carry_limit" if own else "every_file_shared"})
            continue
        listed |= set(own)
        carried.append({"capability": entry["capability"], "reason": capabilities.NEEDED_BY_KEPT, "cause": entry["reason"],
                        "group": capabilities.reason_group(capabilities.NEEDED_BY_KEPT, entry["reason"]),
                        "files": own, **({"shared": shared} if shared else {})})
    gone = {entry["capability"] for entry in moved}
    return {**record, "carried": sorted(carried, key=lambda entry: entry["capability"]),
            "dropped": [entry for entry in record["dropped"] if entry["capability"] not in gone],
            **({"left": sorted(left, key=lambda entry: entry["capability"])} if left else {}),
            "kept_for_checks": sorted({*(record.get("kept_for_checks") or ()), *gone})}


def read(job_dir):
    """The job's record of what it kept and left out (RECORD), or None: a job that settled nothing."""
    from .records import read_json
    try:
        record = read_json(Path(job_dir) / RECORD)
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and isinstance(record.get("carried"), list) \
        and isinstance(record.get("dropped"), list) else None


def apply(record, manifest, excluded):
    """``manifest`` and ``excluded`` (a selection's) with what ``record`` settled: the kept files
    under ``carry``, the wholly kept capabilities declared under ``carried_capabilities`` with their
    reason (and NOTE, by which a delivery tells them from what a host declared; one that shares a
    file with a capability an author writes cannot be declared and is the record's alone), and the
    capabilities that were left out among the excluded. Returns (manifest, excluded); the arguments
    are not changed."""
    if not record:
        return manifest, excluded
    manifest = copy.deepcopy(manifest)
    files = sorted({path for entry in record["carried"] for path in entry["files"]})
    if files:
        manifest["carry"] = sorted({*(manifest.get("carry") or ()), *files})
        # Why the job keeps each of these files, file by file (the manifest's carry_reasons, with the cause of
        # what stays only because kept code needs it): a capability that shares a file with written code is not
        # declared below, and its kept files then read as "a path the owner named" for a job's own decision.
        why, causes = dict(manifest.get("carry_reasons") or {}), dict(manifest.get("carry_causes") or {})
        for entry in record["carried"]:
            for path in entry["files"]:
                if path not in why:
                    why[path] = entry["reason"]
                    causes.update({path: entry["cause"]} if "cause" in entry else {})
        manifest["carry_reasons"] = why
        if causes:
            manifest["carry_causes"] = causes
        declared = {entry["capability"] for entry in manifest.get("carried_capabilities") or ()}
        manifest["carried_capabilities"] = [
            *(manifest.get("carried_capabilities") or ()),
            *({"capability": entry["capability"], "reason": entry["reason"], "note": NOTE,
               **({"cause": entry["cause"]} if "cause" in entry else {})}
              for entry in record["carried"] if not entry.get("shared") and entry["capability"] not in declared)]
    return manifest, sorted({*excluded, *(entry["capability"] for entry in record["dropped"])})


def applied(config, manifest, excluded):
    """apply, with the record of the job ``config`` (none before the job has a directory)."""
    return apply(read(config["job_dir"]) if config.get("job_dir") else None, manifest, excluded)


def kept_whole(plan):
    """The selected capabilities of ``plan`` that the job itself keeps whole as the original's because
    nothing verifies them here: the entries of the manifest's ``carried_capabilities`` that apply
    wrote (they carry NOTE; a capability kept in part is not declared and is none of these) AND
    that are wholly carried (capabilities.wholly_carried: every file of it that holds anything is
    under what the plan carries). No author writes such a capability and no test is designed for it,
    so no check can come to cover it in this job: it is no selected leaf that still needs a check
    (the readiness audit lists it as exempted, as the leaf coverage keeps a strict policy from
    stopping for it). Empty for every plan a job made before it settled anything, and for every
    plan of a job that settled nothing. A capability its host declared carried is none, whatever
    its reason: that one was there to be reviewed, and its owner exempts it or gives it a check."""
    from . import capabilities
    manifest, selection = plan.get("manifest") or {}, plan.get("selection") or {}
    declared = {entry["capability"] for entry in manifest.get("carried_capabilities") or ()
                if isinstance(entry, dict) and entry.get("note") == NOTE}
    if not declared:
        return set()
    kept = set(selection["kept"]) if "kept" in selection else declared
    return declared & kept & capabilities.wholly_carried(plan)
