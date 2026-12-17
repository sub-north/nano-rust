# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assign existing tests to leaves: provenance, static mapping evidence and suggestions.

Read-only: file reads, Git blob ids and ``ast``; target code is never imported. The
leaf knockouts in leaf_test_validity supply the dynamic evidence.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
from pathlib import Path

from .check_scope import _imports, _modules, _nodes, _read, node_source
from .repository import DESIGNED_DIRECTORY, is_skipped_dir, run_git  # (the directory's name: see below)

BROAD_MAPPING = 3  # declared leaves beyond which a check no longer points at one behavior
DESIGNED_TESTS = "tests/nanolize_contracts/"  # where test design writes its files (leaf_test_design._directory)
# The name of that directory by itself. Where the project's own configuration of its test runner collects no
# file under DESIGNED_TESTS, a design puts a leaf's files into a directory of this name beside the project's
# own tests (leaf_test_design.places): a designed file is then known by this part of its path (designed_place).
# (DESIGNED_DIRECTORY, "nanolize_contracts": repository's, which reads a benchmark file of an ES module by it.)
# A performance file of a job with performance acceptance on (leaf_test_design: a benchmark file or a count
# file, directly in a leaf's directory of that tree). A benchmark file is no check of the manifest, and a
# count file is the test file of a count check alone (capabilities.count_checks), which is no retained check:
# no retained check owns a file of either kind.
PERFORMANCE_FILE = re.compile(re.escape(DESIGNED_TESTS) + r"[a-z0-9_]+/(?:bench|count)_[a-z0-9_]+\.py")


def performance_file(path):
    """Whether ``path`` is a performance file a design added: PERFORMANCE_FILE, or a benchmark file of a
    compiled language directly in a leaf's directory there, by the name the table of languages gives one
    (bench_<name>.cpp, bench_<name>.rs, bench_<name>.go), or a benchmark file of an ES module directly in
    a leaf's directory wherever the leaf's designed files stand (repository.designed_benchmark: there, or
    in a directory of that name beside the project's own tests, for a project whose test runner collects
    no file under DESIGNED_TESTS)."""
    if PERFORMANCE_FILE.fullmatch(path):
        return True
    from . import languages
    from .repository import designed_benchmark
    if isinstance(path, str) and designed_benchmark(path):
        return True
    inside = path[len(DESIGNED_TESTS):] if isinstance(path, str) and path.startswith(DESIGNED_TESTS) else ""
    leaf, _, name = inside.partition("/")
    return bool(re.fullmatch(r"[a-z0-9_]+", leaf)) and bool(name) and "/" not in name \
        and (languages.designed(name) or (None, None))[1] == "benchmark" and not name.endswith(".py")
MAX_LISTED = 50


def static_evidence(root, plan, checks, policy, leaves):
    """Per retained check: provenance, imported leaves and mapping warnings; plus issues.

    A test file that test design added, or that a conversion wrote from an original test file
    (see _designed), belongs to its own contract check alone:
    an original check that names the directory it lies in (``inputs: ["tests"]``, ``pytest
    tests``) neither loses its proven role for it nor is mapped to the leaves it imports. A
    check that names the file itself (_names) has it like any other file it names.
    A performance file that the design of a job with performance acceptance on added
    (performance_file) is nanolize's own too and belongs to none of the retained checks (a
    benchmark file to no check of the manifest, a count file to its count check, which is not
    assessed here): it is left out of
    every check that only names its directory. (Before, it was a new file of each such check,
    so the first accepted benchmark took the proven role from every original check that names
    the test directory, and their leaves were listed without a valid test.)

    Only test-side files are a check's: a production module it freezes as input is neither its
    import nor its origin. A test module its command runs by name (rewrite.run_test_modules) is
    test-side for that check, though it is production source by its name, as conversion read it
    as that check's test file. To every other check it stays a module of the project: its private
    names are private structure, and a test file that imports it does not bring it along.

    Provenance covers every file a check names, its inputs included, and the conftest.py files
    above them. What a check of a graph-contract manifest imports, and whether it is coupled to
    private structure, is read from the test files it runs (_run), the files its conversion read:
    a directory it only declares as input holds other checks' test files too, and what those use is
    not this check's. Coupling in a file it shares with other tests (a conftest.py or a package's
    __init__.py above a file it runs) is kept apart (inherited_structure_coupling) and does not
    make the check an invalid test: conversion keeps such a check and states the names.

    For such a manifest the coupling is judged by one definition with its conversion
    (graph_contract.private_structure), by form: a form a reading is certain of (the check imports a
    private name, or reads a private attribute off what it imported) is structure_coupled_test, which
    keeps the check from counting as a leaf's test; a form a reading only infers (an instance's
    private attribute, one read through a class the test file derives from a class of the
    project, a name in a string, an attribute it replaces) that the contract does not
    state is inferred_structure_coupling, a warning that leaves the check valid. A manifest
    converted before conversion stated such names, or one whose owner declared the contract, has
    them unstated, and is not held to a guess.
    """
    root, leafset = Path(root), set(leaves)
    kept = set(plan["selection"]["kept"])
    owners, sourced = {}, set()
    for node in plan["capabilities"]:
        for name in node["files"] if node["id"] in kept else ():
            owners.setdefault(name, set()).add(node["id"])
            sourced.add(node["id"])
    modules = _modules(root, plan)
    # The test modules each check runs by name: that check's test files, and to every other check
    # modules of the project like any production source.
    from .rewrite import run_test_modules
    every = _python_files(root) | set(plan["inventory"])
    retained = plan["checks"]["retained"]
    run = dict(zip((check["name"] for check in retained),
                   run_test_modules(root, [checks[check["name"]] for check in retained], plan["inventory"], every)))
    # A graph-contract manifest is audited by the definition its conversion left checks out by.
    from .graph_contract import (class_members, classes, enabled, module_evidence, module_names, names, package_of,
                                 private_structure, test_modules, test_side_aliases)
    external = names(plan["manifest"]) if enabled(plan.get("manifest")) else None
    known = classes(plan["manifest"]) if external is not None else None
    bound = side = members = None
    if external is not None:  # what a dotted string has to spell, which names are the tests' own, what a class binds
        evidence, sources = module_evidence(external), {}
        bound = module_names(root, set(plan["inventory"]), evidence, sources)
        side = test_modules(every, plan["inventory"], evidence)
        members = class_members(sources)

    def text(name):
        """The text of a test-side file of the repository, or None."""
        try:
            return _read(root, name) if name not in plan["inventory"] and (root / name).is_file() else None
        except (OSError, UnicodeError, ValueError):
            return None

    def package(name):
        """The package a file's relative imports start from, as conversion reads them (package_of)."""
        return package_of(name, every, evidence)

    def coupled(trees):
        """{name: the form it was found in} over ``trees`` ({file: its parsed source}); a certain
        form wins. A manifest that declares no contract knows one form. A name that a file takes
        from a test-side module which binds it to a name of the project is followed as the
        conversion follows it (test_side_aliases)."""
        from .graph_contract import DEFINITE
        found = {}
        for source, tree in trees.items():
            names = (dict.fromkeys(_private_references(tree, modules), "attribute") if external is None
                     else private_structure(tree, modules, external, known, bound, side, aliases=test_side_aliases(
                         source, tree, text, {module.split(".")[0] for module in modules}, packages=package),
                         members=members, package=package(source)))
            found.update({name: form for name, form in names.items() if found.get(name) not in DEFINITE})
        return found
    ref = policy["provenance_ref"]
    try:
        blobs = _blobs(root, ref)
    except ValueError:
        blobs = None
    info, issues, cache = {}, [], {"production": plan["inventory"]}
    added = {path: owner for path, owner in _designed(plan).items() if blobs is None or path not in blobs}

    def having(path, name):
        """The checks that have the file ``path`` among their own when they only name its directory:
        the contract checks of a file nanolize added, none for a performance file it added, and
        the asking check ``name`` for any other file."""
        if path in added:
            return added[path]
        if performance_file(path) and (blobs is None or path not in blobs):
            return ()
        return (name,)
    for check in retained:
        name, declared = check["name"], set(check["capabilities"]) & kept
        try:  # Only test-side files: production modules a check freezes as inputs are neither its imports nor its origin.
            files = {path for path in _referenced(root, check, checks[name], blobs)
                     if (path not in plan["inventory"] or path in run[name])
                     and (name in having(path, name) or _names(check, checks[name], path))}
        except (OSError, ValueError):
            files = set()
        named = sorted(path for path in files if path.endswith(".py") and (root / path).is_file())
        # Shared conftest.py files can change what a test asserts, so provenance covers them too,
        # including one deleted since provenance_ref.
        conftests = {(parent / "conftest.py").as_posix() for source in named for parent in Path(source).parents}
        conftests = {path for path in conftests - set(named) if (root / path).is_file() or path in (blobs or ())}
        if external is None:
            sources, above = named, conftests
        else:  # the files it runs, and apart from them the files they share with other tests
            # What was read is kept for the next check, except where this check's own modules run by
            # name are among the test-side files: they are test-side for it alone.
            sources, above = _run(root, checks[name], named, lambda path, name=name, check=check: (
                name in added.get(path, {name}) or _names(check, checks[name], path)),
                {"production": set(plan["inventory"]) - set(run[name])} if run[name] else cache)
            above = set(above) | (conftests - set(sources))
        try:
            trees = {source: ast.parse(_read(root, source)) for source in sources}
            imported = [set().union(*(owners.get(path, set()) for path in modules.get(item["module"], ()))) & kept
                        for source, tree in trees.items() for item in _imports(tree, source)]
            shared = {source: ast.parse(_read(root, source)) for source in above if (root / source).is_file()}
        except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError):
            trees, imported, shared = {}, [], {}
        # The test files of a check that are TypeScript or JavaScript import by specifier: the import table
        # reads them (es_imports), as the scope audit of a check does. Before, only Python files were read, and
        # every check of a Node test runner was told that no test source imports its leaves' modules.
        from . import es_imports
        imported = imported + [set().union(*(owners.get(path, set()) for path in named)) & kept
                               for named in es_imports.imported_files(root, plan["inventory"], files)]
        static = set().union(*imported) & leafset
        from .graph_contract import DEFINITE
        found = coupled(trees)
        own = sorted(symbol for symbol, form in found.items() if form in DEFINITE)
        inferred = sorted(symbol for symbol, form in found.items() if form not in DEFINITE)
        inherited = sorted(coupled(shared))
        item = info[name] = {"static_capabilities": sorted(static),
                             **_provenance(root, checks[name], check, files | conftests, blobs, ref)}
        if own or inferred or inherited:
            item["structure_symbols"] = (own + inferred + inherited)[:MAX_LISTED]
        findings = {
            "parent_mapping": (declared - leafset, "Checks mapped to a parent are not leaf evidence."),
            "mapping_without_static_evidence": ((declared & leafset & sourced) - static,
                                                "No test source imports these leaves' modules."),
            "mapping_omits_imported_capability": (
                {next(iter(caps)) for caps in imported if len(caps) == 1} & leafset - declared,
                "Test sources import modules owned only by these undeclared leaves."),
            "broad_check_mapping": (declared if len(declared) > BROAD_MAPPING else set(),
                                    "One check declares more than %d leaves." % BROAD_MAPPING),
            "structure_coupled_test": (declared if own else set(),
                                       "Test sources use private target names or assign target attributes."),
            "inferred_structure_coupling": (declared if inferred else set(),
                                            "Test sources seem to reach private target names the contract does not "
                                            "state: off an instance they made, through a class they derive from a "
                                            "target class, by a name in a string, or by replacing an attribute."),
            "inherited_structure_coupling": (declared if inherited else set(),
                                             "A shared conftest.py uses private target names or assigns target attributes."),
            "check_role_mismatch": (declared if item.get("role_mismatch") else set(),
                                    "The original role lacks byte-identical files at provenance_ref, or runs inline program text."),
        }
        item["mapping_warnings"] = sorted(code for code, (capabilities, _) in findings.items() if capabilities)
        issues.extend({"code": code, "check": name, "capabilities": sorted(capabilities), "detail": detail}
                      for code, (capabilities, detail) in findings.items() if capabilities)
    return info, issues


def _python_files(root):
    """The repository-relative names of the Python files under ``root``, outside the directories no
    inspection enters."""
    found = set()
    for directory, dirs, names in os.walk(root):
        dirs[:] = [part for part in dirs if not is_skipped_dir(part)]
        found.update((Path(directory) / name).relative_to(root).as_posix() for name in names if name.endswith(".py"))
    return found


def suggestions(plan, info, matrix):
    """Which leaves each check (and, with case reports, each case) actually depends on."""
    result, issues = {}, []
    for check in plan["checks"]["retained"]:
        pairs = matrix[check["name"]]
        broken = sorted(leaf for leaf, item in pairs.items() if item.get("kill_kind") == "behavior")
        cases = {}
        for leaf in broken:
            for case in pairs[leaf].get("failed_cases", []):
                cases.setdefault(case, []).append(leaf)
        result[check["name"]] = {"declared": sorted(check["capabilities"]),
                                 "imported": info[check["name"]]["static_capabilities"], "broken_by": broken,
                                 **({"cases": cases} if cases else {})}
        issues.extend({"code": "undeclared_dependency", "check": check["name"], "capabilities": [leaf],
                       "detail": "Knocking out this undeclared leaf broke the check's behavior."}
                      for leaf in broken if leaf not in check["capabilities"])
    return result, issues


def designed_place(path):
    """Where the designed tests stand that the file at ``path`` is one of: the path up to and with its
    first directory named DESIGNED_DIRECTORY (``tests/nanolize_contracts/``, or
    ``src/domain/nanolize_contracts/`` for a project whose test runner collects no file of the
    first), or None for a path below no such directory."""
    parts = path.split("/")[:-1]
    return "/".join(parts[:parts.index(DESIGNED_DIRECTORY) + 1]) + "/" if DESIGNED_DIRECTORY in parts else None


def designed_files(plan):
    """The designed test files ``plan`` holds, as sealed with it: the test files of its manifest's
    contract checks that stand below a directory named DESIGNED_DIRECTORY (designed_place). A file
    is one by its check, never by its path alone: a file of that directory that no contract check
    names as its test is like any other file (an author's, or the original's own in a repository
    that has a directory of the name)."""
    found = set()
    for check in plan.get("manifest", {}).get("checks", []):
        for node in check.get("test_nodes", []) if check.get("role") == "contract" else []:
            path = node.split("::", 1)[0] if isinstance(node, str) else ""
            if designed_place(path) is not None:
                found.add(path)
    return found


def designed_places(plan):
    """The directories in which the designed test files of ``plan`` stand (designed_files), sorted:
    ``tests/nanolize_contracts/`` and, for a project whose test runner collects no file there,
    the directories of that name beside its own tests that a design took. Each is the verifier's
    whole: a design takes no directory that holds anything else (leaf_test_design.places), and no
    candidate holds an author's file below one (rewrite.integrate)."""
    return sorted({designed_place(path) for path in designed_files(plan)})


def _designed(plan):
    """Test file -> the contract checks that name it as their test, for the files nanolize added:
    those test design wrote, in nanolize's own tree (DESIGNED_TESTS, or the directory of that name
    a design took beside the project's own tests: designed_place), and those a conversion
    wrote beside an original test file (recovered_tests: the tests of a left-out check that use
    the contract alone), each the test file of a contract check of the manifest, as the design
    and the conversion record their files. Any other file there is like any other file;
    static_evidence leaves out of the others' files only those the provenance commit lacks."""
    from .recovered_tests import is_recovered

    found = {}
    for check in plan.get("manifest", {}).get("checks", []):
        for node in check.get("test_nodes", []) if check.get("role") == "contract" else []:
            path = node.split("::", 1)[0] if isinstance(node, str) else ""
            if path.startswith(DESIGNED_TESTS) or designed_place(path) is not None or is_recovered(path):
                found.setdefault(path, set()).add(check["name"])
    return found


class _TestSide(dict):
    """The repository's test-side Python sources, each read when first asked for: {path: text}. Not
    the production files of the plan (``production``), nothing outside ``root``, no unreadable file."""

    def __init__(self, root, production):
        super().__init__()
        self.root, self.production = root, production

    def __contains__(self, name):
        if not dict.__contains__(self, name):
            text = None
            if name.endswith(".py") and name not in self.production:
                try:
                    text = _read(self.root, name)
                except (OSError, UnicodeError, ValueError):
                    text = None
            dict.__setitem__(self, name, text)
        return dict.__getitem__(self, name) is not None

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        return dict.__getitem__(self, name)


def _run(root, executable, sources, mine, cache):
    """(the test files a check runs, the files they share with other tests), as its conversion read
    them (graph_contract._reached). Its own: the files and directories its pytest command names of
    ``sources`` (the check's readable test-side Python files, its inputs included) and the test
    modules they import, wherever in the repository those are (followed in turn). Shared: every
    conftest.py and package __init__.py above them, and what these import. ``mine`` says which of
    them may be this check's (not a designed test of another). ``cache`` keeps what was read, for
    the next check.

    All of ``sources`` whenever what runs is not known from the command: a program that is not pytest
    (a runner that picks its tests itself, even one that lies among the tests), and pytest given no
    file or directory of the check's (its configuration, -k or --pyargs choose then). A conftest.py
    among them is shared all the same. Test nodes declare what a check is about and do not narrow
    what is read; neither does the value of an option (--ignore X, --deselect X, --cov X)."""
    from .graph_contract import _reached
    from .verification import pytest_program, pytest_targets

    argv, root = executable["argv"], root.resolve()
    everything = ([path for path in sources if Path(path).name != "conftest.py"],
                  [path for path in sources if Path(path).name == "conftest.py"])
    program = pytest_program(argv)
    if program is None:
        return everything
    targets = set()
    for argument in pytest_targets(argv, program):
        path = Path(argument.split("::", 1)[0])
        try:
            path = (path if path.is_absolute() else root / path).resolve()
            if not path.is_relative_to(root) or not path.exists():
                continue  # a module name, an expression: nothing of this repository's files
        except (OSError, ValueError):
            continue
        targets.add(path.relative_to(root).as_posix())
    if "." in targets:
        return everything
    named = {path for path in sources if any(path == target or path.startswith(target + "/") for target in targets)}
    if not named:
        return everything
    tests, links = cache.setdefault("tests", _TestSide(root, cache["production"])), cache.setdefault("links", {})
    shared = set()
    reached = [path for path in _reached(sorted(named), tests, links, shared) if path in named or mine(path)]
    return sorted(set(reached) - shared), sorted(set(reached) & shared)


def _names(check, executable, path):
    """Whether a check names the file ``path`` itself, among its test_nodes, inputs or arguments:
    not only through a directory that holds it."""
    values = [*check.get("test_nodes", []), *executable.get("inputs", []), *executable["argv"][1:]]
    return any(value.split("=", 1)[-1].split("::", 1)[0] == path for value in values if isinstance(value, str))


def _referenced(root, check, executable, blobs):
    """Repository files a check names (inputs, test nodes, path arguments), directories expanded.

    A directory also covers the files the provenance tree (``blobs``) has in it that are gone now.
    """
    names = set(executable.get("inputs", [])) | {node_source(node) for node in _nodes(check, root)}
    for argument in executable["argv"][1:]:
        value = (argument.split("=", 1)[1] if argument.startswith("-") and "=" in argument else argument)
        path = Path(value.split("::", 1)[0])
        path = path if path.is_absolute() else root / path
        try:
            if path.is_relative_to(root) and path.exists():
                names.add(path.relative_to(root).as_posix())
        except (OSError, ValueError):
            continue  # program text, not a path
    files = set()
    for name in names:
        if not (root / name).is_dir():
            files.add(name)
            continue
        for directory, dirs, found in os.walk(root / name):
            dirs[:] = [part for part in dirs if not is_skipped_dir(part)]
            # A link to a directory is a file of the commit, by its text: one pointed elsewhere since changed.
            found = found + [part for part in dirs if (Path(directory) / part).is_symlink()]
            files.update((Path(directory) / item).relative_to(root).as_posix() for item in found)
        prefix = "" if name == "." else name.rstrip("/") + "/"
        files.update(path for path in blobs or () if path.startswith(prefix) and not os.path.lexists(root / path))
    return files


def _provenance(root, executable, check, files, blobs, ref):
    role = check.get("role", "original")
    if ref is None or role != "original":
        return {"provenance": role if ref is not None else "unknown"}
    reasons = ["inline_program"] if _inline(executable) else []
    if blobs is None:
        reasons.append("provenance_ref_unavailable")
    # A file missing on either side is a change, never a match.
    changed = [] if blobs is None else sorted(name for name in files if blobs.get(name) is None
                                              or blobs[name] != _blob(root / name, ref))
    reasons += (["referenced_files_changed"] if changed else []) + ([] if files else ["no_referenced_files"])
    return {"provenance": "unknown" if reasons else "original_verified", "role_mismatch": bool(reasons),
            **({"provenance_reasons": reasons, "changed_files": changed[:MAX_LISTED]} if reasons else {})}


def _blobs(root, ref):
    """Path in ``root`` -> blob id at the provenance commit."""
    if ref is None:
        return None
    result = run_git(root, "ls-tree", "-r", "-z", ref + "^{commit}", timeout=120)
    if result.returncode:
        raise ValueError("provenance_ref is not a commit of this repository")
    return {path.decode(): meta.split()[2].decode()
            for meta, path in (entry.split(b"\t", 1) for entry in result.stdout.split(b"\0") if entry)}


def _blob(path, ref):
    """The Git blob id of a working file, in the object format of ``ref``; a link's is that of its text."""
    try:
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
    except OSError:
        return None
    return hashlib.new("sha1" if len(ref) == 40 else "sha256", b"blob %d\0" % len(data) + data).hexdigest()


def _inline(check):
    """A program given as text (python -c, node -e, stdin) is not an upstream test file."""
    if "stdin" in check:
        return True
    argv, values = check["argv"], False
    if Path(argv[0]).name in {"pytest", "py.test"}:
        return False
    for argument in argv[1:]:
        if values:
            values = False
        elif argument in {"-W", "-X"}:
            values = True
        elif argument in {"-c", "-e", "--eval"} or argument.startswith("--eval=") or re.fullmatch(r"-[A-Za-z]*c", argument):
            return True
        elif argument == "-m" or not argument.startswith("-"):
            return False  # a module or script: later arguments are its own
    return False


def _private_references(tree, modules):
    """Private target names a test imports or reads, and target attributes it assigns."""
    def target(name):
        return any(name == module or name.startswith(module + ".") for module in modules)

    def private(parts):
        return any(part.startswith("_") and not (part.startswith("__") and part.endswith("__")) for part in parts)

    aliases, found = {}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if target(alias.name):
                    aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
                    if private(alias.name.split(".")):
                        found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module and target(node.module):
            for alias in node.names:
                aliases[alias.asname or alias.name] = node.module + "." + alias.name
                if private((node.module + "." + alias.name).split(".")):
                    found.add(node.module + "." + alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            parts, base = [], node
            while isinstance(base, ast.Attribute):
                parts.insert(0, base.attr)
                base = base.value
            if isinstance(base, ast.Name) and base.id in aliases and (
                    private(parts) or isinstance(node.ctx, (ast.Store, ast.Del))):
                found.add(aliases[base.id] + "." + ".".join(parts))
    return found
