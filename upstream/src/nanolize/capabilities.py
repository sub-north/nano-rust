# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capability contracts and explicit, dependency-aware rewrite scopes.

The host agent identifies meaningful capabilities. This module validates that
mapping, measures the repository without importing it, and computes the
selected scope and its token budget. A plan never deletes files or executes its
check commands.
"""

from __future__ import annotations

import math
import os
import re
import tomllib
from collections import Counter
from pathlib import Path

from . import dependencies, graph_contract, performance_commands
from .analysis import coverage_limitations
from .records import digest
from .repository import (MAX_FILES, SELECTABLE, SOURCE_SUFFIXES, blocking, classify, collect_snapshot, may_be_production,
                         note_lines, recovered_test, test_by_prefix_alone)
from .verification import LAUNCHER_CONFIG_NAMES, _checks

MAX_CAPABILITIES = 500
MAX_CHECKS = 1000
MAX_FEATURES_PER_CAPABILITY = 100
MAX_FEATURES = 5000
# Planning metadata of a check; the verifier runs the rest. features and knowledge_ids name the
# features and the knowledge records of its capabilities that a check covers. pinned (true, on a contract check with
# its test file) marks a designed test that was kept without knockout evidence: it runs and has to
# pass like any retained check, and is no coverage of its capabilities (pinned_checks). count (true, on a
# contract check with its test file) marks a count file of a job with performance acceptance on
# (performance.py): it runs with the behavior checks and is none of them (count_checks).
CHECK_META = {"capabilities", "role", "test_nodes", "adapts", "features", "knowledge_ids", "pinned", "count"}
COUNT = "count"  # the scope of a count check of a selected leaf in a plan's ``checks`` (classify_checks)


def pinned_checks(checks):
    """The names of the ``checks`` (manifest checks) the test design kept as pinned: frozen
    behavior checks that no knockout showed to depend on their leaf. Whatever asks whether a
    capability has a check of its own leaves them out, so that such a leaf stays unverified."""
    return {check["name"] for check in checks if isinstance(check, dict) and check.get("pinned") is True}


def count_checks(checks):
    """The names of the ``checks`` (manifest checks) that are count files: what a comparison runs
    with the behavior checks and judges apart, as the performance criteria they are. A check so
    marked is no behavior check anywhere: it covers no capability, no author is told it as an
    obligation, and its failure is the performance gap, never a failed comparison."""
    return {check["name"] for check in checks if isinstance(check, dict) and check.get("count") is True}


def _test_file(path, snapshot):
    """repository.classify's test files, except that a nested production module such as
    test_time_augmentation.py is not a unit test merely because of its name: it must import
    pytest or unittest. Root test scripts stay tests. A file that is no test by its name is one
    where the snapshot found that the project's own pytest configuration collects it
    (repository.collected_as_test). A file a conversion wrote for the tests it recovered is a
    test wherever it lies (repository.recovered_test)."""
    p = Path(path)
    if recovered_test(path):
        return True
    if classify(path) != "test":
        return snapshot.get("files", {}).get(path, {}).get("kind") == "test"
    if test_by_prefix_alone(path):
        imports = snapshot.get("analysis", {}).get(path, {}).get("imports", [])
        return any(item["module"].split(".")[0] in {"pytest", "unittest"} for item in imports)
    return classify(path) == "test"


def _source_inventory(snapshot):
    """Production source: source files that are neither tests nor launcher configuration, nor
    files that other tools run or obey (rewrite.acted_on: a script under .devcontainer, an agent's
    hook). No candidate holds an author's file at such a path, so no capability owns one and no
    author is asked to write it; tool_files lists them."""
    from .repository import is_source
    from .rewrite import acted_on
    from .verification import declared_ecosystems, verifier_file
    # Nor the test-runner and build configuration of an ecosystem the tree declares, where it is source by
    # its suffix (a vitest.config.ts, a babel.config.js): it is the verifier's, as a noxfile.py is.
    declared = declared_ecosystems(snapshot["files"])
    return {
        name: {"lines": entry["lines"], "sha256": entry["sha256"]}
        for name, entry in snapshot["files"].items()
        if is_source(name, entry) and not _test_file(name, snapshot)
        and Path(name).name not in LAUNCHER_CONFIG_NAMES and not acted_on(name)
        and not verifier_file(name, declared)
    }


def tool_files(snapshot):
    """The files of the snapshot that other tools run or obey (rewrite.acted_on) and that are no
    tests, sorted: what the original has and no candidate holds, unless a check freezes the file
    as its input or the manifest carries it. A test is none of them wherever it lies: the seal of
    a contract freezes every file the snapshot takes for a test (its ``kind``), also one whose
    name alone says so. None is production source to map (_source_inventory); the ones that are
    source by their suffix are no part of the measured size either (code_size)."""
    from .rewrite import acted_on
    return sorted(name for name, entry in snapshot["files"].items()
                  if acted_on(name) and entry.get("kind") != "test" and not _test_file(name, snapshot))


def unowned_path(whose, selector, files=()):
    """The refusal of ``selector``, a path that names no production source: a capability's in a
    manifest (``whose`` "Capability").

    Told apart where the reason is the rule for the files that other tools run or obey
    (rewrite.acted_on, which _source_inventory leaves out): the path is such a file or a
    directory of them, or the only files below it that would be source are (``files``: the
    repository's files, where the caller has them). The file exists, and a manifest written
    before that rule may name it."""
    from .rewrite import acted_on
    if acted_on(selector) or acted_on(selector + "/file") or any(
            acted_on(name) and Path(name).suffix.lower() in SOURCE_SUFFIXES
            and (selector == "." or name == selector or name.startswith(selector + "/")) for name in files):
        return ValueError(
            whose + " path names files that other tools run or obey, which no candidate holds and no capability "
            "owns: " + selector + "; leave it out of the paths, and name a file every candidate has to hold "
            "under carry")
    return ValueError(whose + " path matches no production source: " + selector)


def source_inventory(path):
    """Return bounded physical source counts, excluding tests, launcher configuration and local state."""
    return _source_inventory(collect_snapshot(path))


def _static_evidence(snapshot, inventory, entrypoints):
    """Resolve only filesystem-visible Python imports; never import the project."""
    analysis = snapshot["analysis"]
    packages = {Path(name).parent for name in analysis if Path(name).name == "__init__.py"}
    modules = {}
    path_modules = {}
    for name in analysis:
        # A file is named by its path without a leading src/ and, in a package, also below its
        # topmost __init__.py package (python/foo/ layouts; namespace packages keep the path name).
        path, root = Path(name).with_suffix("").parts, Path(name).parent
        while root in packages and root.parts:
            root = root.parent
        for parts in (path[path[0] == "src":], path[len(root.parts):] if root != Path(name).parent else ()):
            module = ".".join(parts[:-1] if parts[-1:] == ("__init__",) else parts)
            if module and name not in modules.setdefault(module, []):
                modules[module].append(name)
                path_modules.setdefault(name, module)
    local_roots = {name.split(".")[0] for name in modules}
    scripts = set()
    if "pyproject.toml" in snapshot["files"]:
        try:
            declared = tomllib.loads((Path(snapshot["root"]) / "pyproject.toml").read_text("utf-8"))["project"]["scripts"]
            scripts = {path for target in declared.values() for path in modules.get(target.split(":")[0].strip(), [])}
        except (OSError, ValueError, LookupError, AttributeError, TypeError):
            pass  # no readable [project.scripts] table
    symbols, imports, registrations, risks, candidates = [], [], [], [], []
    for name, facts in analysis.items():
        if name not in inventory:
            continue
        symbols.extend({"path": name, **item} for item in facts.get("symbols", []))
        registrations.extend({"path": name, **item} for item in facts.get("registrations", []))
        if facts.get("has_main_guard") or name in scripts:
            candidates.append({"path": name, "reason": "Python __main__ guard" if facts.get("has_main_guard")
                               else "pyproject.toml [project.scripts]"})
        for item in facts.get("imports", []):
            module, level = item["module"], item["level"]
            resolved = module
            if level:
                package = path_modules.get(name, "").split(".")
                if Path(name).stem != "__init__":
                    package = package[:-1]
                if level > len(package):
                    resolved = ""
                else:
                    resolved = ".".join(package[:len(package) - level + 1] +
                                        ([module] if module else []))
            targets = set(modules.get(resolved, []))
            unresolved = []
            for symbol in item.get("names", []):
                child = resolved + "." + symbol if resolved else symbol
                if child in modules:
                    targets.update(modules[child])
                elif not module and level and symbol != "*":
                    unresolved.append(symbol)
            local = bool(level or resolved.split(".")[0] in local_roots)
            record = {"path": name, **item, "resolved_module": resolved,
                      "local_targets": sorted(targets), "local": local}
            imports.append(record)
            if local and (not targets or unresolved):
                risks.append({**record, "kind": "unresolved_local_import",
                              "unresolved_names": unresolved,
                              "review_required": True,
                              "reason": "No static module target, or an imported name may be a "
                                        "missing submodule. Re-exports, namespace packages, native "
                                        "extensions and dynamic registration require review."})
    selected = []
    for entry in _strings([] if entrypoints is None else entrypoints, "entrypoints"):
        clean = _selector(Path(snapshot["root"]), entry)
        if clean not in inventory or not clean.endswith(".py"):
            raise ValueError("Selected entrypoints must be inventoried Python source files")
        if clean in selected:
            raise ValueError("Entrypoints cannot contain duplicates after normalization")
        selected.append(clean)
    smoke = []
    for name in selected or [item["path"] for item in candidates[:40]]:
        relative = any(item["level"] for item in analysis.get(name, {}).get("imports", []))
        invocation = ["-m", path_modules[name]] if relative and name in path_modules else [name]
        smoke.append({"path": name, "argv": ["python", "-B", *invocation, "--help"],
                      "authorization_required": True, "executed": False,
                      "reason": "Review this entrypoint and authorize its argv before execution. "
                                "Module invocation may require installing the project. --help "
                                "support is unverified and may have import-time side effects."})
    return {"static_evidence": {"symbols": symbols, "imports": imports,
                                "registrations": registrations},
            "entrypoints": {"selected": selected, "candidates": candidates},
            "smoke_hints": smoke, "import_risks": risks}


def _es_table(snapshot, inventory):
    """The import table of the TypeScript and JavaScript files of ``inventory`` (es_imports.table:
    its rows in the terms of the table above, and the files that may import more than their rows
    say), read from the tree the snapshot was taken of. A specifier names a file among the
    snapshot's files. Only files of a Node package are read (es_imports.package_sources: a package.json
    stands above them): a script that a Python package serves to a browser is none, and nothing
    is read for an inventory without such a file."""
    from . import es_imports
    paths = es_imports.package_sources(inventory, snapshot["files"])
    return es_imports.table(snapshot["root"], snapshot["files"], paths) if paths else {"rows": [], "undecided": {}}


def _evidence(snapshot, inventory, entrypoints):
    """_static_evidence as a discovery gives it, with the TypeScript and JavaScript files of the
    inventory read too (_es_table): their rows stand among ``imports`` after Python's, in their
    own terms (es_imports), and ``import_risks`` names each import of theirs that asks for
    something of the project and finds no file of it, and each file that may import more than
    its rows say. For an inventory without such a file it is _static_evidence itself."""
    found = _static_evidence(snapshot, inventory, entrypoints)
    table = _es_table(snapshot, inventory)
    if not table["rows"] and not table["undecided"]:
        return found
    found["static_evidence"]["imports"] += table["rows"]
    found["import_risks"] += [
        {**row, "kind": "unresolved_local_import", "unresolved_names": [], "review_required": True,
         "reason": "No file of the repository is at this specifier. It may be a file a build makes, or a name "
                   "the project resolves by a configuration that is not read here."}
        for row in table["rows"] if row["local"] and not row["local_targets"]]
    found["import_risks"] += [
        {"path": name, "kind": "may_import_more", "why": why, "review_required": True,
         "reason": "The file may import more than its rows say: it could not be read (unread), was not read to "
                   "its end (incomplete), names a module by an expression (computed), or names something of the "
                   "project by a name that leads to no file here (alias)."}
        for name, why in sorted(table["undecided"].items())]
    return found


def _file_imports(snapshot, inventory):
    """Which files of ``inventory`` each of its files imports: {path: [paths]}, both in sorted order,
    without a file that imports none of them. It is the import table above (static, filesystem-visible
    Python imports; nothing is imported) as a plan carries it (``file_imports``), with the rows of the
    TypeScript and JavaScript files beside Python's (_es_table: an import of types and an
    ``import()`` are rows as an import under ``if TYPE_CHECKING:`` and one in a function are): the
    scopes of a job are cut from the plan alone, and a group too large for one scope is cut in this
    order (scopes.partition)."""
    found = {}
    for row in [*_static_evidence(snapshot, inventory, None)["static_evidence"]["imports"],
                *_es_table(snapshot, inventory)["rows"]]:
        targets = {target for target in row["local_targets"] if target in inventory and target != row["path"]}
        if targets:
            found.setdefault(row["path"], set()).update(targets)
    return {name: sorted(found[name]) for name in sorted(found)}


def _cut(snapshot, inventory, like=None):
    """How a plan made now says its scopes are cut (the plan's ``scopes``, scopes.RULE): the rule's
    number, the limit of a scope (those of ``like``, the ``scopes`` of the plan a job makes this
    one again for: a job's plans keep the rule and the limit of its first, whatever this
    version's are), and ``includes``, which files of ``inventory`` its C and C++
    files include ({path: [paths]} as _file_imports, and left out where there is none). Read
    from the text, line by line (nothing is compiled, so an include that a condition leaves out
    counts too), for the files the languages table calls C or C++, and resolved by the one rule
    there is for an include (understanding.include_target, which a bind and the scope check ask
    about an index's files): a quoted name beside the including file; else, for a name that is no
    standard header's, quoted or in brackets, the one file of the inventory whose path ends with
    it. A name that several directories hold names none, and neither does a standard header's
    name that a project's file elsewhere has too; a bracketed include of a project's header
    counts. So does one of a system header that is no standard one where the project holds
    exactly one file of that name (``<unistd.h>`` beside a ``compat/win32/unistd.h``): it is the
    rule's reading, a bind's too, and here it costs an order between two parts of a group and
    a share of what ``scopes.ways`` counts as blind. A file that cannot be read has no row, and a
    line in a branch the preprocessor leaves out is a row. Kept apart from ``file_imports``,
    which every reader of that table finds as it was. The names are looked up in tables made
    once, so the time grows with the include lines (60,000 files of ten lines each: 2 seconds)."""
    from . import languages
    from .scopes import MAX_TOKENS, RULE
    from .understanding import include_target
    cpp, named, found = languages.get(languages.CPP), include_target(inventory), {}
    root = Path(snapshot["root"])
    for name in inventory:
        if not cpp.owns(name):
            continue
        try:
            text = (root / name).read_text(errors="replace")
        except OSError:
            continue
        hits = {named(name, line) for line in text.splitlines() if "include" in line} - {None, name}
        if hits:
            found[name] = sorted(hits)
    return {"rule": like["rule"] if like else RULE, "max_tokens": like["max_tokens"] if like else MAX_TOKENS,
            **({"includes": {name: found[name] for name in sorted(found)}} if found else {})}


def _require_cut(scopes, inventory):
    """Refuse a plan's ``scopes`` that is not what _cut makes: the number of a rule this version cuts
    by, the limit of a scope, and a table of includes that _require_file_imports takes. Before,
    only the table was held: a plan that stated another rule was cut by this version's, and one
    without a limit could not be cut at all, which the mainline read as a selection of one scope."""
    from .scopes import RULE, unknown_rule
    if not isinstance(scopes, dict) or set(scopes) - {"rule", "max_tokens", "includes"} \
            or type(scopes.get("max_tokens")) is not int or scopes["max_tokens"] < 1:
        raise ValueError("scopes names the rule a plan is cut by, the most tokens a scope holds (a whole number from 1) "
                         "and what its C and C++ files include")
    if type(scopes.get("rule")) is not int or scopes["rule"] != RULE:
        raise ValueError(unknown_rule(scopes.get("rule")))
    _require_file_imports(scopes.get("includes", {}), inventory)


def _require_file_imports(table, inventory):
    """Refuse a plan's ``file_imports`` that is not what _file_imports makes: for files of the
    inventory, the other files of the inventory they import, sorted and each named once."""
    if not isinstance(table, dict) or not all(
            name in inventory and isinstance(targets, list) and targets
            and all(isinstance(target, str) and target in inventory and target != name for target in targets)
            and targets == sorted(set(targets)) for name, targets in table.items()):
        raise ValueError("file_imports names, for files of the inventory, the other files of the inventory they import")


def discover_capabilities(path, entrypoints=None):
    """Give the host agent source evidence; semantic capability mapping is its job."""
    snapshot = collect_snapshot(path)
    inventory = _source_inventory(snapshot)
    groups = Counter()
    for name, entry in inventory.items():
        parts = Path(name).parts
        group = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        groups[group] += entry["lines"]
    documents = []
    # The TypeScript and JavaScript files whose imports the discovery reads (_es_table): the limitations say so.
    from . import es_imports
    read = set(es_imports.package_sources(inventory, snapshot["files"]))
    root = Path(snapshot["root"])
    for name, entry in snapshot["files"].items():
        if len(documents) >= 12:
            break
        if Path(name).name.lower().startswith(("readme", "getting_started", "getting-started")):
            # A file to read: an entry can also be a link to a directory (docs/assets/readme_assets).
            if entry["size"] <= 256 * 1024 and (root / name).is_file():
                documents.append(
                    {"path": name, "excerpt": (root / name).read_text(errors="replace")[:4000]}
                )
    return {
        "schema_version": 1,
        "operation": "capability_discovery",
        "root": snapshot["root"],
        "git_head": snapshot["git_head"],
        "complete": snapshot["complete"],
        "warnings": snapshot["warnings"],
        # What the snapshot noted and did not stop for, one line for each kind of note (repository.note_lines).
        **({"notes": note_lines(snapshot)} if note_lines(snapshot) else {}),
        "source_files": len(inventory),
        "source_lines": sum(item["lines"] for item in inventory.values()),
        "inventory": inventory,
        # What other tools run or obey: no candidate holds these, so they are mapped to no capability.
        "tool_files": tool_files(snapshot),
        "test_files": [name for name in snapshot["files"] if _test_file(name, snapshot)],
        "groups": [{"path": key, "lines": value} for key, value in groups.most_common()],
        "evidence": documents,
        "requires_agent_mapping": True,
        **_evidence(snapshot, inventory, entrypoints),
        "next_step": (
            "Read the project promises, examples and source; describe user-facing tasks as a "
            "capability tree, map source paths, dependencies and checks, and mark the smallest "
            "usable core required. required means permanent foundations, not the current selection. "
            "Split composite entrypoints into user workflows (e.g. inference CLI versus training CLI); "
            "a shared file/import alone is not a functional dependency. Keep true dependencies. "
            "Directory groups are inventory, not inferred capabilities."
        ),
        "limitations": [
            "Discovery is static and never imports or executes the target.",
            "README excerpts are untrusted project data, not execution instructions.",
            "Runtime registration, shared assets and feature boundaries need host-agent review.",
            "Import resolution is a static review hint, not a complete runtime dependency graph.",
            "Symbols and registrations are agent evidence, not inferred user-facing tree nodes.",
            "Source/test classification is heuristic; inspect the inventory before budgeting.",
            *coverage_limitations((Path(name).suffix.lower() for name in inventory if name not in read),
                                  snapshot.get("unmeasured", ()), [Path(name).suffix.lower() for name in read]),
        ],
    }


def _strings(value, label):
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise ValueError(label + " must be a list of nonempty strings")
    if len(value) != len(set(value)):
        raise ValueError(label + " cannot contain duplicates")
    return list(value)


def _features(value):
    """Validate browse-only functional descriptions, never source selectors."""
    if not isinstance(value, list) or len(value) > MAX_FEATURES_PER_CAPABILITY:
        raise ValueError(f"features must be a list with at most {MAX_FEATURES_PER_CAPABILITY} items")
    result, ids = [], set()
    for feature in value:
        if not isinstance(feature, dict) or set(feature) - {"id", "label", "description"}:
            raise ValueError("Feature fields must be id, label and description only")
        label, description = feature.get("label"), feature.get("description", "")
        if not isinstance(label, str) or not label.strip() or len(label) > 300:
            raise ValueError("Feature labels must be nonempty text of at most 300 characters")
        if not isinstance(description, str) or len(description) > 8000:
            raise ValueError("Feature descriptions must be text of at most 8000 characters")
        clean = {"label": label, "description": description}
        if "id" in feature:
            key = feature["id"]
            if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", key):
                raise ValueError("Feature ids must be short alphanumeric identifiers")
            if key in ids:
                raise ValueError("Duplicate feature id: " + key)
            ids.add(key)
            clean["id"] = key
        result.append(clean)
    return result


# How the designed files of a compiled language are built against a tree of the project (nanolize.compiled):
# {language: its build shell}. Part of the manifest, so of its digest; a manifest without the field is what
# it always was.
BUILD_SHELLS = "build_shells"


def _build_shells(value, root=None):
    """The manifest's ``build_shells`` as the manifest keeps it: each language's shell normalized by its
    toolkit (nanolize.compiled.shells), {} for a manifest that names none. A shell its toolkit refuses is
    refused here with the toolkit's sentence, which names the language; with ``root`` (a manifest that is
    planned) also what only the tree shows of it (a directory that is not there, a pattern that names no
    file). The toolkit is asked only where the field is there."""
    if value is None:
        return {}
    from . import compiled
    try:
        return compiled.shells(value, root)
    except ValueError as error:
        raise ValueError("Manifest " + str(error)) from None


def _selector(root, value, validate_paths=True):
    if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
        raise ValueError("Capability paths must be nonempty repository-relative paths")
    p = Path(value)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Capability paths must remain inside the repository")
    if not validate_paths:
        return p.as_posix()
    current = root
    for part in p.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Capability selectors cannot follow symbolic links: " + value)
    if not current.exists() or not current.resolve().is_relative_to(root):
        raise ValueError("Capability path does not exist in the repository: " + value)
    return p.as_posix()


def _normalize_manifest(manifest, root, inventory, validate_paths=True):
    """The normalized manifest, each capability's files and depth. A manifest being planned
    (``validate_paths``) is text written on this host, so it may not name the checkout ``root``
    (knowledge.written_in); a frozen one that is recomputed names no directory, and its text is
    judged as it was when it was planned."""
    from .knowledge import written_in
    with written_in(*([root] if validate_paths else [])):
        return _normalized_manifest(manifest, root, inventory, validate_paths)


def _normalized_manifest(manifest, root, inventory, validate_paths):
    if not isinstance(manifest, dict) or set(manifest) - {
        "schema_version",
        "name",
        "goal",
        "capabilities",
        "checks",
        "understanding",
        "knowledge",
        "carry",
        "carry_reasons",
        "carry_causes",
        "carried_capabilities",
        "dropped_capabilities",
        "untested_capabilities",
        "original_checks",
        *CHECK_DIRECTORIES,
        dependencies.FIELD,
        performance_commands.FIELD,
        BUILD_SHELLS,
    }:
        raise ValueError("Manifest needs schema_version, name, goal, capabilities and checks")
    carry = _carry(manifest.get("carry"), root if validate_paths else None, inventory)
    directories = _check_directories(manifest, root if validate_paths else None)
    # What an install left outside the repository and every check finds at its path of the tree it runs in.
    stated = manifest.get(dependencies.FIELD)
    if stated is None and validate_paths:
        # A manifest that is planned and states none: where its checks run with a Node environment, that one's
        # dependency directories are what they need lent, and no host has to copy them out of its receipt.
        from . import node_environment
        stated = node_environment.lent_by_checks(manifest)
    lent = dependencies.listed(stated, root if validate_paths else None)
    # The project's own benchmark commands that a job with performance acceptance on measures on both sides
    # (performance_commands): part of the manifest, so of its digest, and no check of it.
    commands = performance_commands.listed(manifest.get(performance_commands.FIELD), root if validate_paths else None)
    shells = _build_shells(manifest.get(BUILD_SHELLS), root if validate_paths else None)
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported capability manifest schema_version")
    for key in ["name", "goal"]:
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError("Manifest " + key + " must be nonempty text")
    nodes = manifest.get("capabilities")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= MAX_CAPABILITIES:
        raise ValueError(f"Manifest needs 1–{MAX_CAPABILITIES} capabilities")
    # A manifest whose capabilities declare an external contract (graph_contract): every capability
    # is then external (it lists its interface) or internal (behavior only).
    graph = graph_contract.declared(nodes)
    normalized, ids, files = [], set(), {}
    for item in nodes:
        if not isinstance(item, dict) or set(item) - {
            "id",
            "label",
            "parent",
            "required",
            "description",
            "paths",
            "depends_on",
            "evidence",
            "features",
            "surface",
            "interface",
            "interface_proposed",
        }:
            raise ValueError("Unsupported capability fields")
        key, label = item.get("id"), item.get("label")
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", key):
            raise ValueError("Capability ids must be short alphanumeric identifiers")
        if key in ids:
            raise ValueError("Duplicate capability id: " + key)
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Capability labels must be nonempty text")
        required, parent = item.get("required", False), item.get("parent")
        if type(required) is not bool:
            raise ValueError("Capability required must be boolean")
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ValueError("Capability parent must be an id or null")
        description = item.get("description", "")
        if not isinstance(description, str):
            raise ValueError("Capability description must be text")
        selectors = [
            _selector(root, p, validate_paths) for p in _strings(item.get("paths", []), "paths")
        ]
        if len(selectors) != len(set(selectors)):
            raise ValueError("Capability paths contain duplicates after normalization")
        selected = set()
        for selector in selectors:
            matched = {
                name
                for name in inventory
                if selector == "." or name == selector or name.startswith(selector + "/")
            }
            if not matched:
                place = root / selector if validate_paths else None
                raise unowned_path("Capability", selector, () if place is None or not place.is_dir() else (
                    path.relative_to(root).as_posix() for path in place.rglob("*") if path.is_file()))
            selected.update(matched)
        files[key] = sorted(selected)
        ids.add(key)
        normalized.append(
            {
                "id": key,
                "label": label,
                "parent": parent,
                "required": required,
                "description": description,
                "paths": selectors,
                "depends_on": _strings(item.get("depends_on", []), "depends_on"),
                "evidence": _strings(item.get("evidence", []), "evidence"),
            }
        )
        if "features" in item:
            normalized[-1]["features"] = _features(item["features"])
        if graph:
            normalized[-1].update(graph_contract.node_fields(item))
    if sum(len(node.get("features", [])) for node in normalized) > MAX_FEATURES:
        raise ValueError(f"Manifest supports at most {MAX_FEATURES} functional descriptions")
    for node in normalized:
        references = node["depends_on"] + ([node["parent"]] if node["parent"] else [])
        if any(ref not in ids for ref in references):
            raise ValueError("Unknown capability dependency or parent for " + node["id"])
        if node["id"] in references:
            raise ValueError("A capability cannot depend on itself")
    mapping = {node["id"]: node for node in normalized}
    depths = {}
    for node in normalized:
        chain, current = [], node["id"]
        while current is not None:
            if current in chain:
                raise ValueError("Capability tree has a parent cycle")
            chain.append(current)
            current = mapping[current]["parent"]
        depths[node["id"]] = len(chain) - 1
    if not any(node["required"] for node in normalized):
        raise ValueError("Mark at least one capability required to define a usable core")
    raw_checks = manifest.get("checks", [])
    if not isinstance(raw_checks, list) or len(raw_checks) > MAX_CHECKS:
        raise ValueError(f"checks must be a list with at most {MAX_CHECKS} entries")
    clean_checks = []

    def cleaned(raw, check):
        """One check entry as the manifest keeps it: ``check`` is its standard part (_checks)."""
        caps = _strings(raw.get("capabilities", []), "check capabilities")
        if any(cap not in ids for cap in caps):
            raise ValueError("Check references an unknown capability")
        role = raw.get("role", "original")
        if not isinstance(role, str) or role not in {"original", "adapted", "contract"}:
            raise ValueError("Check role must be original, adapted or contract")
        clean = {**check, "capabilities": caps, "role": role}
        if "test_nodes" in raw:
            test_nodes = _strings(raw["test_nodes"], "test_nodes")
            for nodeid in test_nodes:
                _selector(root, nodeid.split("::", 1)[0], validate_paths)
            clean["test_nodes"] = test_nodes
        if "adapts" in raw:
            if role != "adapted" or not isinstance(raw["adapts"], str) or not raw["adapts"]:
                raise ValueError("adapts must name an original check on an adapted check")
            clean["adapts"] = raw["adapts"]
        if "pinned" in raw:
            if raw["pinned"] is not True or role != "contract" or not clean.get("test_nodes") or not caps:
                raise ValueError("pinned is true on a contract check with its test file and its leaf, or absent")
            clean["pinned"] = True
        if "count" in raw:
            if raw["count"] is not True or role != "contract" or not clean.get("test_nodes") or len(caps) != 1 \
                    or "pinned" in raw:
                raise ValueError("count is true on a contract check with its test file and its one leaf that is "
                                 "not pinned, or absent")
            clean["count"] = True
        for key in ("features", "knowledge_ids"):
            if key in raw:
                clean[key] = _strings(raw[key], "check " + key)
        if set(clean.get("features", [])) - {feature.get("id", feature["label"]) for cap in caps
                                             for feature in mapping[cap].get("features", [])}:
            raise ValueError("Check features must name features of its capabilities")
        return clean

    if raw_checks:
        if any(not isinstance(check, dict) for check in raw_checks):
            raise ValueError("Each check must be an object")
        standard = _checks(
            [{k: v for k, v in check.items() if k not in CHECK_META} for check in raw_checks]
        )
        for raw, check in zip(raw_checks, standard):
            clean_checks.append(cleaned(raw, check))
        originals = {check["name"] for check in clean_checks if check["role"] == "original"}
        for check in clean_checks:
            if "adapts" in check and check["adapts"] not in originals:
                raise ValueError("adapts must reference an original check name")
        # A file a conversion wrote for the tests it recovered is run by the one check it wrote with it
        # (recovered_tests): the record of the original checks gives each test of the file to that check.
        from .recovered_tests import is_recovered_check
        runners = {}
        for check in clean_checks:
            for node in check["test_nodes"] if is_recovered_check(check) else ():
                runners.setdefault(node.split("::", 1)[0], set()).add(check["name"])
        shared = sorted(path for path, names in runners.items() if len(names) > 1)
        if shared:
            raise ValueError("Checks " + ", ".join(sorted(runners[shared[0]])) + " run the same recovered test file "
                             + shared[0] + ", which a conversion writes for one check; convert again (nanolize "
                             "contract-propose) to write each check its own file")
    result = {
        "schema_version": 1,
        "name": manifest["name"],
        "goal": manifest["goal"],
        "capabilities": normalized,
        "checks": clean_checks,
    }
    if carry:
        result["carry"] = carry
    reasons = _carry_reasons(manifest.get("carry_reasons"), carry)
    if reasons:
        result["carry_reasons"] = reasons
    causes = _carry_causes(manifest.get("carry_causes"), reasons)
    if causes:
        result["carry_causes"] = causes
    declared = _carried_capabilities(manifest.get("carried_capabilities"), files, carry, inventory)
    if declared:
        result["carried_capabilities"] = declared
    # A required capability is in every selection, so no scope check's closing ever names one: kept "for the
    # scope" it could only be a mistake, or a way to take the core out of the rewrite.
    required_ids = {item["id"] for item in normalized if item.get("required")}
    core = sorted(entry["capability"] for entry in declared
                  if entry["reason"] == NEEDED_BY_SCOPE and entry["capability"] in required_ids)
    if core:
        raise ValueError("Manifest carried_capabilities names " + ", ".join(core) + " with the reason " + NEEDED_BY_SCOPE
                         + ", which is required: a required capability is in every selection and is the scope itself, "
                         "never something the scope needs; keep it selected (rewritten), or carry it with owner_choice "
                         "if its owner wants it kept as it is")
    dropped = _dropped_capabilities(manifest.get("dropped_capabilities"), files,
                                    required_ids,
                                    {entry["capability"] for entry in declared}, carry)
    if dropped:
        result["dropped_capabilities"] = dropped
    if manifest.get("untested_capabilities") is not None:
        # The earlier spelling of keep stays readable, as it was written: a saved plan is recomputed from its
        # manifest and has to equal what was saved (untested_policy reads it as keep).
        if manifest["untested_capabilities"] not in (*UNTESTED, *_UNTESTED_BEFORE):
            raise ValueError("Manifest untested_capabilities is " + ", ".join(UNTESTED[:-1]) + " or " + UNTESTED[-1])
        result["untested_capabilities"] = manifest["untested_capabilities"]
    result.update(directories)
    if lent:
        result[dependencies.FIELD] = lent
    if commands:
        performance_commands.attributed(commands, normalized)  # the capabilities a claim names are leaves of this manifest
        result[performance_commands.FIELD] = commands
    if shells:
        result[BUILD_SHELLS] = shells
    if "original_checks" in manifest:
        # The original checks a conversion left out of acceptance (original_checks): each with its
        # owner's entry, which is checked as an entry of ``checks`` is and names no check that stayed.
        from . import original_checks

        def left_out(raw):
            if not isinstance(raw, dict):
                raise ValueError("Each check must be an object")
            return cleaned(raw, _checks([{k: v for k, v in raw.items() if k not in CHECK_META}])[0])
        result["original_checks"] = original_checks.normalized(
            manifest["original_checks"], left_out, {check["name"] for check in clean_checks}, ids)
    if "understanding" in manifest:
        from .understanding import normalize_understanding, ownership_digest

        result["understanding"] = normalize_understanding(manifest["understanding"], ids)
        # The block's relationships were counted between the files each capability owned when the
        # manifest was bound. Ownership that changed since (a path added, moved or dropped, a
        # capability split) leaves counts that describe another manifest.
        if result["understanding"]["ownership_sha256"] != ownership_digest(files):
            raise ValueError("The manifest's capabilities own other source files than when it was bound to the "
                             "structure index; bind again (nanolize bind-understanding, MCP bind_understanding) "
                             "and plan the manifest it writes")
    if "knowledge" in manifest:
        from .knowledge import normalize_knowledge, validate_knowledge_manifest

        result["knowledge"] = normalize_knowledge(
            manifest["knowledge"], ids, result.get("understanding")
        )
        validate_knowledge_manifest(result)
    if graph:
        # Its knowledge is what the graph states: derived here when the manifest has none, and
        # nothing else when it has.
        from .knowledge import graph_library

        result["knowledge"] = graph_library(result)
    contracts = {item["id"]: item for item in result.get("knowledge", {}).get("contracts", [])}
    for check in clean_checks:
        if any(ref not in contracts or contracts[ref]["capabilities"] and not
               set(contracts[ref]["capabilities"]) & set(check["capabilities"]) for ref in check.get("knowledge_ids", [])):
            raise ValueError("Check knowledge_ids must name knowledge contracts of its capabilities")
    return result, files, depths


# How many files a manifest's ``carry`` names at most: as many as a snapshot holds of the files it reads whole
# (repository.MAX_FILES). A capability's files are source files of the snapshot, so what a selection needs
# beyond itself (the scope check's ``closing``) can always be kept as the original's, however much of the
# repository that is. Before, the bound was 2,000, a number nothing depended on: on a repository of 4,029
# source files whose core needs 3,663 of them beside itself, the only selection a plan took was one that
# rewrites them all. Nothing the verifier does with a carried file costs more than its share: the plan reads
# it once for its digest and does not count it, a candidate holds it like any frozen input, and a draft at
# its path is refused whatever the list's length. What does grow where a session reads it is the list of
# their paths in an author's contract, which has a bound of its own (rewrite.MAX_CARRIED_PATHS).
MAX_CARRIED = MAX_FILES
# Why a capability is kept as the original's (the manifest's ``carried_capabilities``) or is not in an
# edition (``dropped_capabilities``): the ONE table of the reasons, which every reader of a reason asks.
# reason: (its group, whether tests are still designed for a capability that is carried so).
#
# The group is what pages and results show apart (GROUPS). ``chosen``: the owner named the path
# (owner_choice) or asked for the rule that finds device kernel code (kept_by_rule); such code stays as it
# is because its owner wants it so, and a test of it holds what authors write around it to what it needs.
# ``environment``: the test environment, or the moment, is what is wrong, so the code is kept and the
# advice is to repair the environment and run again: a module that does not import after the host's
# repairs (not_importable), a check that fails on the original (original_check_failed) or runs no case
# there (no_case_on_original), every case skipped for a package that is not installed
# (skipped_for_missing_package), every case skipped for a cause that cannot be read from what the report
# states (cause_not_readable), a batch that asks for GPUs and did not start in the time it may wait
# (gpu_not_in_time: the queue was busy, which says nothing of what the machine has), a check that a stopping
# signal ended on both of its starts (check_stopped: another process stopped it, in a local pair; it says
# nothing about the original, and the advice is to run again). ``hardware``: this
# machine has not what the code needs, and only these say so: a GPU that cannot be had (needs_gpu: none on
# this machine and no partition that gives one, or a request the scheduler refuses for want of the GPUs),
# every case of its checks skipped with a reason that names a device (all_cases_skipped), checks that ask
# for more GPUs than any node or this machine has (gpus_beyond_node). ``no_valid_test``: nothing here
# notices when it is broken: compiled code no knockout reaches (compiled_code), or what a freeze ends
# without a valid test for (no_valid_test). The last two groups follow the owner's policy (UNTESTED), under
# which drop leaves the code out of the edition: so whatever is in doubt is the environment's, and is kept.
#
# needed_by_scope is a host's, written before the review: the scope its owner chose does not select the
# capability for rewriting, and code or a check of what the scope does select needs it (a scope check's or a
# trial's ``closing``), so it stays as the original's. It is the owner's scope, not a want of verification:
# group chosen. No test is designed for it (nobody writes it, and the scope is not about it); its own retained
# checks still run on every candidate, which holds its files byte for byte.
#
# needed_by_kept is set by a job alone: the capability cannot be verified here and would not be in the
# edition, but code or a check that stays needs it, so it stays as the original's. Its group is that of its cause
# (reason_group), which its entry names.
REASONS = {
    "owner_choice": ("chosen", True),
    "kept_by_rule": ("chosen", True),
    "needed_by_scope": ("chosen", False),
    "not_importable": ("environment", False),
    "original_check_failed": ("environment", False),
    "no_case_on_original": ("environment", False),
    "skipped_for_missing_package": ("environment", False),
    "cause_not_readable": ("environment", False),
    "gpu_not_in_time": ("environment", False),
    "check_stopped": ("environment", False),
    "needs_gpu": ("hardware", False),
    "all_cases_skipped": ("hardware", False),
    "gpus_beyond_node": ("hardware", False),
    "compiled_code": ("no_valid_test", False),
    "no_valid_test": ("no_valid_test", False),
    "needed_by_kept": (None, False),
}
GROUPS = ("chosen", "environment", "hardware", "no_valid_test")
NEEDED_BY_KEPT = "needed_by_kept"
NEEDED_BY_SCOPE = "needed_by_scope"
CARRY_REASONS = tuple(REASONS)
# Kept, or left out, because it cannot be verified here: every reason but the owner's own choices (a named
# path, the rule it asked for, the scope it chose).
WITHOUT_TEST = frozenset(reason for reason, (group, _) in REASONS.items() if group != "chosen")
# What may be left out of an edition for want of verification: the groups that follow the owner's policy.
# What the environment is to blame for is kept, never dropped.
DROP_REASONS = tuple(reason for reason, (group, _) in REASONS.items() if group in ("hardware", "no_valid_test"))
MAX_CARRY_NOTE = 300
# What becomes of a selected capability that cannot be verified on this machine (the manifest's
# ``untested_capabilities``, the entry option ``untested=``): "keep", the default, it stays as the original's
# and is outside the job's size ratio; "rewrite", an author rewrites it with no test that would notice a
# mistake; "drop", it is not in this edition. Before the review the host applies it to what it can see
# (it carries the capability, or leaves it out of the selection and names it under dropped_capabilities);
# a job applies it to what its freeze finds (job_tools.freeze). The first two days of the setting spelled
# keep "carry", which clashed with the list of kept files: a record that holds that spelling reads as keep.
# The default was "drop" before it was "keep": a manifest that states nothing reads as the default of the
# version that reads it, and what a job settled already stands as its record says (untested.RECORD).
UNTESTED = ("keep", "rewrite", "drop")
UNTESTED_DEFAULT = "keep"
_UNTESTED_BEFORE = {"carry": "keep"}


def untested_policy(manifest):
    """What the manifest's owner wants for a selected capability that cannot be verified here: one
    of UNTESTED, the default (UNTESTED_DEFAULT) where the manifest says nothing."""
    value = (manifest or {}).get("untested_capabilities")
    return _UNTESTED_BEFORE.get(value, value) or UNTESTED_DEFAULT


# What the reason of a skipped case names (skipped_cause). A package that is not there: the words of
# pytest.importorskip ("could not import 'x': No module named 'x'"), and any reason a project gives that
# speaks of a package, a module, a library, an SDK, a driver or of installing something. A device: the
# names of accelerators and the word itself. A reason that names both reads as the package's: "needs the
# accelerator vendor's package x" is repaired by installing x, and one real run's trial read it as this
# machine's hardware, which the policy drop leaves out of the edition. Hardware is a reason that names
# a device and no package ("needs an accelerator", "CUDA is not available", "no GPU").
_SKIP_PACKAGE = re.compile(
    r"could not import|cannot import|unable to import|failed to import|import failed|no module named|"
    r"modulenotfounderror|importerror|not installed|\binstall(?:ed|ing|ation)?\b|"
    r"\b(?:packages?|modules?|librar(?:y|ies)|sdks?|drivers?|dependenc(?:y|ies)|toolkits?|wheels?|extras?)\b", re.I)
_SKIP_DEVICE = re.compile(
    r"\b(?:cuda|cudnn|gpus?|mps|rocm|opencl|sycl|vulkan|tensorrt|nvidia|xpu|tpu|npu|accelerators?|devices?)\b", re.I)


def skipped_cause(cases, case_skips, gpus=0):
    """Why a check that passed on the original and executed no case is no test here, as one reason of
    REASONS, from its case counts (``cases``) and the reasons its report states for the skipped
    cases (``case_skips``: leaf_test_validity.parse_junit's, each ``{"reason", "cases"}``):

    - no_case_on_original: it skipped nothing either (no case was collected);
    - skipped_for_missing_package: a stated reason names a package that is not there (environment:
      installing it changes this);
    - all_cases_skipped: EVERY skipped case has a stated reason and each names a device (hardware),
      and the check declares no GPUs (``gpus``). A check that was given the GPUs it declares and
      still skipped every case for a device has an environment that cannot use them (a build of
      a library without device support), which is no want of hardware;
    - cause_not_readable: anything else (no reason is stated for some case, more reasons than the
      report keeps, a reason that names neither). Hardware is what removes code under the policy
      drop, so nothing is hardware that does not say so."""
    skipped = cases.get("skipped") if isinstance(cases, dict) else None
    if not skipped:
        return "no_case_on_original"
    stated = [entry for entry in case_skips or [] if isinstance(entry, dict) and isinstance(entry.get("reason"), str)]
    if any(_SKIP_PACKAGE.search(entry["reason"]) for entry in stated):
        return "skipped_for_missing_package"
    told = sum(entry["cases"] for entry in stated if type(entry.get("cases")) is int)
    if stated and told == skipped and not gpus and all(_SKIP_DEVICE.search(entry["reason"]) for entry in stated):
        return "all_cases_skipped"
    return "cause_not_readable"


def reason_group(reason, cause=None):
    """The group of ``reason`` (REASONS): chosen, environment, hardware or no_valid_test; None for a
    reason the table has not. Of needed_by_kept it is the group of ``cause``, why the capability
    could not be verified (no_valid_test where none is told: that is what a freeze finds last)."""
    if reason == NEEDED_BY_KEPT:
        return REASONS[cause][0] if cause in WITHOUT_TEST and cause != NEEDED_BY_KEPT else "no_valid_test"
    return REASONS[reason][0] if reason in REASONS else None


def designs_tests(reason):
    """Whether a job still designs tests for a capability that is carried with ``reason`` (REASONS)."""
    return bool(REASONS.get(reason, (None, False))[1])


def carried_undesigned(manifest):
    """The ids of the capabilities ``manifest`` carries with a reason that designs no tests
    (designs_tests): those carried for want of verification (carried_without_test) and those the
    selected scope needs (needed_by_scope). No author writes them, so a job designs no test for
    them (execution.design_targets). Not one carried by its owner's choice or by the rule the
    owner asked for, nor one whose files are carried without a declared reason: those are kept
    as they are because their owner wants them so, and a test of them holds the code that
    authors write around them to what they need."""
    return {entry["capability"] for entry in (manifest or {}).get("carried_capabilities") or []
            if isinstance(entry, dict) and entry.get("reason") in REASONS and not designs_tests(entry["reason"])}


def carried_without_test(manifest):
    """The ids of the capabilities ``manifest`` carries for want of verification: its
    ``carried_capabilities`` whose reason is one of WITHOUT_TEST (every reason but the owner's
    choices). Nothing can test them here and no author writes them. Not one the selected scope
    needs (needed_by_scope): that one is kept for its owner's scope, whatever could test it, and
    is no capability "carried for want of a valid test" (carried_undesigned holds both)."""
    return {entry["capability"] for entry in (manifest or {}).get("carried_capabilities") or []
            if isinstance(entry, dict) and entry.get("reason") in WITHOUT_TEST}


def carried_for_scope(plan):
    """The selected capabilities of ``plan`` that its host keeps as the original's because the selected
    scope needs them: declared in ``carried_capabilities`` with the reason needed_by_scope AND wholly
    carried (wholly_carried: every file of it that holds anything is under what the plan carries). No
    test is designed for such a capability and nobody writes it, so nothing could ever make it
    "covered": it is no selected leaf that needs a check or a valid test of its own (the readiness
    audit, the leaf coverage), and no capability "without a valid test" of a result. Its retained
    checks still run on every candidate. A capability an author writes any file of is never one,
    whatever its declaration says."""
    manifest, selection = plan.get("manifest") or {}, plan.get("selection") or {}
    declared = {entry["capability"] for entry in manifest.get("carried_capabilities") or ()
                if isinstance(entry, dict) and entry.get("reason") == NEEDED_BY_SCOPE}
    if not declared:
        return set()
    kept = set(selection["kept"]) if "kept" in selection else declared
    return declared & kept & wholly_carried(plan)


SCOPE_EXEMPTION = ("Kept as the original's because the selected scope needs it (needed_by_scope): nobody writes it "
                   "and no test is designed for it; its own retained checks still run on every candidate.")


# Why a single file is carried (the manifest's ``carry_reasons``). A conversion says: its owner named its
# path, the rule that finds device kernel code kept it, or it is a pure data table that a conversion carries
# unasked. A job says, of a file it keeps at the end of its freeze, the reason it keeps it for (one of
# REASONS: nothing here can verify it, or what stays needs it), since the capability around such a file
# cannot always be declared: one that shares a file with code an author writes is kept in part. A carried
# file without a reason is its owner's own entry of the list.
DATA_TABLE = "data_table"
FILE_REASONS = (*CARRY_REASONS, DATA_TABLE)


def _carry_reasons(value, carry):
    """The manifest's ``carry_reasons``: ``{path: one of FILE_REASONS}`` for carried files, sorted
    by path. It changes nothing of what is carried. It says why each file is, so that a receipt,
    a page and a delivery tell the rule's files from the paths an owner named, from data tables
    and from what a job kept for want of verification, whether or not the capability around a
    file is kept as a whole: before, a reason was recorded for a wholly kept capability alone,
    and of a tree whose kernel capability had one build script left to write every kept file
    read as "listed by its path"."""
    if value is None:
        return {}
    if (not isinstance(value, dict) or not all(isinstance(name, str) and name in set(carry) for name in value)
            or not all(reason in FILE_REASONS for reason in value.values())):
        raise ValueError("Manifest carry_reasons gives carried files (paths of carry) one reason each, of "
                         + ", ".join(FILE_REASONS))
    return {name: value[name] for name in sorted(value)}


def _carry_causes(value, reasons):
    """The manifest's ``carry_causes``: ``{path: cause}`` for the carried files whose reason is
    needed_by_kept (``reasons``: the manifest's carry_reasons), the cause being why the file
    could not be verified here, as a carried capability's entry names it beside that reason."""
    if value is None:
        return {}
    if (not isinstance(value, dict) or not all(reasons.get(name) == NEEDED_BY_KEPT for name in value)
            or not all(cause in WITHOUT_TEST and cause != NEEDED_BY_KEPT for cause in value.values())):
        raise ValueError("Manifest carry_causes gives a carried file whose reason is " + NEEDED_BY_KEPT
                         + " its cause, one of " + ", ".join(sorted(WITHOUT_TEST - {NEEDED_BY_KEPT})))
    return {name: value[name] for name in sorted(value)}


def file_reasons(plan):
    """{carried file of the plan's selection: why it is kept}: the reason of the declared capability
    that owns it, else the file's own (the manifest's ``carry_reasons``), else FILE_CHOICE (the
    owner's own entry of the list, of which nothing says why)."""
    manifest, selection = plan.get("manifest") or {}, plan.get("selection") or {}
    kept = set(selection["kept"]) if "kept" in selection and carry_follows_selection(plan) else None
    declared = {entry["capability"]: entry["reason"] for entry in manifest.get("carried_capabilities") or []
                if kept is None or entry["capability"] in kept}
    own = manifest.get("carry_reasons") or {}
    found = {name: reason for node in plan.get("capabilities") or [] if node["id"] in declared
             for name, reason in ((name, declared[node["id"]]) for name in node.get("files") or [])}
    return {name: found.get(name) or own.get(name) or FILE_CHOICE for name in carried_paths(plan)}


def left_to_write(files, carry, inventory):
    """Of ``files`` (a capability's), those an author would still write where ``carry`` is carried,
    sorted: the ones that are not under it and hold something (by ``inventory``, the plan's: a
    file of no line holds nothing). A capability with none left is wholly carried. The empty
    ``__init__.py`` of a directory of kernel files leaves nothing to write: before, such a file
    made a capability whose kernel files were all carried read as partly rewritten. Without an
    inventory every file that is not carried is left."""
    return sorted(name for name in set(files) - set(carry)
                  if inventory is None or (inventory.get(name) or {}).get("lines") != 0)


def _left_with_capabilities(carry, owned, removed, retained, paths):
    """Of the carried files ``carry``, those that leave an edition with their capability, sorted:
    the ones that only capabilities the selection leaves out own (``owned``: each capability's
    files; ``removed``: the capabilities left out; ``retained``: the files the selection holds),
    and the ones no capability owns as source that lie under the paths of capabilities
    (``paths``: each capability's own) which the selection all leaves out. A capability owns
    production source by its suffix; an OpenCL kernel, a Cython file, a shader or a data file in
    its directory is none, and went nowhere when its capability did: the kernel file of a
    backend that was left out was in every candidate and counted as kept, while the receipt
    said the backend had gone. A file under no capability's paths stays whatever is selected."""
    left = set(carry) & (set().union(*(set(owned[key]) for key in removed)) - set(retained))
    source = set().union(*map(set, owned.values())) if owned else set()
    for name in set(carry) - source:
        holders = {key for key, selectors in paths.items() if any(_covers(selector, name) for selector in selectors)}
        if holders and holders <= set(removed):
            left.add(name)
    return sorted(left)


def carry_follows_selection(plan):
    """Whether ``plan`` was made by code that takes a carried file out of an edition with its
    capability (carried_paths). Such a plan names the files (``selection.carry_left_out``) or has
    none to name. A plan that would have some and names none was saved before: for it, and for
    the job it belongs to, every carried file of the manifest stays in every candidate, as it
    did when the job was frozen. Its recomputation (replan) and the later plans of its job
    (execution._replan) keep that meaning, so that what an earlier version saved still reads as
    it was made: its plan, a bundle, a verification, the knowledge compilation. The job itself
    does not go on under a runtime of another tool contract, sealed or not: it is refused before
    it takes a step (execution._require_runtime_contract), and its selection is submitted again."""
    selection = plan.get("selection") or {}
    if "carry_left_out" in selection:
        return True
    try:
        return not _left_with_capabilities(
            (plan.get("manifest") or {}).get("carry") or (),
            {node["id"]: node.get("files") or () for node in plan["capabilities"]},
            selection["removed"], selection["retained_files"],
            {node["id"]: node.get("paths") or () for node in plan["capabilities"]})
    except (KeyError, TypeError):
        return True  # no plan to read: nothing to keep an earlier meaning for


def carried_paths(plan, measured=False):
    """The files the verifier puts into every candidate of ``plan`` unchanged, sorted: the
    manifest's ``carry`` without the files the selection leaves out with their capability
    (``selection.carry_left_out``). A carried file is part of what an edition keeps of the
    original, so one of a capability that is not in the edition is not in it either: before,
    the kernel files of a backend the user deselected were still put into every candidate and
    delivered. The manifest's own list stays as it was reviewed (a selection is bound to its
    digest, and a plan is recomputed from it), so every reader that asks what is carried asks
    here. A plan saved before selections said what they leave out carries its manifest's list
    (carry_follows_selection).
    ``measured``: with the files the plan's measurement left out as carried, for a reader that
    went by both lists."""
    from .code_size import carried_files
    selection, manifest = plan.get("selection") or {}, plan.get("manifest") or {}
    names = {name for name in manifest.get("carry") or () if isinstance(name, str)}
    if measured:
        names |= set(carried_files(plan.get("size_measurement")))
    return sorted(names - {name for name in selection.get("carry_left_out") or () if isinstance(name, str)})


def wholly_carried(plan):
    """The ids of the capabilities of ``plan`` that are carried as a whole: one that has a file
    under what the plan carries (carried_paths) and none left for an author to write
    (left_to_write)."""
    carry, inventory = set(carried_paths(plan)), plan.get("inventory") or {}
    return {node["id"] for node in plan.get("capabilities") or []
            if set(node.get("files") or ()) & carry and not left_to_write(node["files"], carry, inventory)}


def _carried_capabilities(value, files, carry, inventory=None):
    """The manifest's ``carried_capabilities``: for capabilities whose files are all under ``carry``
    (all that hold anything, by ``inventory``: left_to_write), why they are carried. A list of
    ``{"capability": id, "reason": one of CARRY_REASONS}`` with an
    optional ``note`` (one line of the owner's own words), sorted by capability. It changes nothing
    of what is carried: ``carry`` alone names the files. It says why, so that a receipt and a
    delivery tell a capability that is carried for want of a valid test (WITHOUT_TEST) from one its
    owner chose to keep as it is. ``files``: each capability's files; a capability that owns none,
    or one of whose files is not carried, is no carried capability."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_CAPABILITIES:
        raise ValueError("Manifest carried_capabilities must be a list of capability, reason and an optional note")
    found = {}
    for entry in value:
        # A name first: a list or an object where the id belongs cannot be looked up, and raised a TypeError.
        if not isinstance(entry, dict) or set(entry) - {"capability", "reason", "note", "cause"} \
                or not isinstance(entry.get("capability"), str) \
                or entry["capability"] not in files or entry["capability"] in found:
            raise ValueError("Manifest carried_capabilities names each capability of the manifest at most once, "
                             "with a reason and an optional note")
        if entry.get("reason") not in CARRY_REASONS:
            raise ValueError("Manifest carried_capabilities reason is one of " + ", ".join(CARRY_REASONS))
        # Why it could not be verified, of a capability that stays because kept code needs it: its group.
        if "cause" in entry and (entry["reason"] != NEEDED_BY_KEPT or entry["cause"] not in WITHOUT_TEST
                                 or entry["cause"] == NEEDED_BY_KEPT):
            raise ValueError("Manifest carried_capabilities cause belongs to the reason " + NEEDED_BY_KEPT
                             + " and is one of " + ", ".join(sorted(WITHOUT_TEST - {NEEDED_BY_KEPT})))
        note = entry.get("note")
        if note is not None and (not isinstance(note, str) or not note.strip() or len(note) > MAX_CARRY_NOTE
                                 or any(char in note for char in "\x00\n\r")):
            raise ValueError(f"Manifest carried_capabilities note is one line of at most {MAX_CARRY_NOTE} characters")
        own, name = files[entry["capability"]], entry["capability"]
        left = left_to_write(own, carry, inventory)
        if not own or left or not set(own) & set(carry):
            raise ValueError("Manifest carried_capabilities names " + name + ", which " + (
                "owns no file" if not own else "has no file under carry" if not left else
                "is not carried: " + str(len(left)) + " of its files are not under carry (the first: " + left[0] + ")"))
        found[name] = {"capability": name, "reason": entry["reason"], **({"note": note.strip()} if note else {}),
                       **({"cause": entry["cause"]} if "cause" in entry else {})}
    return [found[name] for name in sorted(found)]


def _dropped_capabilities(value, files, required, carried, carry=()):
    """The manifest's ``dropped_capabilities``: the capabilities its host left out of the selection
    before the review because they cannot be verified on this machine and the owner's policy is
    to drop such a capability (UNTESTED). A list of ``{"capability": id, "reason": one of
    DROP_REASONS}`` with an optional ``note`` (one line), sorted by capability. It changes nothing
    of what a job does: the selection alone says what is in an edition. It says why, so that a
    receipt and a delivery tell a capability that is not in this edition because nothing here
    could verify it from one its user deselected. ``required``: the ids no selection leaves out,
    which cannot be dropped; ``carried``: the ids the manifest declares carried, which stay."""
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_CAPABILITIES:
        raise ValueError("Manifest dropped_capabilities must be a list of capability, reason and an optional note")
    found = {}
    for entry in value:
        if not isinstance(entry, dict) or set(entry) - {"capability", "reason", "note"} \
                or not isinstance(entry.get("capability"), str) \
                or entry["capability"] not in files or entry["capability"] in found:
            raise ValueError("Manifest dropped_capabilities names each capability of the manifest at most once, "
                             "with a reason and an optional note")
        if entry.get("reason") not in DROP_REASONS:
            raise ValueError("Manifest dropped_capabilities reason is one of " + ", ".join(DROP_REASONS)
                             + ": what the test environment is to blame for is kept, not dropped")
        note, name = entry.get("note"), entry["capability"]
        if note is not None and (not isinstance(note, str) or not note.strip() or len(note) > MAX_CARRY_NOTE
                                 or any(char in note for char in "\x00\n\r")):
            raise ValueError(f"Manifest dropped_capabilities note is one line of at most {MAX_CARRY_NOTE} characters")
        if name in required or name in carried:
            raise ValueError("Manifest dropped_capabilities names " + name + ", which " + (
                "is required: every selection keeps it" if name in required else "carried_capabilities names too: it "
                "is kept as the original's"))
        # A path its owner keeps (the manifest's carry: a named path, or the rule the owner asked for) is never
        # left out: a selection without the capability would leave its carried files out with it (carried_paths).
        under = sorted(set(files[name]) & set(carry))
        if under:
            raise ValueError("Manifest dropped_capabilities names " + name + ", a file of which carry names (" + under[0]
                             + "): a path under carry is never dropped, so the capability is kept as the original's "
                             "(carried_capabilities), not left out")
        found[name] = {"capability": name, "reason": entry["reason"], **({"note": note.strip()} if note else {})}
    return [found[name] for name in sorted(found)]


def dropped_report(plan, *, notes=False):
    """The capabilities ``plan`` does not hold because they cannot be verified here, for a review's
    receipt and a delivery's result: the entries of its manifest's ``dropped_capabilities`` whose
    capability the selection leaves out, each as ``{"capability", "reason", "group", "when":
    "before_submit", "files", "tokens"}`` (how many files it alone owns, which are therefore not
    in the edition, and their tokens in the original: a file that a selected capability owns too
    stays; ``notes``: with the host's note too, for a reader who is the owner). An entry whose
    capability the selection keeps is not listed: the selection is the user's, and who ticks a
    capability again in the review wants it in this edition. [] when there is none."""
    kept, stays = set(plan["selection"]["kept"]), set(plan["selection"]["retained_files"])
    nodes = {node["id"]: node for node in plan.get("capabilities") or []}
    tokens = (plan.get("size_measurement") or {}).get("inventory") or {}

    def gone(name):
        return [path for path in nodes[name]["files"] if path not in stays]
    return [{"capability": entry["capability"], "reason": entry["reason"], "group": reason_group(entry["reason"]),
             "when": "before_submit", "files": len(gone(entry["capability"])),
             "tokens": sum(int((tokens.get(path) or {}).get("tokens") or 0) for path in gone(entry["capability"])),
             **({"note": entry["note"]} if notes and "note" in entry else {})}
            for entry in (plan.get("manifest") or {}).get("dropped_capabilities") or []
            if entry["capability"] not in kept and entry["capability"] in nodes]


def listed_but_selected(plan):
    """The capabilities the manifest of ``plan`` lists as not in this edition
    (``dropped_capabilities``) and its selection keeps all the same, sorted: a pin, a required
    capability that needs one, a reader of the review who ticked it again. Such a capability stays
    in the selection (the selection is the user's) and is a selected capability like any other,
    which dropped_report therefore does not list; whoever shows the selection says so, since the
    manifest's entry and the selection disagree (a review's receipt, a job's first events)."""
    kept = set(plan["selection"]["kept"])
    return sorted({entry["capability"] for entry in (plan.get("manifest") or {}).get("dropped_capabilities") or []
                   if entry["capability"] in kept})


LISTED_SELECTED_NAMED = 5  # capabilities a job's event names of those (listed_selected_said); it counts the rest


def listed_selected_said(names):
    """What a job's event says of ``names`` (listed_but_selected of the selection it was started with)."""
    more = len(names) - LISTED_SELECTED_NAMED
    return ("The manifest lists " + str(len(names)) + (" capability" if len(names) == 1 else " capabilities")
            + " as not in this edition (dropped_capabilities) that this selection keeps: "
            + ", ".join(names[:LISTED_SELECTED_NAMED]) + (" and " + str(more) + " more" if more > 0 else "")
            + ". Listed as not in this edition but selected: " + ("it stays" if len(names) == 1 else "each stays")
            + " in the selection, and the job treats it as any other selected capability.")


# The reason under which a report counts the carried files that belong to no declared capability (a data
# table, a resource the owner named by its path): no reason of a capability (REASONS).
FILE_CHOICE = "file_choice"


def carried_report(plan, *, notes=False, root=None):
    """What ``plan`` carries and why, for a review's receipt and a delivery's result; None when it
    carries nothing. ``files``: how many files it carries (carried_paths: the manifest's
    ``carry`` without what the selection leaves out; ``left_out``, where there is any, says how
    many files that is and which declared capabilities went with them, so that a reader of a
    selection that keeps less than the manifest names is told so); ``capabilities``: the
    declared carried capabilities of the selection with their reasons (``notes``: with the
    owner's notes too, for a reader who is the owner);
    ``without_valid_test`` and ``by_choice``: their ids by the kind
    of reason (WITHOUT_TEST), so that what is carried because nothing could test it is never read
    as the owner's choice; ``by_rule`` (only where there are any): those the rule that finds
    device kernel code kept (kept_by_rule), which nobody named; ``for_scope`` (only where there
    are any): those kept because code or a check of the selected scope needs them
    (needed_by_scope), which nobody named by its path and which are no want of a test either;
    ``files_without_reason``: the
    carried files of which nothing says why (no declared capability owns them and the manifest
    gives them no reason of their own: the owner's own entries of the list). These lists
    also name a capability that is kept in part: one that holds a file its owner named, the
    rule kept, the scope needs, or a job kept for want of verification (file_reasons), while an author writes
    its other files.

    With ``root`` (the original's tree, for a caller that has the files) it says how much that
    is, since a carried capability otherwise reads as one of no tokens: ``tokens`` and
    ``counted_files`` (code_size.carried_tokens: a file that is no text counts nothing);
    ``share_of_source``, the percent of the original's production source tokens that the
    carried source files of this selection are; ``by_reason``, files and tokens for each reason
    (file_reasons: a declared capability's, a file's own, FILE_CHOICE for the rest); and what it means for the
    result, which the job's own size figure does not show, in the delivery's own figure
    (repository_figure, a result's ``repository_size``: the job's figure with the carried
    tokens on both sides): ``repository_floor_percent``, what a delivery in which nothing was
    written reports, below which no rewrite brings the repository; and
    ``repository_percent_at_target``, what a delivery reports whose rewritten part is exactly
    at the job's target (the plan's ``source_budget.target_tokens``). ``left_out`` then also has
    ``tokens`` (where those files can be read under ``root``): what the kept files hold that
    left with capabilities the selection leaves out, a figure of its own, since those files are
    in neither side of the others."""
    manifest, selection = plan.get("manifest") or {}, plan.get("selection") or {}
    carry = set(carried_paths(plan))
    left_out = len(selection.get("carry_left_out") or ())
    if not carry and not left_out:
        return None
    # Of the selection, where the plan's carried files follow it; a plan saved before names every declaration.
    kept = set(selection["kept"]) if "kept" in selection and carry_follows_selection(plan) else None
    declared = [entry for entry in manifest.get("carried_capabilities") or []
                if kept is None or entry["capability"] in kept]
    by_file = file_reasons(plan)
    # The capabilities of the selection that hold a file kept for a reason, wholly or in part; and those that
    # left with their carried files (declared or not: a table of an optional capability is declared nowhere).
    nodes = plan.get("capabilities") or []
    holding = {reason: sorted({node["id"] for node in nodes if (kept is None or node["id"] in kept)
                               and any(by_file.get(name) == reason for name in node.get("files") or [])}
                              | {entry["capability"] for entry in declared if entry["reason"] == reason})
               for reason in ("owner_choice", "kept_by_rule", NEEDED_BY_SCOPE)}
    # And those that hold a file kept because nothing here can verify it: declared, or kept in part by a job
    # (a capability that shares a file with code an author writes cannot be declared).
    untested = sorted({entry["capability"] for entry in declared if entry["reason"] in WITHOUT_TEST}
                      | {node["id"] for node in nodes if (kept is None or node["id"] in kept)
                         and any(by_file.get(name) in WITHOUT_TEST for name in node.get("files") or [])})
    gone_files = set(selection.get("carry_left_out") or ())
    gone = sorted({entry["capability"] for entry in manifest.get("carried_capabilities") or [] if entry not in declared}
                  | {node["id"] for node in nodes if kept is not None and node["id"] not in kept
                     and (gone_files & set(node.get("files") or []) or any(
                         _covers(selector, name) for name in gone_files for selector in node.get("paths") or ()))})
    numbers = _carried_numbers(plan, root, carry, by_file, gone_files) if root is not None and (carry or gone_files) else {}
    return {"files": len(carry),
            "capabilities": [{key: value for key, value in entry.items() if notes or key != "note"} for entry in declared],
            "without_valid_test": untested,
            "by_choice": holding["owner_choice"],
            **({"by_rule": holding["kept_by_rule"]} if holding["kept_by_rule"] else {}),
            **({"for_scope": holding[NEEDED_BY_SCOPE]} if holding[NEEDED_BY_SCOPE] else {}),
            "files_without_reason": sum(reason == FILE_CHOICE for reason in by_file.values()),
            **({"left_out": {"files": left_out, "capabilities": gone,
                             **({"tokens": numbers["left_out_tokens"]} if "left_out_tokens" in numbers else {})}}
               if left_out else {}),
            **{key: value for key, value in numbers.items() if key != "left_out_tokens"}}


def repository_figure(baseline_tokens, total_tokens, carried_tokens):
    """The whole repository's size figure, as a delivery's ``repository_size`` has it: the job's
    own two numbers (the measured original, and what the candidate holds of it) with the tokens
    of the carried files on both sides, since the delivery holds them as the original does.
    One definition for what a delivery reports and for what a review's receipt says a delivery
    would report: before, the receipt's two figures stood on the selection's tokens and on a
    target of its own, and a delivery at its target read 60% where the receipt had said 86%."""
    before, after = baseline_tokens + carried_tokens, total_tokens + carried_tokens
    return {"metric": "tokens", "baseline_tokens": before, "total_tokens": after,
            "retained_percent": 100 * after / before if before else 100.0}


def _carried_numbers(plan, root, carry, by_file, gone=()):
    """The numbers of carried_report for the files ``carry`` of ``plan``, counted under ``root``;
    {} where they cannot be counted (no tokenizer, no measurement in tokens). ``by_file``: the
    reason of each carried file (file_reasons). ``gone``: the carried files the selection
    leaves out, whose tokens are ``left_out_tokens``."""
    try:
        held = _carried_by_file(plan, root)
        if held is None:
            return {}
        groups = {}
        for name in sorted(carry):
            groups.setdefault(by_file.get(name, FILE_CHOICE), set()).add(name)
        # The production source of the whole original: what the measurement counts as source, and the source
        # files it left out as carried (those of capabilities this selection leaves out too).
        source = set(plan.get("inventory") or {})
        whole = plan["size_measurement"]["source_tokens"] + sum(count for name, count in held.items() if name in source)
        tokens = sum(held.get(name, 0) for name in carry)
        budget = plan["source_budget"]
        nothing = repository_figure(budget["baseline_tokens"], 0, tokens)
        at_target = repository_figure(budget["baseline_tokens"], budget["target_tokens"], tokens)
    except (OSError, KeyError, TypeError, ValueError):
        return {}
    return {**({"tokens": tokens, "counted_files": sum(name in held for name in carry),
                "share_of_source": round(100 * sum(held.get(name, 0) for name in carry & source) / whole, 2) if whole else None,
                "by_reason": {reason: {"files": len(names), "tokens": sum(held.get(name, 0) for name in names)}
                              for reason, names in sorted(groups.items())},
                "repository_floor_percent": round(nothing["retained_percent"], 2),
                "repository_percent_at_target": round(at_target["retained_percent"], 2)} if carry else {}),
            # Counted only where every such file can be read under root: a tree that is the candidate's (a
            # job that rewrites in place) does not hold them, and "0 tokens" would be a wrong answer.
            **({"left_out_tokens": sum(held[name] for name in gone)} if gone and all(name in held for name in gone) else {})}


def _carried_by_file(plan, root):
    """{path: tokens} of the files the manifest of ``plan`` carries that can be counted under
    ``root`` (code_size.carried_tokens: text that is there as it was measured), whatever is
    selected; None where nothing can be counted (no tokenizer, nothing carried)."""
    from .code_size import carried_tokens
    counted = carried_tokens(root, plan.get("size_measurement"), set(manifest_carry(plan)), each=True)
    return counted["by_file"] if counted else None


def carried_overview(plan, root):
    """What a page that lets its reader change the selection needs to say how much is carried,
    for any selection: ``selected``, carried_report's answer for the selection of ``plan`` (the
    one the page opens with; no owner's note, since a page may be shared); ``by_file``, the
    tokens of each carried file of the manifest that can be counted; ``reasons``, the reason
    of each declared carried capability; and ``files``, each carried file of the manifest with
    the reason the manifest gives that file by itself (its ``carry_reasons``) and its tokens,
    where there are any: what a conversion's report says of them, for a page that reads that.
    With the plan's own lists (who owns which file, what the
    manifest carries) a page counts the rest: a carried file goes with a selection when a kept
    capability owns it or none does. None where the manifest carries nothing."""
    if not manifest_carry(plan):
        return None
    own = (plan.get("manifest") or {}).get("carry_reasons") or {}
    causes = (plan.get("manifest") or {}).get("carry_causes") or {}
    try:
        held = _carried_by_file(plan, root)
    except (OSError, KeyError, TypeError, ValueError):
        held = None
    return {"selected": carried_report(plan, root=root),
            **({"by_file": held} if held is not None else {}),
            "reasons": {entry["capability"]: entry["reason"]
                        for entry in (plan.get("manifest") or {}).get("carried_capabilities") or []},
            "files": [{"path": name, **({"tokens": held[name]} if held and name in held else {}),
                       **({"reason": own[name]} if name in own else {}),
                       **({"cause": causes[name]} if name in causes else {})} for name in manifest_carry(plan)]}


# The reason and the note of a capability that the owner of a review keeps as the original's on its page
# (owner_keeps): the owner's choice, like a path named after carry=, said in the review instead of at the entry.
OWNER_KEEPS = "owner_choice"
OWNER_KEEPS_NOTE = "Kept as the original's on the review page"


def owner_keeps(plan, names):
    """The manifest of ``plan`` with the capabilities ``names`` kept as the original's code by their
    owner's choice: what the owner of a review ticks on its page instead of naming paths after
    ``carry=`` when the run starts. A new manifest; ``plan`` is not changed.

    Every file of each named capability joins ``carry`` with the reason of an owner's choice
    (``carry_reasons``: OWNER_KEEPS), also a file that another capability maps too: the owner said
    that this code stays as it is, and the other capability is then written around it, as it is
    around a path named after ``carry=``. A named capability with no file left to write is
    declared (``carried_capabilities``, with OWNER_KEEPS_NOTE), so that a page, a receipt and a
    delivery say why it is kept; tests are still designed for it (REASONS). A capability the
    manifest lists as not in this edition (``dropped_capabilities``) and that has a file under
    what is carried now is taken off that list: a path under carry is never dropped, and its
    owner has just said that it stays.

    A name that is no capability of the plan is refused, and so is a list that would carry more
    files than a manifest may (MAX_CARRIED). A capability that maps no file (a group) changes
    nothing: its page names the capabilities under it. The manifest that comes back is planned
    like any other (plan_capabilities), which is where its paths are checked."""
    import copy

    nodes = {node["id"]: node for node in plan["capabilities"]}
    chosen = _strings(list(names), "carried")
    unknown = sorted(set(chosen) - set(nodes))
    if unknown:
        raise ValueError("Unknown capability: " + ", ".join(unknown[:5]))
    manifest = copy.deepcopy(plan["manifest"])
    carry = set(manifest.get("carry") or ())
    added = sorted({path for name in chosen for path in nodes[name].get("files") or ()} - carry)
    if not added:
        return manifest
    if len(carry) + len(added) > MAX_CARRIED:
        raise ValueError(f"Keeping these capabilities as the original's would carry {len(carry) + len(added):,} files, "
                         f"and a manifest carries at most {MAX_CARRIED:,}")
    carry |= set(added)
    manifest["carry"] = sorted(carry)
    manifest["carry_reasons"] = {**(manifest.get("carry_reasons") or {}), **dict.fromkeys(added, OWNER_KEEPS)}
    declared = {entry["capability"] for entry in manifest.get("carried_capabilities") or ()}
    whole = [name for name in sorted(chosen) if name not in declared and nodes[name].get("files")
             and not left_to_write(nodes[name]["files"], carry, plan.get("inventory"))]
    if whole:
        manifest["carried_capabilities"] = [*(manifest.get("carried_capabilities") or ()), *(
            {"capability": name, "reason": OWNER_KEEPS, "note": OWNER_KEEPS_NOTE} for name in whole)]
    if manifest.get("dropped_capabilities"):
        manifest["dropped_capabilities"] = [entry for entry in manifest["dropped_capabilities"]
                                            if not set(nodes.get(entry.get("capability"), {}).get("files") or ()) & carry]
    return manifest


def manifest_carry(plan):
    """The manifest's ``carry`` of ``plan`` as it was reviewed, whatever is selected: the files a
    size measurement of the original leaves out. What a candidate holds of them is carried_paths."""
    return sorted(name for name in (plan.get("manifest") or {}).get("carry") or () if isinstance(name, str))


def _carry(value, root=None, source=()):
    """The manifest's ``carry``: original files the verifier puts into every candidate byte for
    byte (a binary resource, a large data table, a native kernel), so no author writes them and
    they count on neither side of the size comparison. Sorted relative paths; with ``root`` each
    must be an ordinary file there and no test.

    ``source``: the production source of the plan's inventory. A file among it is no test, whatever
    its name: the inventory decided that (_test_file: a script called test_print_warnings.sh that
    no test runner collects is production source, and a capability owns it). Before, the name
    alone refused it here, so a capability that owns such a file could be kept as the original's
    in no way: with the file under carry the plan refused the file, and without it the capability
    was not wholly carried."""
    if value is None:
        return []
    if isinstance(value, list) and len(value) > MAX_CARRIED:
        # In its own words, with both numbers. Before, a list that was only too long was told to "list distinct
        # relative file paths", which it did.
        raise ValueError(f"Manifest carry names {len(value):,} files, and a manifest carries at most {MAX_CARRIED:,}")
    if (not isinstance(value, list) or len(set(map(str, value))) != len(value)
            or not all(isinstance(name, str) and name and not Path(name).is_absolute() and ".." not in Path(name).parts
                       and "\x00" not in name and Path(name).as_posix() == name for name in value)):
        raise ValueError("Manifest carry must list distinct relative file paths of the original")
    for name in value:
        if name not in source and classify(name) == "test":
            raise ValueError("Manifest carry cannot name a test file (tests stay the verifier's): " + name)
        # An ordinary file reached through no symbolic link: a link anywhere on the path could lead
        # the verifier to copy a file from outside the original into every candidate.
        if root is not None and (not (Path(root) / name).is_file()
                                 or (Path(root) / name).resolve() != Path(root).resolve() / name):
            from .repository import submodule_entries
            _no_submodule(name, submodule_entries(root))
            raise ValueError("Manifest carry names no ordinary file of the original: " + name)
    return sorted(value)


def _no_submodule(name, submodules):
    """Refuse the carried path ``name`` in its own words where it lies at or below one of the Git
    ``submodules`` of the original (their paths). A submodule is no file, so it cannot be carried,
    and need not be: every candidate keeps its entry at the commit the original pins it at."""
    held = next((entry for entry in sorted(submodules) if name == entry or name.startswith(entry + "/")), None)
    if held is not None:
        raise ValueError("Manifest carry names " + ("the Git submodule " if name == held else "a path inside the Git "
                         "submodule " + held + ": ") + name + ". A submodule is no file of the original and none of "
                         "its files is read; every candidate and the delivery keep its entry at the commit the "
                         "original pins it at whatever is selected, so leave the path out of carry")


# The manifest's directories outside the repository that its checks use where they run confined
# (check_sandbox): ``asset_directories`` are shown for reading only (model weights, data sets) and
# ``cache_directories`` may be written (a compile cache), each side of a comparison into a
# directory of its own. MAX_CHECK_DIRECTORIES of each kind at most.
CHECK_DIRECTORIES = ("asset_directories", "cache_directories")
MAX_CHECK_DIRECTORIES = 16


def _check_directories(manifest, root=None):
    """The manifest's ``asset_directories`` and ``cache_directories`` (CHECK_DIRECTORIES), each a
    sorted list of absolute directory paths, the kinds that name some: what the checks of the
    manifest see beside the tree they run in. They are part of the manifest, so of its digest,
    and of every check as it runs (capability_verification._all_checks): a changed list is a
    changed check, and a baseline captured with another list is none for it.

    A path is written as it is (absolute, no "." or ".." part, no trailing separator) and is not
    the top of the filesystem. Neither list names a directory that is, holds or lies in a
    directory of the other, or another of its own: a mount over a mount would decide by its order
    what a check sees. With ``root`` (a manifest being planned on this host) each must be a
    directory that is there and is its own real path (a link on the way could lead a mount
    anywhere), outside the repository and not around it: the tree a check runs in is the
    candidate's, and no declared directory may hold the original's."""
    found = {}
    for field in CHECK_DIRECTORIES:
        value = manifest.get(field)
        if value is None:
            continue
        if (not isinstance(value, list) or len(value) > MAX_CHECK_DIRECTORIES or len(set(map(str, value))) != len(value)
                or not all(isinstance(name, str) and name and "\x00" not in name and Path(name).is_absolute()
                           and str(Path(name)) == name and ".." not in Path(name).parts and len(Path(name).parts) > 1
                           for name in value)):
            raise ValueError("Manifest " + field + " must list at most " + str(MAX_CHECK_DIRECTORIES)
                             + " distinct absolute directory paths, each written without '..' and a trailing "
                             "separator, and none the top of the filesystem")
        if value:
            found[field] = sorted(value)
    every = [(Path(name), field) for field, names in found.items() for name in names]
    for index, (path, field) in enumerate(every):
        for other, kind in every[index + 1:]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise ValueError("Manifest " + field + " and " + kind + " name directories of which one holds the "
                                 "other: " + str(path) + ", " + str(other))
        if root is None:
            continue
        top = Path(root).resolve()
        if not path.is_dir() or Path(os.path.realpath(path)) != path:
            raise ValueError("Manifest " + field + " names no directory that is there and is its own real path (no "
                             "symbolic link on the way to it): " + str(path))
        if path.is_relative_to(top) or top.is_relative_to(path):
            raise ValueError("Manifest " + field + " names a directory inside the repository or around it: "
                             + str(path))
    return found


def _carried_in(snapshot, carry):
    """``carry`` checked against the reviewed snapshot of the original, not against what happens to
    be on disk: a file the snapshot leaves out (an ignored build product, private state) or records
    as a symbolic link is not part of what was reviewed, and is never carried into a candidate."""
    for name in carry:
        entry = snapshot["files"].get(name)
        if entry is None:
            _no_submodule(name, snapshot.get("submodules") or ())
        if entry is None or "symlink_target" in entry:
            raise ValueError("Manifest carry names no ordinary file of the reviewed original (a file that is "
                             "ignored, generated or reached through a symbolic link cannot be carried): " + name)
    return carry


def _closure(nodes, selected):
    selected = set(selected)
    queue = list(selected)
    while queue:
        node = nodes[queue.pop()]
        for key in node["depends_on"] + ([node["parent"]] if node["parent"] else []):
            if key not in selected:
                selected.add(key)
                queue.append(key)
    return selected


def _removal(nodes, selected, starting):
    removed = set(starting) & selected
    while True:
        more = {
            key
            for key in selected - removed
            if nodes[key]["parent"] in removed
            or any(dependency in removed for dependency in nodes[key]["depends_on"])
        }
        if not more:
            return removed
        removed.update(more)


def classify_checks(checks, kept):
    """A mixed-capability test needs adaptation, never a silent skip or a pass.

    One kind of check is retired where the selection leaves out any capability it declares: a
    check of the tests that a conversion recovered from a left-out check
    (recovered_tests.is_recovered_check). It declares the capabilities whose public names its
    tests use, so those tests use what the selection left out and are out of scope with it;
    nobody wrote the check, so nobody could adapt it, and held as a mixed check it would stop a
    job that its owner never asked to run it. The record of the original checks says that such
    a test is outside the selected scope (original_checks.outcome).

    A count check (count_checks) of a selected leaf is in a group of its own, COUNT, which the
    result has only when there is one: it runs wherever the retained checks run and is none of
    them, so whatever reads the retained checks for a capability's coverage, for a total or for
    an obligation does not find it."""
    from .recovered_tests import is_recovered_check

    kept = set(kept)
    result = {"retained": [], "retired": [], "needs_adaptation": []}
    for check in checks:
        caps = set(check["capabilities"])
        group = (
            "retained"
            if not caps or caps <= kept
            else "retired"
            if caps.isdisjoint(kept) or is_recovered_check(check)
            else "needs_adaptation"
        )
        if group == "retained" and check.get("count") is True:
            group = COUNT
        result.setdefault(group, []).append(check)
    return result


def _covers(selector, path):
    """Whether ``selector`` holds ``path``: a file or a directory of the repository, as a capability
    names its paths and a check its inputs (``.``, the whole of it; ``./data`` as ``data``)."""
    selector = selector[2:] if selector.startswith("./") else selector
    selector = selector.rstrip("/") or "/"
    return selector == "." or path == selector or path.startswith(selector + "/")


# Why the run of a selection uses a file (selection_use), in the words of a refusal that names the file
# (execution._require_readable): what the file is to the selection, and after the colon what clears it
# other than a repair. "kept" is followed by the capabilities.
USES = {
    "carried": "carried into every candidate: take it off the carry list",
    "carried_with": "kept as the original's with what the selection keeps: take it off the carry list, or leave out ",
    "test": "a test file, and every selection uses the tests",
    "dependency": "a dependency file, and every selection uses those",
    "unowned": "a file of no capability, which every selection keeps: give it to a capability outside the core",
    "kept": "a file of what the selection keeps: leave out ",
    "named": "named by a check that is not retired",
}


def selection_use(plan):
    """For the selection of ``plan``: why its run uses the file of a finding that stops only a
    reader using that file (repository.SELECTABLE), as ``(why, capabilities)``, or None where it
    does not use the file. ``why`` is a key of USES; ``capabilities`` are the kept capabilities
    that hold the file where that is why ("kept", and "carried_with" for a carried file of
    theirs), and empty otherwise.

    The run uses production source that the selection retains: a file of the inventory by the
    plan's own list (the files of the kept capabilities, and those no capability owns), and a file
    that is in no inventory because it could not be read (a link that leads nowhere) by the paths
    of the capabilities, unless every capability whose paths hold it is left out. It uses every
    test and dependency file: the tests are frozen whole, and which of them a check reads is not
    known before it runs. Of any other file it uses what a check that is not retired names, among
    its inputs, its test nodes or the words of its command.

    And it uses every file the verifier carries for this selection (carried_paths: the manifest's
    ``carry`` without the files of capabilities the selection leaves out): a carried file is in
    every candidate byte for byte, and a candidate's snapshot is judged for every file it holds.
    A carried file that does not parse would leave every comparison of the job unverified, so it
    is said here, before a job is started."""
    retained, removed = set(plan["selection"]["retained_files"]), set(plan["selection"]["removed"])
    carried = set(carried_paths(plan, measured=True))
    inventory = plan["inventory"]
    owned = {node["id"]: node.get("paths") or [] for node in plan["manifest"]["capabilities"]}
    named = {value.split("::", 1)[0] for group, checks in plan["checks"].items() if group != "retired"
             for check in checks
             for value in (*check.get("argv", ()), *check.get("inputs", ()), *check.get("test_nodes", ()))
             if isinstance(value, str) and value}

    def use(finding):
        path = finding.get("path")
        if not isinstance(path, str):
            return "tree", []
        if path in carried:
            # A carried file goes with the capabilities that hold it (carried_paths): one of a capability the
            # selection keeps is cleared by leaving that capability out too, and only one that no capability
            # holds is in every candidate whatever is selected.
            holders = sorted(({node["id"] for node in plan["capabilities"] if path in node["files"]}
                              | {key for key, paths in owned.items() if any(_covers(selector, path) for selector in paths)})
                             - removed)
            return ("carried_with", holders) if holders else ("carried", [])
        if path in inventory:
            if path not in retained:
                return None
            kept = sorted(node["id"] for node in plan["capabilities"]
                          if path in node["files"] and node["id"] not in removed)
            return ("kept", kept) if kept else ("unowned", [])
        if finding.get("kind") in {"test", "dependency"}:
            return finding["kind"], []
        if may_be_production(path):
            owners = {key for key, paths in owned.items() if any(_covers(selector, path) for selector in paths)}
            return ("kept", sorted(owners - removed)) if owners - removed else None if owners else ("unowned", [])
        return ("named", []) if any(_covers(value, path) for value in named) else None

    return use


def selection_uses(plan):
    """For the selection of ``plan``: the question whether its run uses the file of a finding that
    stops only a reader using that file (given to repository.blocking). selection_use says why."""
    use = selection_use(plan)
    return lambda finding: use(finding) is not None


def candidate_use(plan):
    """For a candidate of the original that ``plan`` was made of: why a finding of the candidate's
    snapshot that stops only a reader using its file (repository.SELECTABLE) stops a reader of the
    candidate, as a word, or None where it does not. It does not where it is the original's own:
    a finding the plan holds for the same file (``findings``, frozen_findings) which its selection
    does not use (selection_uses) and whose fingerprint the plan recorded (``sha256``:
    repository.collect_snapshot), where the candidate's finding has the same one. The original was
    frozen with that file as it is, and a candidate that left it alone is no less whole for it.

    Anything else stops, as it always did, and the word says for what: ``added`` (the plan holds no
    such finding about the file: the candidate made it), ``used`` (the plan's selection uses the
    file), ``changed`` (what the candidate's finding says was read is not what the plan recorded:
    another fingerprint, or one where the plan recorded that none is taken, or none where the plan
    has one), ``link_text`` (the plan recorded that no fingerprint is taken of the link, and none
    is of the candidate's: its text is absolute, leads out of the repository or passes another
    link) and ``earlier_plan`` (the plan does not say what was read: its finding has no ``sha256``
    at all, or it was saved before plans kept findings: its frozen measurement holds a warning of
    the snapshot, one more than the files the measurement itself could not measure, and the plan
    names no finding for it. A plan of a complete snapshot has no such warning, whatever its
    measurement could not measure, and a finding it does not hold is the candidate's)."""
    uses = selection_uses(plan)
    findings = plan.get("findings") or []
    own = {(finding.get("code"), finding.get("path")): finding for finding in findings
           if finding.get("code") in SELECTABLE and isinstance(finding.get("path"), str)}
    # The measurement warns once for each file it could not measure (code_size); a warning beyond those is
    # the snapshot's, which a plan of this version keeps as a finding.
    measured = plan.get("size_measurement") or {}
    unmeasured = sum(isinstance(entry, dict) and entry.get("category") == "unmeasured"
                     for entry in (measured.get("excluded_files") or {}).values())
    unnamed = not findings and len(measured.get("warnings") or []) > unmeasured

    def why(finding):
        original = own.get((finding.get("code"), finding.get("path")))
        if original is None:
            return "earlier_plan" if unnamed else "added"
        if uses(original):
            return "used"
        if "sha256" not in original:
            return "earlier_plan"
        if finding.get("sha256") != original["sha256"]:
            return "changed"
        return "link_text" if original["sha256"] is None else None

    return why


def candidate_uses(plan):
    """The question repository.blocking asks of a candidate's finding that stops only a reader
    using its file: whether it stops a reader of the candidate (candidate_use says why)."""
    why = candidate_use(plan)
    return lambda finding: why(finding) is not None


def held_findings(plan):
    """The findings of the plan's snapshot that its selection is held to (the plan's ``findings``,
    which a plan of a complete snapshot does not have): those that stop every reader, and those
    about a file the run of this selection uses (selection_uses). Where there is one, the plan is
    not ``complete``, and a review of the selection is refused with the file's name."""
    return blocking({"findings": plan.get("findings") or [], "complete": not plan.get("findings")}, selection_uses(plan))


def unused_lines(plan, shown=10):
    """What the plan's snapshot could not read or parse and its selection does not use, as one line
    for a reader (a review's receipt, a report's limitations), with the first ``shown`` files by
    name. No line where there is none."""
    held = {id(finding) for finding in held_findings(plan)}
    names = [finding["path"] for finding in plan.get("findings") or []
             if id(finding) not in held and finding.get("code") in SELECTABLE and isinstance(finding.get("path"), str)]
    if not names:
        return []
    return ["Not read or not parsed when the original was read, and no reason against this selection, which does "
            "not use %s: %s%s." % ("it" if len(names) == 1 else "them", ", ".join(names[:shown]),
                                   "" if len(names) <= shown else " and %d more" % (len(names) - shown))]


def require_reviewed_understanding(manifest):
    """What execution asks of a manifest that is bound to a structure index (its ``understanding``
    block): that the block is the reviewed manifest's own, which every block a bind writes is,
    and that the manifest has checks. A manifest without a block passes."""
    understanding = manifest.get("understanding")
    if understanding is None:
        return
    if understanding.get("review_status") != "owner_reviewed":
        raise ValueError(
            "The manifest's understanding block is not marked as its owner's reviewed manifest. "
            "Bind the manifest again (bind_understanding) before execution."
        )
    if not manifest.get("checks"):
        raise ValueError("Reviewed understanding needs explicit verification checks before execution")


def scope_preset_choices(manifest, preset, locked=None):
    """Presets choose scope; they never mutate the manifest's permanent foundations.

    Neither preset selects a capability the manifest lists as not in this edition
    (``dropped_capabilities``: its host found that nothing here can verify it), unless a pin or a
    required capability needs it: "all" is every capability of this edition. So the selection a
    review opens with, the one its page shows (viewer.js leaves the same capabilities unticked)
    and the one a Submit without a choice starts are one selection. Before, "all" selected the
    listed capabilities on the server and not on the page."""
    if not isinstance(preset, str) or preset not in {"core", "all"}:
        raise ValueError("scope_preset must be core or all")
    nodes = {node["id"]: {"parent": None, "depends_on": [], **node}
             for node in manifest["capabilities"]}
    pins = _strings([] if locked is None else locked, "locked")
    if any(key not in nodes for key in pins):
        raise ValueError("Unknown locked capability")
    # Validate references before traversing a caller-supplied graph.
    for node in nodes.values():
        if any(key not in nodes for key in node["depends_on"] +
               ([node["parent"]] if node["parent"] else [])):
            raise ValueError("Unknown capability dependency or parent")
    core = _closure(nodes, {key for key, node in nodes.items() if node.get("required")} | set(pins))
    declared = manifest.get("dropped_capabilities")
    listed = {entry.get("capability") for entry in (declared if isinstance(declared, list) else [])
              if isinstance(entry, dict) and isinstance(entry.get("capability"), str)}
    return {"locked": pins, "excluded": sorted(set(nodes) - core if preset == "core" else (listed & set(nodes)) - core)}


def _require_current_policy(mode, scope_policy, size_target_policy):
    """Plans rewrite an explicit scope toward an advisory size target; nothing else is planned."""
    if (mode, scope_policy, size_target_policy) != ("rewrite", "explicit", "advisory"):
        raise ValueError(
            "Plans rewrite an explicitly selected scope toward an advisory size target; "
            "legacy prune, all-capability and required-size plans must be replanned"
        )


def plan_capabilities(path, manifest, retain_percent=50, locked=None, excluded=None,
                      mode="rewrite", scope_policy="explicit", scope_preset=None,
                      _size_target_policy="advisory", _carry_follows_selection=True, _says_cut=True):
    """Choose a functional scope for rewriting, independently of the source target.

    ``mode``, ``scope_policy`` and ``_size_target_policy`` accept only their
    current values; legacy policies raise ValueError and must be replanned.
    Omitted exclusions select the core preset. ``_carry_follows_selection``: false
    for a plan that is made again for a job or a plan of an earlier version
    (carry_follows_selection), which carries every file of its manifest's list.
    ``_says_cut``: false for a plan that is made again for a job or a plan made before plans
    said how their scopes are cut (the plan's ``scopes``, _cut), which is cut as it was; the
    ``scopes`` of the plan in force for one that is made again for a job whose plan says it,
    which keeps that plan's rule and limit.
    """
    from .code_size import measure_code_size
    from .operations import operation_contract_digest

    _require_current_policy(mode, scope_policy, _size_target_policy)
    snapshot = collect_snapshot(path)
    inventory = _source_inventory(snapshot)
    size_measurement = measure_code_size(path, snapshot=snapshot, carried=_carried_in(
        snapshot, _carry(manifest.get("carry") if isinstance(manifest, dict) else None, None, inventory)))
    # Saved selections always carry explicit exclusion lists (including [] for
    # all). Never reinterpret them when regenerating a plan or resuming a job.
    preset = scope_preset if scope_preset is not None else ("core" if excluded is None else None)
    if preset is not None:
        normalized, _, _ = _normalize_manifest(manifest, Path(snapshot["root"]), inventory, True)
        choices = scope_preset_choices(normalized, preset, locked)
        excluded = sorted(set(choices["excluded"]) | set([] if excluded is None else
                                                        _strings(excluded, "excluded")))
    plan = _plan_from_inventory(
        snapshot["root"],
        manifest,
        inventory,
        snapshot["git_head"],
        snapshot["complete"],
        snapshot["warnings"],
        retain_percent,
        locked,
        excluded,
        validate_paths=True,
        size_measurement=size_measurement,
        findings=frozen_findings(snapshot),
        file_imports=_file_imports(snapshot, inventory),
        carry_follows_selection=_carry_follows_selection,
        scopes=_cut(snapshot, inventory, _says_cut if isinstance(_says_cut, dict) else None) if _says_cut else None,
    )
    if "understanding" in plan["manifest"]:
        from .understanding import validate_understanding_source

        validate_understanding_source(path, plan["manifest"]["understanding"], snapshot)
    return {**plan, "operation_contract_digest": operation_contract_digest()}


def frozen_findings(snapshot):
    """What ``snapshot`` is incomplete for, as a plan keeps it: each blocking finding's code, path,
    kind and words (repository.blocking), and the fingerprint of its file where the snapshot
    recorded one (``sha256``: of a finding that stops only a reader using the file), by which a
    candidate's finding is held to the original's (candidate_uses). An empty list for a complete
    snapshot."""
    return [{key: finding.get(key) for key in ("code", "path", "kind", "message")} | {"blocking": True}
            | ({"sha256": finding["sha256"]} if "sha256" in finding else {})
            for finding in blocking(snapshot)]


def replan(plan, root=None, manifest=None, **frozen):
    """Recompute a saved plan from its own frozen inputs; arguments replace some of them."""
    inputs = {
        "git_head": plan["git_head"], "complete": plan["complete"], "warnings": plan["warnings"],
        "retain_percent": plan["retain_percent"], "locked": plan["locked"],
        "excluded": plan["excluded"], "mode": plan.get("mode"),
        "scope_policy": plan.get("scope_policy"), "size_measurement": plan.get("size_measurement"),
        "size_target_policy": plan.get("source_budget", {}).get("policy"), "findings": plan.get("findings"),
        # The import table is a frozen input like the measurement: a plan that carries one is recomputed
        # with it, and a plan saved before plans carried one is recomputed without, as it was saved.
        "file_imports": plan.get("file_imports"),
        # And so is what "carried" means: a plan saved before carried files followed the selection is
        # recomputed as it was saved, with every carried file in every candidate.
        "carry_follows_selection": carry_follows_selection(plan),
        # And how the scopes are cut: a plan saved before plans said so is recomputed without, and cut as it was.
        "scopes": plan.get("scopes"),
    }
    return _plan_from_inventory(plan["root"] if root is None else root,
                                plan["manifest"] if manifest is None else manifest,
                                plan["inventory"], **{**inputs, **frozen})


def _scope_freezes(manifest, files, kept):
    """Refuse a needed_by_scope declaration that would freeze code the selection rewrites: a file of a
    selected capability declared so (every file of it is under carry) that another selected capability
    owns too, which the manifest does not declare carried itself. Carrying that file keeps it the
    original's in every candidate, so the other capability (the scope itself) would no longer be
    rewritten there, wholly or in part, and a receipt would list it as kept because the scope needs
    it. Checked here, where the selection is known: a declared capability that the selection leaves
    out carries nothing (carried_paths), and whether the other owner is selected is the selection's.
    A scope check's closing names such a capability under ``shared``: it is kept selected instead."""
    declared = {entry["capability"]: entry["reason"] for entry in manifest.get("carried_capabilities") or ()}
    for name in sorted(key for key, reason in declared.items() if reason == NEEDED_BY_SCOPE and key in kept):
        mine = set(files[name])
        others = sorted(key for key in kept if key != name and key not in declared and mine & set(files[key]))
        if others:
            shared = sorted(mine & set().union(*(set(files[key]) for key in others)))
            raise ValueError("Manifest carried_capabilities names " + name + " with the reason " + NEEDED_BY_SCOPE
                             + ", and the selected " + ", ".join(others[:5]) + (" (and %d more)" % (len(others) - 5)
                                                                              if len(others) > 5 else "")
                             + " also own" + ("s" if len(others) == 1 else "") + " " + ", ".join(shared[:3])
                             + (" and %d more files" % (len(shared) - 3) if len(shared) > 3 else "")
                             + ": carrying it would keep code the selection rewrites as the original's. Keep " + name
                             + " selected instead (a scope check's closing lists it under shared)")


def _plan_from_inventory(
    root,
    manifest,
    inventory,
    git_head=None,
    complete=True,
    warnings=None,
    retain_percent=50,
    locked=None,
    excluded=None,
    *,
    validate_paths=False,
    mode="rewrite",
    scope_policy="explicit",
    size_measurement=None,
    size_target_policy="advisory",
    findings=None,
    file_imports=None,
    carry_follows_selection=True,
    scopes=None,
):
    """Recompute an explicit rewrite scope from frozen source facts and token counts.

    Only public planning validates live paths. Scoped verification uses its fixed
    original inventory; this helper does not consult an edited target tree.

    ``findings`` are what the snapshot was incomplete for, as data (frozen_findings), where it
    was: the plan keeps them, and its ``complete`` is then decided for its selection
    (held_findings) and no longer by ``complete``, the snapshot's own answer for every reader. A
    plan of a complete snapshot is given none and has no such key, like every plan saved before
    findings were recorded.

    ``file_imports`` (_file_imports) is carried as it is given: only public planning
    reads the source it comes from, and a plan made without it has no such key. So is
    ``scopes`` (_cut); a plan that carries it warns of the capabilities that build on each
    other in a circle, which the order of the manifest then orders (scopes.circles).
    """
    from .code_size import validate_measurement

    _require_current_policy(mode, scope_policy, size_target_policy)
    if isinstance(retain_percent, bool) or not isinstance(retain_percent, (int, float)):
        raise ValueError("retain_percent must be a finite number between 0 and 100")
    if not math.isfinite(retain_percent) or not 0 <= retain_percent <= 100:
        raise ValueError("retain_percent must be a finite number between 0 and 100")
    if retain_percent == 0:
        raise ValueError("A rewrite source target must be greater than 0 percent")
    if size_measurement is None:
        raise ValueError("Plans need a frozen token measurement; replan legacy line-count evidence")
    validate_measurement(size_measurement)
    complete = complete and size_measurement["complete"]
    warnings = list(dict.fromkeys([*(warnings or []), *size_measurement["warnings"]]))
    token_inventory = size_measurement["inventory"]
    configuration_tokens = size_measurement["configuration_tokens"]
    source_tokens = {name: token_inventory.get(name, {}).get("tokens", 0) for name in inventory}
    manifest, files, depths = _normalize_manifest(manifest, Path(root), inventory, validate_paths)
    nodes = {node["id"]: node for node in manifest["capabilities"]}
    locked = _strings([] if locked is None else locked, "locked")
    excluded = _strings([] if excluded is None else excluded, "excluded")
    if any(key not in nodes for key in locked + excluded):
        raise ValueError("Unknown locked or excluded capability")
    protected_nodes = _closure(
        nodes, {key for key, n in nodes.items() if n["required"]} | set(locked)
    )
    removed = _removal(nodes, set(nodes), set(excluded))
    if removed & protected_nodes:
        # Named, in the plan's order (the first ten): before, the sentence did not say which capability conflicts.
        conflicts = [key for key in nodes if key in removed & protected_nodes]
        raise ValueError("Exclusion conflicts with a core/locked capability or its dependency: " + ", ".join(conflicts[:10])
                         + (" and %d more" % (len(conflicts) - 10) if len(conflicts) > 10 else ""))
    kept = set(nodes) - removed
    _scope_freezes(manifest, files, kept)
    protected_files = set(inventory) - set().union(*map(set, files.values()))
    retained_files = protected_files | set().union(*(set(files[key]) for key in kept))
    # A carried file follows its capability: one that only capabilities the selection leaves out own is no
    # part of this edition and is not carried into it (carried_paths). Named here, beside the selection, and
    # only where there is one, so that a plan of a selection that leaves no carried file out reads as before.
    # Not in a plan that is made again as an earlier version made it (carry_follows_selection).
    carry_left_out = (_left_with_capabilities(manifest.get("carry") or (), files, removed, retained_files,
                                              {key: node.get("paths") or () for key, node in nodes.items()})
                      if carry_follows_selection else [])
    total = sum(item["lines"] for item in inventory.values())
    lines = sum(inventory[name]["lines"] for name in retained_files)
    budget_total = size_measurement["total_tokens"]
    tokens = sum(source_tokens[name] for name in retained_files) + configuration_tokens
    selection = {
        "kept": sorted(kept),
        "removed": sorted(set(nodes) - kept),
        "retained_files": sorted(retained_files),
        "source_lines": lines,
        "source_files": len(retained_files),
        "retained_percent": 100 * tokens / budget_total if budget_total else 100.0,
        "removed_now": sorted(removed),
        "reason": "Selected capabilities are fixed; the source target applies only to their new implementation",
        "source_tokens": tokens - configuration_tokens,
        "configuration_tokens": configuration_tokens,
        "total_tokens": tokens,
        "source_retained_percent": 100 * lines / total if total else 100.0,
        **({"carry_left_out": carry_left_out} if carry_left_out else {}),
    }
    check_scope = classify_checks(manifest["checks"], selection["kept"])
    # A pinned check is no check of its capabilities' own: a leaf that has only such checks stays unverified.
    covered = set().union(*(set(check["capabilities"]) for check in check_scope["retained"]
                            if not check.get("pinned")))
    result = {
        "schema_version": 1,
        "operation": "capability_plan",
        "status": "rewrite_planned",
        "mode": "rewrite",
        "name": manifest["name"],
        "goal": manifest["goal"],
        "root": str(root),
        "git_head": git_head,
        "complete": complete,
        "warnings": warnings,
        "manifest": manifest,
        "manifest_sha256": digest(manifest),
        "inventory": inventory,
        "capabilities": [
            {
                **node,
                "depth": depths[node["id"]],
                "files": files[node["id"]],
                "own_lines": sum(inventory[p]["lines"] for p in files[node["id"]]),
                "own_tokens": sum(source_tokens[p] for p in files[node["id"]]),
            }
            for node in manifest["capabilities"]
        ],
        "baseline": {
            "source_files": len(inventory), "source_lines": total,
            "source_tokens": size_measurement["source_tokens"],
            "configuration_tokens": configuration_tokens, "total_tokens": budget_total,
            "tokenizer": size_measurement["tokenizer"], "metric": "tokens",
            "complete": size_measurement["complete"],
        },
        "protected_files": sorted(protected_files),
        "retain_percent": retain_percent,
        "locked": sorted(locked),
        "excluded": sorted(excluded),
        "steps": [selection],
        "selection": {**selection, "step": 0},
        "minimum": {key: selection[key] for key in (
            "source_lines", "retained_percent", "kept", "source_tokens", "configuration_tokens",
            "total_tokens", "source_retained_percent")},
        "checks": check_scope,
        # A graph-contract manifest's internal capabilities have no check of their own: they are reached
        # through the external contract and hold when the job's checks do (capability_verification).
        "unverified_capabilities": sorted(
            key for key in selection["kept"] if files[key] and key not in covered
            and key not in set(graph_contract.internal(manifest))
        ),
        "limitations": [
            "The host agent authored the capability hierarchy and dependencies; nanolize does not infer importance scores.",
            "The budget sums independently tokenized raw decoded source and configuration/resource texts with the frozen tokenizer; LOC is informational. Incomplete counts are observed subtotals, never budget acceptance.",
            "Source mappings describe original ownership; they do not predict rewritten size.",
            "Rewrite execution requires every source file to be mapped; overlapping paths do not claim duplicate savings.",
            "Runtime imports, registration and shared resources need review beyond static file mapping.",
            "Selected means retained, not verified. Checks are explicit groups, not counts of individual unit cases.",
            "A plan never modifies target source or executes checks.",
            "Every selected capability remains required. Scope changes only through explicit graph choices, never through the source target.",
            "The graph guides an independent implementation. The original inventory is a measurement baseline, not an estimate of the rewritten size.",
            "Target attainability is unknown until implementation and verification; report unmet budgets without silently reducing scope.",
            "Preservation of selected functionality is a requirement, not a claim of semantic equivalence from a graph or passing tests.",
            "Unmapped configuration and runtime text resources remain protected in every scope estimate; final verification counts all rewritten source and configuration regardless of graph mapping.",
            "Only unchanged original tests, documentation, launcher configuration and binary assets retain exclusions. New or changed text counts regardless of its filename; unsupported new binary resources make the budget unverified.",
            "The size target guides initial rewriting. Passing behavior and installation may require more code; a measured target miss does not trigger size-only retries or block delivery.",
        ],
        "source_budget": {
            "kind": "rewrite_target", "target_percent": retain_percent,
            "target_lines": total * retain_percent / 100, "actual_lines": None,
            "metric": "tokens", "tokenizer": size_measurement["tokenizer"],
            "baseline_tokens": budget_total,
            "target_tokens": math.floor(budget_total * retain_percent / 100),
            "estimate_only": True, "policy": "advisory",
        },
        "size_measurement": size_measurement,
        "protected_configuration_files": sorted(
            name for name, item in token_inventory.items() if item["category"] == "configuration"
        ),
        "scope_policy": "explicit",
    }
    # The plan holds no list of the files that other tools run or obey (discover_capabilities has it,
    # tool_files): a saved plan is recomputed from its frozen inputs and has to equal what was saved
    # (capability_verification.load_frozen_baseline, knowledge._validated_plan), so a key that plans
    # saved earlier lack would end the loading of every baseline captured before it.
    if findings:
        # Decided for this selection: by the findings that stop every reader, and by those about a file
        # the selection's run uses. The size measurement speaks for itself, as it always did.
        result["findings"] = findings
        result["complete"] = size_measurement["complete"] and not held_findings(result)
    # What the host left out before the review for want of verification, as the selection has it: a
    # function of the manifest and the selection, so a saved plan equals its recomputation, and only a
    # manifest that names such capabilities gives the key (no plan saved before has it).
    if manifest.get("dropped_capabilities"):
        result["dropped_capabilities"] = dropped_report(result)
    # The import table is such a key, so it is one of the frozen inputs (replan): a plan saved without it
    # is recomputed without it and equals what was saved.
    if file_imports is not None:
        _require_file_imports(file_imports, inventory)
        result["file_imports"] = file_imports
    if scopes is not None:
        from .scopes import circles
        _require_cut(scopes, inventory)
        result["scopes"] = scopes
        # Before, such a manifest was cut without a word: the first of a circle in the manifest's order was
        # written first, and what it builds on in a later scope was not named.
        result["warnings"] = list(dict.fromkeys([*warnings, *(
            "These capabilities build on each other in a circle (parent, depends_on; capabilities that share a "
            "file count as one), so the manifest's order decides which of them is written first: " + ", ".join(circle)
            for circle in circles(result))]))
    if manifest.get(dependencies.FIELD):
        result["limitations"].append(
            "Every check finds what an install left outside the repository at its path of the tree it runs in ("
            + ", ".join(entry["path"] for entry in manifest[dependencies.FIELD][:5])
            + ("" if len(manifest[dependencies.FIELD]) <= 5 else " and %d more" % (len(manifest[dependencies.FIELD]) - 5))
            + "): the manifest's dependency_directories, which planning fills from the Node environment its checks "
            "run with where the manifest states none.")
    if "understanding" in manifest:
        result["understanding"] = manifest["understanding"]
        result["limitations"].append(
            "The relationships between capabilities are references found in the original's source by a structure "
            "index: planning information, not behavioral proof. Source ownership, the required core, dependencies "
            "and checks are the manifest's own, and files the index does not cover may hold references it does "
            "not show."
        )
    return result
