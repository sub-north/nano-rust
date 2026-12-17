# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Propose and create an isolated test environment for a target Python repository.

Proposal is static: it reads pyproject.toml, tox.ini, setup.cfg and requirement
files as data and never runs setup.py, tox, nox or any repository command.
Preparation is an explicitly authorized operation: it creates a new venv outside
the repository, installs only the caller-reviewed requirement strings with pip,
records the exact resulting package set, and keeps the target project itself out
of the environment so checks import the checkout under test. Package installation
runs third-party build code with the caller's permissions; it is not a sandbox.

An installation can take longer than a tool call may (in one run 1,898 seconds,
ended at its client's limit of 30 minutes), so it runs in a detached worker
process and a call returns the preparation's progress: the directory holds the
record of the preparation that runs or ran last, and the same call again names
the same preparation. An environment this tool created takes additions (a host
finds what is missing by running the checks), each recorded in the receipt with
its requirements and package indexes and followed by the isolation check.
"""

from __future__ import annotations

import configparser
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import urlsplit, urlunsplit

from .execution_backends import (FileLocksUnsupported, file_lock, machine, process_identity, process_matches,
                                 require_file_locks, terminate_owned_processes)
from .records import digest, read_json
from .runtime_guard import inherited
from .verification import _require_execution

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_REQUIREMENTS = 200
DEFAULT_TIMEOUT = 3600  # seconds the installation of one environment may take in all: its creation and every addition
MAX_TIMEOUT = 7200
MAX_ADDITIONS = 3  # the rounds of "try, add what is missing" that one environment takes
MIN_ADDITION_SECONDS = 120  # an environment with less of its time left takes no addition: it would only be cut off
MAX_EXTRA_INDEXES = 8
PIP_DEFAULT_INDEX = "https://pypi.org/simple"  # where pip looks when nothing names a primary index
MODES = ("create", "add", "status")
ECOSYSTEMS = ("python", "node")  # what an environment is made for: a venv with pip, or a Node (node_environment)
# The files of an environment's directory beside the venv: the receipt, the record of the preparation that runs
# or ran last, the lock that a claim of one is made under, the installer's output and the resolved packages.
RECEIPT, STATUS, CLAIM = "nanolize-environment.json", "nanolize-environment.status.json", "nanolize-environment.lock"
LOG, LOCK = "nanolize-environment.log", "requirements.lock.txt"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
LAUNCH_SECONDS = 30  # a claimed preparation whose worker has not put its name on the record by then is lost
LOCK_SECONDS = 30  # the most a caller waits for the directory's lock, which is held for a few file operations
ELSEWHERE_SECONDS = 1800  # past its installer's limit, before a reader on another machine calls a preparation lost
POLL_SECONDS = 0.2
TAIL_BYTES, TAIL_LINES, TAIL_LINE = 16 * 1024, 20, 300  # what a progress answer shows of the installer's output
CUT_OFF = frozenset({"preparation_interrupted", "preparation_error"})  # why a receipt failed without pip ending
TEST_GROUPS = {"test", "tests", "testing", "dev", "develop", "development", "check", "checks", "ci"}
NOT_PACKAGES = {"test", "tests", "testing", "doc", "docs", "example", "examples", "benchmark", "benchmarks",
                "script", "scripts", "build", "dist", "tools", "src"}
REQUIREMENT_FILES = ("requirements-test.txt", "requirements_test.txt", "test-requirements.txt",
                     "test_requirements.txt", "requirements-dev.txt", "requirements_dev.txt",
                     "dev-requirements.txt", "requirements/test.txt", "requirements/tests.txt",
                     "requirements/dev.txt", "tests/requirements.txt", "requirements.txt")
ENVIRONMENT_ALLOWLIST = (
    "PATH", "HOME", "USERPROFILE", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR",
    "LANG", "LC_ALL", "LC_CTYPE", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST", "PIP_CERT", "PIP_CONFIG_FILE",
)
_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_REQUIREMENT = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*"          # distribution name
    r"(\[[A-Za-z0-9._,\s-]*\])?"            # extras
    r"\s*(\(?\s*(===|==|!=|~=|<=|>=|<|>)[^;@]*\)?)?"  # version specifiers
    r"\s*(@\s*(git\+https|git\+ssh|https)://\S+)?"   # direct reference
    r"\s*(;.+)?$")                          # environment marker
_URL = re.compile(r"^(git\+https|git\+ssh|https)://[^\s;]+$")
# The characters of an index URL. The lock file names the indexes, and pip reads that file as a requirements
# file: there it expands ${NAME} from the reader's environment, joins a line that ends in a backslash with the
# next one, and splits an option's line as a shell does (quotes), so none of those characters is taken.
_INDEX_URL = re.compile(r"[A-Za-z0-9._~:/\[\]%+=,;@-]+\Z")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _read_text(path):
    if not path.is_file() or path.is_symlink():
        return None
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name} exceeds the {MAX_FILE_BYTES} byte limit")
    return path.read_text(encoding="utf-8", errors="replace")


def _inside(root, path):
    try:
        return path.resolve().is_relative_to(root)
    except OSError:
        return False


class _Collector:
    """Collect requirement strings with their sources, deduplicated by text."""

    def __init__(self, root):
        self.root = root
        self.sources, self.notes = [], []
        self.test, self.conditional, self.other_groups, self.commands = {}, [], {}, []

    def source(self, path):
        name = path.relative_to(self.root).as_posix()
        if name not in self.sources:
            self.sources.append(name)
        return name

    def add_test(self, requirement, source):
        self.test.setdefault(requirement, [])
        if source not in self.test[requirement]:
            self.test[requirement].append(source)


def _requirement_lines(collector, path, seen, depth=0):
    """Read a requirements file; options and local paths are reported, not followed blindly."""
    text = _read_text(path)
    if text is None or depth > 5 or path in seen:
        return []
    seen.add(path)
    source = collector.source(path)
    values = []
    for raw in text.splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r ", "--requirement ", "-r\t")):
            target = (path.parent / line.split(None, 1)[1].strip()).resolve()
            if _inside(collector.root, target):
                values.extend(_requirement_lines(collector, target, seen, depth + 1))
            continue
        if line.startswith("-"):
            collector.notes.append(f"{source}: option line not used: {line[:80]}")
            continue
        values.append((line, source))
    return values


def _tox_section_values(parser, section, key, depth=0):
    if depth > 5 or not parser.has_option(section, key):
        return []
    lines = []
    for raw in parser.get(section, key).splitlines():
        line = raw.strip()
        reference = re.fullmatch(r"\{\[([^\]]+)\]([A-Za-z0-9_]+)\}", line)
        if reference:
            lines.extend(_tox_section_values(parser, reference.group(1), reference.group(2), depth + 1))
        elif line and not line.startswith("#"):
            lines.append(line)
    return lines


def _read_tox(collector, text, source):
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read_string(text)
    except configparser.Error as error:
        collector.notes.append(f"{source}: tox configuration not parsed ({type(error).__name__})")
        return
    if not parser.has_section("testenv"):
        return
    for line in _tox_section_values(parser, "testenv", "deps"):
        factor = re.fullmatch(r"([A-Za-z0-9_.,{}!-]+):\s*(.+)", line)
        if factor and not re.match(r"^(git\+|https?)", line):
            collector.conditional.append({"requirement": factor.group(2).strip(), "condition": factor.group(1),
                                          "source": source})
        elif line.startswith("-r"):
            target = (collector.root / line[2:].strip()).resolve()
            if _inside(collector.root, target):
                for requirement, origin in _requirement_lines(collector, target, set()):
                    collector.add_test(requirement, origin)
        elif line.startswith("-") or line.startswith("{"):
            collector.notes.append(f"{source}: tox deps line not used: {line[:80]}")
        else:
            collector.add_test(line, source + " [testenv] deps")
    for line in _tox_section_values(parser, "testenv", "commands"):
        collector.commands.append({"source": source + " [testenv] commands", "command": line[:300]})


def _dependency_group(groups, name, depth=0):
    values = []
    for item in groups.get(name, []) if depth < 5 else []:
        if isinstance(item, str):
            values.append(item)
        elif isinstance(item, dict) and isinstance(item.get("include-group"), str):
            values.extend(_dependency_group(groups, item["include-group"], depth + 1))
    return values


def _top_level_modules(root, project_name):
    names = set()
    for base in (root, root / "src"):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if (child.is_dir() and (child / "__init__.py").is_file() and child.name.isidentifier()
                    and child.name.lower() not in NOT_PACKAGES):
                names.add(child.name)
    if project_name:
        candidate = _normalize(project_name).replace("-", "_")
        if candidate.isidentifier() and (names == set() or candidate in names):
            names.add(candidate)
    return sorted(names)


# What declares a project of another ecosystem, by the name of the file. It is read as data, like the
# Python files a proposal reads, and looked for at the root and up to MANIFEST_DEPTH directories below it.
_MANIFESTS = {"package.json": "node", "Cargo.toml": "rust", "go.mod": "go", "pom.xml": "java",
              "build.gradle": "java", "build.gradle.kts": "java", "CMakeLists.txt": "cmake"}
_NODE_LOCKS = (("pnpm", "pnpm-lock.yaml"), ("yarn", "yarn.lock"), ("npm", "package-lock.json"),
               ("npm", "npm-shrinkwrap.json"), ("bun", "bun.lockb"), ("bun", "bun.lock"))
_NODE_VERSION_FILES = (".nvmrc", ".node-version")
_PYTHON_SUFFIXES = frozenset({".py", ".pyi"})
MANIFEST_DEPTH = 2
MAX_ECOSYSTEMS = 20
MAX_LISTED_FILES = 200000  # of the files Git holds, read to count the source by language
MAX_SCRIPT = 500           # characters kept of a script a manifest declares


def _held_files(root):
    """The files of the project at ``root`` as paths from it: the ones Git holds, or for a folder Git
    cannot be asked about the ones found by walking it. Without those below a directory that is never
    inspected, and no more than MAX_LISTED_FILES."""
    from .repository import is_skipped_dir, run_git

    names = None
    try:
        listed = run_git(root, "ls-files", "-z", timeout=120)
        if not listed.returncode:
            names = [os.fsdecode(name) for name in listed.stdout.split(b"\0") if name]
    except (OSError, subprocess.SubprocessError):
        pass
    if names is None:
        names = []
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(name for name in dirs if not is_skipped_dir(name))
            names += [(Path(directory) / name).relative_to(root).as_posix() for name in sorted(files)]
            if len(names) > MAX_LISTED_FILES:
                break
    return [name for name in names[:MAX_LISTED_FILES] if not any(is_skipped_dir(part) for part in Path(name).parts)]


def _languages(names, declared):
    """What the source of the project is written in, counted over the files ``names`` by their suffixes
    (repository.SOURCE_SUFFIXES, tests included): how many are Python, how many another language, and the
    most frequent suffixes. ``python_project`` says whether Python is what the project is written in:
    there is Python source, and either the project declares a Python package (``declared``: a project name
    or a setup.py) or no other language has more files. It is decided by the source and not by a
    metadata file: a linter's pyproject.toml or a requirement file for the documents makes no Python
    project, and Python files without any metadata are one."""
    from .repository import SOURCE_SUFFIXES

    counts = {}
    for name in names:
        suffix = Path(name).suffix.lower()
        if suffix in SOURCE_SUFFIXES:
            counts[suffix] = counts.get(suffix, 0) + 1
    python = sum(count for suffix, count in counts.items() if suffix in _PYTHON_SUFFIXES)
    other = sum(counts.values()) - python
    return {"python_project": python > 0 and (declared or python >= other),
            "python_source_files": python, "other_source_files": other,
            "by_suffix": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:8])}


def _node_project(root, manifest, workspace=None):
    """What the package.json at ``manifest`` (a path from ``root``) and the files beside it say of how the
    project is installed and tested. Every value is repository data: nothing of it is run, and a script is
    a string to show, cut to MAX_SCRIPT characters. ``problems`` names what could not be read as it is.
    ``workspace`` is the entry of a package above it that declares workspaces: a package without a lock
    file of its own is then installed with that one (``installed_with`` names its manifest)."""
    directory = (root / manifest).parent
    entry, problems = {}, []
    try:
        text = _read_text(root / manifest)
        data = json.loads(text) if text is not None else {}
    except ValueError as error:
        data = {}
        problems.append(manifest + " was not read: " + (str(error)[:120] if "limit" in str(error)
                                                         else "it does not parse as JSON"))
    data = data if isinstance(data, dict) else {}
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    engines = data.get("engines") if isinstance(data.get("engines"), dict) else {}
    locks = [(tool, name) for tool, name in _NODE_LOCKS if (directory / name).is_file()]
    declared = data.get("packageManager") if isinstance(data.get("packageManager"), str) else None
    named = re.fullmatch(r"(npm|pnpm|yarn|bun)@(\d+)[0-9A-Za-z.+_-]*", declared or "")
    tools = sorted({tool for tool, _ in locks})
    manager = named.group(1) if named else tools[0] if len(tools) == 1 else None
    if declared and not named:
        problems.append("packageManager is not a name and a version this version reads: " + declared[:80])
    if len(tools) > 1:
        problems.append("lock files of several package managers lie beside " + manifest + ": "
                        + ", ".join(name for _, name in locks))
    if named and tools and manager not in tools:
        problems.append("packageManager names " + manager + " and the lock file beside it is " + locks[0][1])
    locked = any(tool == manager for tool, _ in locks)
    if workspace is not None and not locks:
        entry["installed_with"] = workspace["manifest"]
        manager, locked = workspace["package_manager"], True
    if manager is None and not locks:
        manager = "npm"  # what a package.json alone is installed with
    if manager and not locked:
        problems.append("no lock file of " + manager + " lies beside " + manifest + ": an installation is not "
                        "reproducible")
    modern_yarn = bool(named and manager == "yarn" and int(named.group(2)) >= 2) or (directory / ".yarnrc.yml").is_file()
    install = None if "installed_with" in entry else {
               "npm": "npm ci" if locked else "npm install",
               "pnpm": "pnpm install --frozen-lockfile" if locked else "pnpm install",
               "yarn": ("yarn install --immutable" if modern_yarn else "yarn install --frozen-lockfile") if locked
                       else "yarn install",
               "bun": "bun install --frozen-lockfile" if locked else "bun install"}.get(manager)
    versions = {"engines": engines["node"]} if isinstance(engines.get("node"), str) else {}
    for name in _NODE_VERSION_FILES:
        try:
            text = _read_text(directory / name)
        except ValueError:
            text = None
        if text and text.strip():
            versions[name] = text.strip().splitlines()[0][:40]
    test = scripts.get("test") if isinstance(scripts.get("test"), str) else None
    entry.update(package_manager=manager, package_manager_declared=declared[:80] if declared else None,
                 lock_files=[name for _, name in locks], install=install, node_version=versions,
                 test_script=test[:MAX_SCRIPT] if test else None,
                 workspaces="workspaces" in data or (directory / "pnpm-workspace.yaml").is_file())
    if problems:
        entry["problems"] = problems
    return entry


def _other_ecosystems(root, names):
    """The projects of other ecosystems that the files ``names`` declare: one entry for each manifest at
    the root or up to MANIFEST_DEPTH directories below it, the root's first, with the path of the file
    that says so (``manifest``). A Node project also says how it is installed and tested (_node_project)."""
    from .repository import in_test_directory

    manifests = sorted((name for name in names
                        if Path(name).name in _MANIFESTS and len(Path(name).parts) <= MANIFEST_DEPTH + 1
                        and not in_test_directory(name)),
                       key=lambda name: (len(Path(name).parts), name))
    found = []
    for manifest in manifests[:MAX_ECOSYSTEMS]:
        entry = {"name": _MANIFESTS[Path(manifest).name], "manifest": manifest}
        if entry["name"] == "node":
            above = next((other for other in found if other["name"] == "node" and other.get("workspaces")
                          and Path(manifest).parent.is_relative_to(Path(other["manifest"]).parent)), None)
            entry.update(_node_project(root, manifest, above))
        found.append(entry)
    return found


PREPARE_PYTHON = ("Review suggested_requirements: keep what the project needs to run (runtime_dependencies, "
                  "and of other_groups and conditional_dependencies what the selected features import, such as "
                  "a GPU build) and the test tools; drop coverage upload tools and notebook validators. Then "
                  "call prepare_test_environment with explicit authorization, and add what a trial of the "
                  "checks shows to be missing with mode=\"add\".")
NOTHING_TO_PREPARE = ("Nothing to prepare: the project holds no Python source and no Node project at its root, so "
                      "prepare_test_environment makes no environment for it. Its checks are the ones the host "
                      "declares in the manifest, run with the project's own toolchain, with a preparation recipe "
                      "that installs what they need (notes).")
PREPARE_NODE = ("Call prepare_test_environment with ecosystem=\"node\", an output_dir of its own and explicit "
                "authorization: it makes a Node that satisfies the project and installs the lock file once "
                "(node.environment says from what). Nothing is reviewed or added for it: what it holds is what "
                "the lock file names. Its receipt holds the checks for the manifest (capability_manifest), and "
                "node.installation the steps that install the package.")
GIT_DEPENDENCIES = (" The project fetches a dependency from Git (node.environment.git_dependencies): the call "
                    "also needs git_dependencies=true, which lets such a package run its own prepare script.")
NODE_REFUSED = ("No environment can be prepared: the project holds no Python source, and no Node environment can "
                "be made from the Node project at its root (node.refused says why). Until that is resolved its "
                "checks are the ones the host declares in the manifest, with a preparation recipe that installs "
                "what they need.")
ALSO_NODE = (" The Node project at the root gets an environment of its own beside that one: call "
             "prepare_test_environment once more with ecosystem=\"node\" and another output_dir "
             "(node.environment says from what it is made).")


def _next_step(no_python, node, names):
    """What a proposal tells its host to do next, by what the project is.

    A project with Python source reads the step it always read (PREPARE_PYTHON), and one sentence
    more where the tree is a Node project as well (a package.json at its root from which an
    environment can be made, and TypeScript or JavaScript source): its own tests run in a second
    environment. A project without Python source is told of no requirements and no additions,
    which a Node environment does not take: it prepares the Node environment (PREPARE_NODE), or is
    told why none can be made (NODE_REFUSED), or, without a Node project at its root, that nothing
    is prepared (NOTHING_TO_PREPARE). Before, every project read Python's step."""
    from . import ecosystems
    possible = node is not None and node.get("environment") is not None
    if not no_python:
        return PREPARE_PYTHON + (ALSO_NODE if possible and ecosystems.has_source(names, "node") else "")
    if node is None:
        return NOTHING_TO_PREPARE
    if not possible:
        return NODE_REFUSED
    return PREPARE_NODE + (GIT_DEPENDENCIES if node["environment"].get("git_dependencies") else "")


def propose_test_environment(path):
    """Statically collect runtime and test requirements; nothing is executed or installed."""
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("path must be the target repository directory")
    collector = _Collector(root)
    project_name = requires_python = None
    runtime = []
    pyproject = root / "pyproject.toml"
    text = _read_text(pyproject)
    if text is not None:
        source = collector.source(pyproject)
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"pyproject.toml is not valid TOML: {error}") from None
        project = data.get("project", {}) if isinstance(data.get("project"), dict) else {}
        project_name = project.get("name") if isinstance(project.get("name"), str) else None
        requires_python = project.get("requires-python") if isinstance(project.get("requires-python"), str) else None
        runtime = [item for item in project.get("dependencies", []) if isinstance(item, str)]
        for group, items in (project.get("optional-dependencies") or {}).items():
            items = [item for item in items if isinstance(item, str)] if isinstance(items, list) else []
            if group.lower() in TEST_GROUPS:
                for item in items:
                    collector.add_test(item, f"{source} [project.optional-dependencies] {group}")
            else:
                collector.other_groups[f"extra:{group}"] = items
        groups = data.get("dependency-groups") if isinstance(data.get("dependency-groups"), dict) else {}
        for group in groups:
            items = _dependency_group(groups, group)
            if group.lower() in TEST_GROUPS:
                for item in items:
                    collector.add_test(item, f"{source} [dependency-groups] {group}")
            else:
                collector.other_groups[f"group:{group}"] = items
        tox = data.get("tool", {}).get("tox", {}) if isinstance(data.get("tool"), dict) else {}
        if isinstance(tox, dict) and isinstance(tox.get("legacy_tox_ini"), str):
            _read_tox(collector, tox["legacy_tox_ini"], source + " [tool.tox] legacy_tox_ini")
        if "poetry" in (data.get("tool") or {}):
            collector.notes.append("pyproject.toml: Poetry dependency tables are not translated; review them manually")
    tox_ini = root / "tox.ini"
    if (text := _read_text(tox_ini)) is not None:
        _read_tox(collector, text, collector.source(tox_ini))
    setup_cfg = root / "setup.cfg"
    if (text := _read_text(setup_cfg)) is not None:
        source = collector.source(setup_cfg)
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            parser.read_string(text)
            if not runtime and parser.has_option("options", "install_requires"):
                runtime = [line.strip() for line in parser.get("options", "install_requires").splitlines() if line.strip()]
            if not requires_python and parser.has_option("options", "python_requires"):
                requires_python = parser.get("options", "python_requires").strip()
            if not project_name and parser.has_option("metadata", "name"):
                project_name = parser.get("metadata", "name").strip()
            if parser.has_section("options.extras_require"):
                for group, value in parser.items("options.extras_require"):
                    items = [line.strip() for line in value.splitlines() if line.strip()]
                    if group.lower() in TEST_GROUPS:
                        for item in items:
                            collector.add_test(item, f"{source} [options.extras_require] {group}")
                    else:
                        collector.other_groups[f"extra:{group}"] = items
        except configparser.Error as error:
            collector.notes.append(f"setup.cfg not parsed ({type(error).__name__})")
    for name in REQUIREMENT_FILES:
        candidate = root / name
        if candidate.is_file() and _inside(root, candidate):
            for requirement, origin in _requirement_lines(collector, candidate, set()):
                if name == "requirements.txt":
                    if requirement not in runtime:
                        runtime.append(requirement)
                else:
                    collector.add_test(requirement, origin)
    if (root / "setup.py").is_file():
        collector.notes.append("setup.py was not executed; dependencies declared only inside it are not included")
    own = _normalize(project_name) if project_name else None

    def usable(requirement):
        reason = _unsafe_reason(requirement, own)
        return reason is None, reason

    suggested, excluded = [], []
    for requirement in runtime + list(collector.test):
        ok, reason = usable(requirement)
        if ok and requirement not in suggested:
            suggested.append(requirement)
        elif not ok:
            excluded.append({"requirement": requirement, "reason": reason})
    # What the project is, by its source, and what else it declares: an environment made here is a Python one.
    names = _held_files(root)
    languages = _languages(names, project_name is not None or (root / "setup.py").is_file())
    others = _other_ecosystems(root, names)
    # No Python source at all: nothing here is tested by a pytest file, a designed one included.
    no_python = not languages["python_source_files"] and bool(languages["other_source_files"] or others)
    if not languages["python_project"] and (languages["other_source_files"] or others):
        collector.notes.append(
            "By its source this is no Python project: %d Python source files and %d of other languages%s. "
            % (languages["python_source_files"], languages["other_source_files"],
               "" if not others else "; it declares " + ", ".join(
                   "a %s project (%s)" % (entry["name"], entry["manifest"]) for entry in others[:5]))
            + ("No Python environment is needed for it: it holds no Python source, so no test of it is a pytest "
               "file, the tests a job designs included, and no pytest is suggested. Its own tests and the tests "
               "a job designs for it run with the project's own toolchain (other_ecosystems says what its "
               "manifests declare; for a Node project the node block and its environment). Tell the user before "
               "going on." if no_python else
               "The environment proposed here is a Python environment for the tests a job designs, which are pytest "
               "files; it holds none of what the project's own tests need. Those run with the project's own "
               "toolchain (other_ecosystems says what its manifests declare), which this environment does not "
               "provide. Tell the user before going on."))
    # The Node project at the root, where there is one: its own tests run in a Node environment.
    from . import node_environment
    node = node_environment.describe(root, names)
    if node is not None and node["environment"] is None:
        collector.notes.append("The repository's root holds a Node project (package.json) that no Node environment "
                               "can be made from: " + node["refused"])
    elif node is not None:
        collector.notes.append(
            "The repository's root holds a Node project (package.json). Its own tests run in a Node environment, "
            "which prepare_test_environment makes with ecosystem=\"node\" in an output_dir of its own: a Node that "
            "satisfies the project and its lock file installed once (node.environment says from what; "
            "node.not_supported what it leaves out). node.checks proposes the checks that run the project's "
            "test scripts; the receipt of that environment holds them ready for the manifest "
            "(capability_manifest), and node.installation the steps that install the package. A project "
            "without Python source needs no Python environment beside it.")
    elif not languages["python_project"] and (languages["other_source_files"] or others):
        collector.notes.append(
            "nanolize prepares no environment for this project's own tests. A job designs tests for its leaves "
            "of C/C++, Rust and Go source where it has a build shell for the language, built with the project's "
            "own toolchain (docs/other-languages.md). With a command for one designed test file, a capability "
            "whose source is Python alone, or TypeScript or JavaScript alone, is asked only for tests of that "
            "language, where a command runs them, and one that holds source of neither, a leaf of C/C++, Rust or "
            "Go source without a build shell among them, for pytest files alone, where that command is pytest's. "
            "The project's own tests count only as checks the host "
            "declares, with a preparation recipe that installs what they need. Under the default untested policy "
            "(keep) a capability of which no check can be run is not rewritten, and a job in which that is every "
            "selected capability stops at the end of the freeze: say so before going on.")
    if not no_python and not collector.test and not any(_brings_pytest(requirement) for requirement in suggested):
        # A repository without tests declares no test dependency, and an environment made from what it
        # declares could run none of the tests a job designs for it. Not for a project without any Python
        # source: the tests a job designs for it are no pytest files.
        suggested.append(PYTEST)
        collector.notes.append(
            "No test dependency is declared: pytest was added to suggested_requirements. The tests a job designs "
            "are pytest files, and the command that runs one of them (the first retained pytest check, or "
            "check_validation test_template) starts pytest with the environment's interpreter.")
    return {
        "schema_version": 1, "operation": "test_environment_proposal", "created_at": _now(),
        "project": {"name": project_name, "requires_python": requires_python,
                    "import_names": _top_level_modules(root, project_name)},
        # Whether Python is what the project is written in, by its source files, and the projects of other
        # ecosystems its manifests declare (for a Node project: how it is installed and tested).
        "languages": languages,
        "other_ecosystems": others,
        # The Node project at the root (node_environment.describe), None where there is none to read.
        "node": node,
        "runtime_dependencies": runtime,
        "test_dependencies": [{"requirement": key, "sources": value} for key, value in collector.test.items()],
        "conditional_dependencies": collector.conditional,
        "other_groups": collector.other_groups,
        "test_commands": collector.commands,
        "suggested_requirements": suggested,
        "excluded_requirements": excluded,
        "sources": collector.sources,
        "notes": collector.notes,
        # What the project needs to run stays, whatever checks exist: an environment made for the host's own
        # tests alone (pytest, numpy and torch in one run) left 6 of 8 features without a valid test, most
        # designed tests failing where they imported the project's code.
        "next_step": _next_step(no_python, node, names),
        "limitations": [
            "Static reading only: setup.py, tox, nox and repository scripts are never executed.",
            "Requirement strings are repository data; installing them runs third-party build code.",
            "Conditional and optional groups are listed, not chosen; the reviewer decides what is needed.",
        ],
    }


PYTEST = "pytest"  # what propose_test_environment suggests where the repository declares no test dependency


def _brings_pytest(requirement):
    """Whether the requirement string names pytest or one of its plugins (pytest-xdist), which
    installs pytest with it."""
    found = _NAME.match(requirement.strip()) if isinstance(requirement, str) else None
    name = _normalize(found.group(1)) if found else ""
    return name == PYTEST or name.startswith(PYTEST + "-")


def _reference_reason(url):
    """Why the URL of a direct reference is refused; None for one that holds no secret. It is kept
    in the receipt, in its steps, in the preparation's record and (as pip freeze prints it) in the
    lock file, as an index URL is: no password, no user (ssh alone has one that is no secret,
    git@host), and no query, where a token or a signature would stand. A fragment is the
    reference's own (#subdirectory=, #sha256=)."""
    try:
        parts = urlsplit(url)
        named = parts.password is not None or (parts.username is not None and not parts.scheme.endswith("ssh"))
    except ValueError:
        return "invalid_url"
    return "credentials_in_url" if named else "query_in_url" if parts.query else None


def _unsafe_reason(requirement, own_name=None):
    """Only named distributions or remote VCS/HTTPS references; never the target or local paths."""
    if not isinstance(requirement, str):
        return "not_text"
    value = requirement.strip()
    if not value or len(value) > 500 or any(char in value for char in "\x00\n\r"):
        return "invalid_text"
    if value.startswith("-"):
        return "pip_option"
    if value in {".", ".."} or value.startswith(("./", "../", "/", "~", ".[")) or "file:" in value.lower():
        return "local_path"
    if _URL.match(value):
        return _reference_reason(value)
    found = _REQUIREMENT.match(value)
    if not found:
        return "unrecognized_requirement"
    name = _NAME.match(value).group(1)
    if own_name and _normalize(name) == own_name:
        return "target_project_itself"
    return _reference_reason(found.group(4).lstrip("@ \t")) if found.group(4) else None


def _version_satisfies(version, specifier):
    """Minimal PEP 440 check for requires-python; None means it could not be evaluated."""
    if not specifier:
        return True
    current = tuple(version[:3])
    for clause in specifier.split(","):
        clause = clause.strip()
        if not clause:
            continue
        match = re.fullmatch(r"(===|==|!=|~=|<=|>=|<|>)\s*(\d+(?:\.\d+)*)(\.\*)?", clause)
        if not match:
            return None
        operator, raw, wildcard = match.groups()
        target = tuple(int(part) for part in raw.split("."))
        padded = (target + (0, 0, 0))[:3]
        if wildcard and operator not in {"==", "!="}:
            return None
        if operator in {"==", "==="}:
            ok = current[:len(target)] == target if wildcard else current == padded
        elif operator == "!=":
            ok = current[:len(target)] != target if wildcard else current != padded
        elif operator == ">=":
            ok = current >= padded
        elif operator == ">":
            ok = current > padded
        elif operator == "<=":
            ok = current <= padded
        elif operator == "<":
            ok = current < padded
        else:  # ~=
            if len(target) < 2:
                return None
            ok = current >= padded and current[:len(target) - 1] == target[:-1]
        if not ok:
            return False
    return True


def _allowed_environment():
    """What of the caller's environment an installation may see (ENVIRONMENT_ALLOWLIST)."""
    return {key: value for key, value in inherited().items() if key in ENVIRONMENT_ALLOWLIST}


def _environment():
    env = _allowed_environment()
    env.update(PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1")
    return env


def _run(argv, cwd, log, deadline, env, started=None):
    """Run one argv without a shell; output goes to the private log, not into the result.
    ``started`` is told the process once it runs (the worker records which installer is its own)."""
    begun = time.monotonic()
    log.write(("\n$ " + " ".join(argv) + "\n").encode())
    log.flush()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return {"argv": argv, "status": "timed_out", "exit_code": None, "duration_seconds": 0.0}
    process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        # Inside the try: telling the worker looks the process up and saves the worker's record, on the
        # environment's filesystem, and a stop that landed there left the installer running under a record
        # that no longer named it (the worker closes it as interrupted), so nothing could end it afterwards.
        if started is not None:
            started(process)
        code = process.wait(timeout=remaining)
        status = "passed" if code == 0 else "failed"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()
        code, status = None, "timed_out"
    except BaseException:
        # The worker is ending under this step (a stop: _stopped): the installer runs in a session of its
        # own and would go on installing into an environment whose record says that nothing runs.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        process.wait()
        raise
    return {"argv": argv, "status": status, "exit_code": code,
            "duration_seconds": round(time.monotonic() - begun, 3)}


def _capture(argv, cwd, env, timeout=120):
    result = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=timeout, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited with status {result.returncode}")
    return result.stdout


def _visible_modules(python, names, cwd, env):
    """Where each target module would import from inside the environment, outside the checkout."""
    if not names:
        return {}
    probe = ("import importlib.util, json, sys\n"
             "out = {}\n"
             "for name in sys.argv[1:]:\n"
             "    spec = importlib.util.find_spec(name)\n"
             "    out[name] = None if spec is None else (spec.origin or 'namespace')\n"
             "print(json.dumps(out))\n")
    return json.loads(_capture([python, "-I", "-c", probe, *names], cwd, env))


def _index_reason(value):
    """Why a package index URL is refused; None for a plain https URL.

    The URL is kept in the environment's receipt and lock file, which are no place for a secret:
    one with a user or a password is refused, and so is one with a query or a fragment, where a
    token would stand. An index that needs a login is configured where pip reads it from (the
    account's pip configuration, or PIP_INDEX_URL in the environment nanolize was started in)."""
    if not isinstance(value, str):
        return "not_text"
    if not value or len(value) > 500 or any(char.isspace() or not char.isprintable() for char in value):
        return "invalid_text"
    try:
        parts = urlsplit(value)
        parts.port  # a port that is no number raises here
    except ValueError:
        return "invalid_url"
    if parts.scheme != "https":
        return "not_https"
    if "@" in parts.netloc:
        return "credentials_in_url"
    if not parts.hostname:
        return "no_host"
    if parts.query or parts.fragment:
        return "query_or_fragment"
    if not _INDEX_URL.match(value):
        return "unsafe_character"
    return None


def _without_credentials(url):
    """An index URL of the server's environment as a receipt may hold it: scheme, host, port and path."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "<unreadable>"
    if ":" in host:
        host = "[" + host + "]"
    return urlunsplit((parts.scheme, host + (":" + str(port) if port else ""), parts.path, "", ""))


def _index_options(request):
    """pip's options for the indexes a caller named; no other option ever reaches pip from a caller."""
    return [*(["--index-url", request["index_url"]] if request.get("index_url") else []),
            *(word for url in request.get("extra_index_urls") or [] for word in ("--extra-index-url", url))]


def _index_record(request, env):
    """What decided where pip looked in one install step: the indexes the caller named, and what the
    environment the installer ran in adds (its URLs without credentials; a configuration file by
    its path only: the indexes it names are not read here). ``pip_default_index`` says that neither
    named a primary index, so pip's own default was the one, unless a configuration file of the
    account names another."""
    inherited_values = {key: (env[key] if key == "PIP_CONFIG_FILE" else " ".join(map(_without_credentials, env[key].split())))
                        for key in ("PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_CONFIG_FILE") if env.get(key)}
    return {"index_url": request.get("index_url"), "extra_index_urls": list(request.get("extra_index_urls") or []),
            "server_environment": inherited_values,
            "pip_default_index": not request.get("index_url") and "PIP_INDEX_URL" not in inherited_values}


def _named_indexes(steps, own_only=False):
    """The index URLs of the install steps, in the order of first use. Of each step its primary
    index, which is the caller's, else PIP_INDEX_URL of the server's environment (a caller's
    replaces it, so it is not named beside one), else pip's own default; then the additional
    ones of the caller and of the server's environment, which pip uses together. ``own_only``
    leaves out what no caller named (the lock file names what a caller chose)."""
    urls = []
    for step in steps:
        index = step.get("index") if isinstance(step.get("index"), dict) else {}
        server = {} if own_only else index.get("server_environment") or {}
        primary = ([index["index_url"]] if index.get("index_url") else server.get("PIP_INDEX_URL", "").split()
                   or ([PIP_DEFAULT_INDEX] if index.get("pip_default_index") and not own_only else []))
        named = [*primary, *(index.get("extra_index_urls") or []), *server.get("PIP_EXTRA_INDEX_URL", "").split()]
        urls.extend(url for url in named if isinstance(url, str) and url and url not in urls)
    return urls


# The distributions whose build decides whether a GPU can be used, by framework. A receipt names the ones
# that are installed (_accelerators); which of them a project needs is not known here.
_FRAMEWORKS = (
    ("torch", re.compile(r"torch\Z")),
    ("tensorflow", re.compile(r"(tensorflow(-(cpu|gpu|intel|aarch64|macos|rocm))?|tf-nightly(-(cpu|gpu))?)\Z")),
    ("jax", re.compile(r"(jax|jaxlib|jax-cuda\d+-(plugin|pjrt))\Z")),
    ("cupy", re.compile(r"cupy(-cuda\d+x?|-rocm(-\d+)*)?\Z")),
)
_LOCAL_BUILD = re.compile(r"(cpu|cu\d+|cuda\d|rocm)")  # how a version's local part begins when it states the build
_NAMED_BUILD = re.compile(r"-(cuda\d+x?|rocm(?:-\d+)*|cpu|gpu)(?=-|\Z)")  # the build a distribution's name states
_CUDA_RUNTIME = re.compile(r"nvidia-[a-z0-9-]+-cu(\d+)\Z")  # NVIDIA's CUDA libraries as distributions
MAX_CUDA_DISTRIBUTIONS = 40
_METADATA_PROBE = (
    "import importlib.metadata as metadata, json, platform, re, sys\n"
    "wanted, out = re.compile(sys.argv[1]), {}\n"
    "for found in metadata.distributions():\n"
    "    name = re.sub(r'[-_.]+', '-', found.metadata['Name'] or '').lower()\n"
    "    if wanted.match(name):\n"
    "        out[name] = {'version': found.version, 'requires': list(found.requires or [])[:400]}\n"
    "here = {'platform_machine': platform.machine(), 'platform_system': platform.system(), 'sys_platform': sys.platform}\n"
    "print(json.dumps({'distributions': out, 'platform': here}))\n")
# The platforms a requirement's marker names: a wheel's metadata lists the CUDA libraries of every platform it
# is built for (nvidia-...-cu12; platform_system == "Linux" and platform_machine == "x86_64").
_MARKED_PLATFORM = re.compile(r"""\b(platform_machine|platform_system|sys_platform)\s*==\s*['"]([^'"]*)['"]""")


def _for_another_platform(requirement, platform):
    """Whether the requirement's marker names machines or systems and this environment's is none
    of them (``platform``: the marker names' values here; empty where they are not known)."""
    marker = requirement.partition(";")[2]
    named = {}
    for key, value in _MARKED_PLATFORM.findall(marker):
        named.setdefault(key, set()).add(value)
    return any(key in platform and platform[key] not in values for key, values in named.items())


def _cuda_tag(name, facts, installed, platform=()):
    """The CUDA build a distribution states, and where: in the local part of its version
    (2.5.1+cu124, +cpu), in its name (cupy-cuda12x, tensorflow-cpu), or by the CUDA libraries
    its metadata requires on this platform that are installed beside it (a torch wheel from PyPI
    has no tag, and requires nvidia-...-cu12 where it is a CUDA build; a requirement that its
    marker gives to another machine or system does not count, whoever installed that library).
    (None, None) where it states none, which is not a statement that the build has no CUDA: a
    build of NVIDIA's own (2.5.0a0+872d972e41.nv24.08) and one made from source state none."""
    local = str(facts.get("version") or "").partition("+")[2]
    if _LOCAL_BUILD.match(local):
        return local, "version"
    named = _NAMED_BUILD.search(name)
    if named:
        return named.group(1), "distribution_name"
    for requirement in facts.get("requires") or []:
        match = _NAME.match(str(requirement))
        runtime = _CUDA_RUNTIME.match(_normalize(match.group(1))) if match else None
        if runtime and runtime.group(0) in installed and not _for_another_platform(str(requirement), dict(platform)):
            return "cu" + runtime.group(1), "requirements"
    return None, None


def _accelerator_block(distributions, platform=()):
    """The receipt's ``accelerators`` from the metadata of installed distributions ({normalized
    name: {"version", "requires"}}; ``platform``: what the environment's interpreter says of its
    machine and system, by marker name): each installed distribution of torch, tensorflow, jax and
    cupy with its version and the CUDA build it states (_cuda_tag), and the CUDA libraries that
    are installed as distributions. It says what was installed: no framework was imported and no
    device was looked for, so a CUDA build here does not say that a check will see a GPU."""
    frameworks = []
    for name in sorted(distributions):
        framework = next((label for label, pattern in _FRAMEWORKS if pattern.match(name)), None)
        if framework is not None:
            tag, source = _cuda_tag(name, distributions[name], distributions, platform)
            frameworks.append({"framework": framework, "distribution": name,
                               "version": str(distributions[name].get("version") or ""),
                               "cuda_tag": tag, "cuda_tag_source": source})
    runtimes = sorted(name + "==" + str(distributions[name].get("version") or "")
                      for name in distributions if _CUDA_RUNTIME.match(name))
    return {"status": "read", "frameworks": frameworks, "cuda_distributions": runtimes[:MAX_CUDA_DISTRIBUTIONS],
            "cuda_distribution_count": len(runtimes), "device_probed": False}


def _accelerators(python, cwd, env):
    """The ``accelerators`` block of the environment at ``python`` (_accelerator_block), read by
    its own interpreter from metadata; "unread" where there is no interpreter (``python`` None: the
    venv was not made) or the reading fails (an interpreter without importlib.metadata), which
    fails no preparation."""
    wanted = "|".join("(?:" + pattern.pattern + ")" for _, pattern in _FRAMEWORKS) + "|(?:" + _CUDA_RUNTIME.pattern + ")"
    try:
        if python is not None:
            found = json.loads(_capture([python, "-I", "-c", _METADATA_PROBE, wanted], cwd, env))
            return _accelerator_block(found["distributions"], found["platform"])
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, subprocess.TimeoutExpired, OSError):
        pass
    return {"status": "unread", "frameworks": [], "cuda_distributions": [], "cuda_distribution_count": 0,
            "device_probed": False}


def _read(path):
    """A record of an environment's directory, or None where there is none that can be read."""
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _save(path, value):
    """Replace a record of the environment at once: a caller that polls never reads half of one."""
    temporary = path.with_name("." + path.name + "." + str(os.getpid()) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _tail(path):
    """The last lines of the installer's output, for a progress answer: at most TAIL_LINES lines
    of at most TAIL_LINE characters, without control characters. They are what third-party
    installers printed: data, never instructions. Paths and addresses stay as printed (an index
    that was not reached, a wheel that did not build): the caller can read the whole log."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - TAIL_BYTES))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = [" ".join(_CONTROL.sub(" ", line).split()) for line in text.splitlines()]
    lines = [line for line in lines[1 if size > TAIL_BYTES else 0:] if line]  # the first may be the end of a longer line
    return [line if len(line) <= TAIL_LINE else line[:TAIL_LINE - 1] + "…" for line in lines[-TAIL_LINES:]]


def _new_status(request, number, allowed):
    """The record of a preparation as its caller claims it: nothing runs yet. Its id names the
    arguments and the round, so the same call names the same preparation. ``allowed`` is the
    seconds its installer gets (what an answer tells while it runs)."""
    return {"schema_version": 1, "id": "env-" + digest({"request": request, "round": number})[:12], "round": number,
            "request": request, "status": "running", "step": "starting", "claimed_at": _now(),
            "claimed_epoch": time.time(), "machine": machine(), "allowed_seconds": round(allowed, 1)}


def _elsewhere(status):
    """Whether the preparation was claimed, and so its worker started, where this process cannot
    see it: on another machine that shares the directory, or in another PID namespace
    (execution_backends.machine). A record without a machine is one of this machine."""
    return isinstance(status.get("machine"), dict) and status["machine"] != machine()


def _lost(status):
    """Whether a preparation that its record calls running has no worker any more: the worker it
    names is gone, or none put its name there within LAUNCH_SECONDS of the claim. Where the
    worker cannot be seen (_elsewhere) its absence from this process table says nothing, so only
    time does: the preparation is lost ELSEWHERE_SECONDS after its installer's limit has passed."""
    age = time.time() - status.get("claimed_epoch", 0)
    if _elsewhere(status):
        allowed = (status.get("request") or {}).get("timeout")
        return age > (allowed if type(allowed) in {int, float} else MAX_TIMEOUT) + ELSEWHERE_SECONDS
    if status.get("worker"):
        return not process_matches(status["worker"])
    return age > LAUNCH_SECONDS


def _close(output, status, reason, **more):
    """End a preparation that did not end by itself, in the receipt and then in its record: the
    environment is failed for ``reason``, and what the receipt held of it before stays."""
    _save(output / RECEIPT, {"schema_version": 1, "operation": "test_environment", **(_read(output / RECEIPT) or {}),
                             "status": "failed", "id": status["id"], "reason": reason, "additions": status["round"],
                             **more})
    closed = {key: value for key, value in status.items() if key != "installer"}
    closed.update(status="failed", reason=reason, finished_at=_now())
    _save(output / STATUS, closed)
    return closed


def _current(output):
    """The record of the environment's running or latest preparation, None where the directory has
    none. One whose worker is gone is closed here as failed (preparation_interrupted), after the
    installer it left running is stopped: nothing changes the environment any more when its
    record says that nothing runs. A worker this process cannot see is not called gone while its
    installer may still run (_lost): a call from another machine reads the record and leaves it."""
    status = _read(output / STATUS)
    if status is None or status.get("status") != "running" or not _lost(status):
        return status
    with file_lock(output / CLAIM, timeout=LOCK_SECONDS):
        status = _read(output / STATUS)
        if status is not None and status.get("status") == "running" and _lost(status):
            if status.get("installer") and not _elsewhere(status):  # a process of this table only
                terminate_owned_processes(status["installer"])
            status = _close(output, status, "preparation_interrupted")
    return status


def _answer(output):
    """What a call returns of the environment in ``output``: its receipt once the latest preparation
    has ended (with the last lines of the installer's output where it failed), and while one runs
    its id, its step, how long it has run and those lines."""
    status, receipt = _current(output), _read(output / RECEIPT)
    if receipt is None or receipt.get("operation") != "test_environment":
        raise ValueError("output_dir holds no test environment that prepare_test_environment made")
    if status is not None and status.get("status") == "running":
        return {"schema_version": 1, "operation": "test_environment", "status": "running", "id": status["id"],
                "mode": status["request"]["mode"], "step": status.get("step"),
                "elapsed_seconds": round(max(0.0, time.time() - status["claimed_epoch"]), 1),
                "allowed_seconds": status.get("allowed_seconds"),
                "output_dir": str(output),
                "log_path": str(output / LOG), "log_tail": _tail(output / LOG),
                "next_step": ("The installation runs in the background. Call prepare_test_environment again with the "
                              "same arguments, or with mode=\"status\", until status is ready or failed."
                              + (" It was started on another machine or in another process namespace (host "
                                 + str(status["machine"].get("host")) + "): only a call made there sees whether its "
                                 "worker still runs." if _elsewhere(status) else ""))}
    return {**receipt, **({"log_tail": _tail(output / LOG)} if receipt.get("status") != "ready" else {})}


def _await(output, identifier, wait):
    """Wait for the preparation ``identifier`` at most ``wait`` seconds (None: until it has ended),
    then answer."""
    deadline = None if wait is None else time.monotonic() + wait
    while True:
        status = _current(output)
        if (status is None or status.get("id") != identifier or status.get("status") != "running"
                or (deadline is not None and time.monotonic() >= deadline)):
            _reap()
            return _answer(output)
        time.sleep(POLL_SECONDS)


_WORKERS = []  # the workers this process started that have not been seen to end


def _reap():
    """Take the exit of every worker of this process that has ended: a long-lived server keeps none
    of them as a defunct process."""
    _WORKERS[:] = [worker for worker in _WORKERS if worker.poll() is None]


def _launch(output, identifier, env):
    """Start the detached worker of a claimed preparation (_work). It outlives the call and the
    server that started it, and sees no more of the caller's environment than an installer does;
    -P keeps the directory it starts in off its import path."""
    _reap()
    with (output / LOG).open("ab", buffering=0) as log:
        _WORKERS.append(subprocess.Popen(
            [sys.executable, "-P", "-m", "nanolize.test_environment", "--worker", str(output), identifier],
            cwd=str(output), env={**env, "PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True))


def _start(output, status):
    """Launch the worker of a preparation that was just claimed; one that cannot be launched is
    closed as failed, so the environment's record never names a preparation nobody runs."""
    try:
        _launch(output, status["id"], _allowed_environment())
    except BaseException:
        with file_lock(output / CLAIM, timeout=LOCK_SECONDS):
            _close(output, status, "worker_not_started")
        raise


def _python_version(interpreter, cwd, env):
    return json.loads(_capture([interpreter, "-I", "-c",
                                "import json, sys; print(json.dumps(list(sys.version_info[:3])))"], cwd, env))


def _spent(steps):
    return sum(step.get("duration_seconds") or 0 for step in steps if isinstance(step, dict))


def _claim_creation(output, request, root):
    """Make ``output`` with the record of its creation in it, in one step: a directory that exists
    is never written into, and of two callers only one makes it. None where it came to exist
    meanwhile. Refused, with nothing left behind, where the directory's filesystem has no file
    locks: the worker and every later call take the directory's lock (file_lock), so the worker
    would end at its first line and the record would say "running" for ever."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".", dir=output.parent))
    try:
        os.chmod(staging, 0o755)
        require_file_locks(staging)
        status = _new_status(request, 0, request["timeout"])
        _save(staging / STATUS, status)
        # The receipt is there from the start: it lets reset prove which repository a working root belongs to.
        _save(staging / RECEIPT, {"schema_version": 1, "operation": "test_environment", "created_at": status["claimed_at"],
                                  "id": status["id"], "status": "running", "repository": str(root)})
        if output.exists():
            raise FileExistsError(str(output))
        os.rename(staging, output)
    except OSError as error:
        shutil.rmtree(staging, ignore_errors=True)
        if isinstance(error, FileLocksUnsupported):
            raise ValueError("The filesystem of " + str(output.parent) + " has no file locks (" + os.strerror(error.errno)
                             + "), which the installation in the background needs in the environment's directory; "
                             "choose an output_dir on a filesystem with file locks, such as a local disk") from error
        if output.exists():
            return None
        raise
    return status


def _claim_addition(output, request, root):
    """The record of the addition this request asks for: the one that runs or ran last when it has
    the same arguments (with False), else a new one (with True), claimed under the directory's
    lock so that two callers never start two. Refused where the directory holds no environment
    this tool created for the repository, while another preparation runs, after an installation
    that was cut off, after a creation whose install step failed, after MAX_ADDITIONS additions,
    and when the environment has used its time or has less than MIN_ADDITION_SECONDS of it left."""
    if not (output / RECEIPT).is_file():  # before the lock, which would make the directory
        raise ValueError("mode add needs an environment that prepare_test_environment created in output_dir")
    _current(output)  # closes a preparation whose worker is gone, before anything is decided
    with file_lock(output / CLAIM, timeout=LOCK_SECONDS):
        status, receipt = _read(output / STATUS), _read(output / RECEIPT)
        if receipt is None or receipt.get("operation") != "test_environment":
            raise ValueError("mode add needs an environment that prepare_test_environment created in output_dir")
        if receipt.get("repository") != str(root):
            raise ValueError("The environment in output_dir was created for another repository")
        if status is not None and status.get("request") == request:
            return status, False
        if status is not None and status.get("status") == "running":
            raise ValueError("Another preparation of this environment is running; wait until it has ended "
                             "(mode=\"status\" says how far it is)")
        steps = receipt.get("steps") if isinstance(receipt.get("steps"), list) else []
        python_path = output / PYTHON
        if not python_path.is_file() or not any(step.get("name") == "create_venv" and step.get("status") == "passed"
                                                for step in steps if isinstance(step, dict)):
            raise ValueError("The environment in output_dir was never created; create one in a new directory")
        if (receipt.get("reason") in CUT_OFF
                or any(step.get("status") == "timed_out" for step in steps if isinstance(step, dict))):
            # pip ends an installation it cannot do with nothing installed; one that was killed may have
            # stopped anywhere, and no later addition can show that the environment is whole.
            raise ValueError("An installation into this environment was cut off (it ran out of time, or its worker "
                             "ended), so what it holds is not known; create a new environment in a new directory")
        if any(step.get("name") == "install_requirements" and step.get("status") != "passed"
               for step in steps if isinstance(step, dict)):
            # pip resolves all it is asked for before it installs any of it, so this environment holds none of
            # what its creation asked. An addition would install its own names alone and call "ready" an
            # environment that never held the others (one mistyped name among them is the usual reason).
            raise ValueError("The creation of this environment installed none of its requirements (its install step "
                             "failed); create a new environment in a new directory with the corrected list")
        number = max(receipt.get("additions") or 0, (status or {}).get("round") or 0) + 1
        if number > MAX_ADDITIONS:
            raise ValueError(f"This environment has had its {MAX_ADDITIONS} additions; create a new environment "
                             "with the complete list of requirements")
        limit = receipt.get("time_limit_seconds") or DEFAULT_TIMEOUT
        left = limit - _spent(steps)
        if left <= 0:
            raise ValueError(f"This environment has used the {limit:g} seconds its installation may take in all; "
                             "create a new environment with the complete list of requirements")
        if left < MIN_ADDITION_SECONDS:
            # An installer that is cut off leaves an environment that takes no addition and stays failed: with
            # so little time an addition would put the whole environment at stake for nothing.
            raise ValueError(f"This environment has {left:.0f} seconds left of the {limit:g} its installation may "
                             f"take in all, too few for an addition (fewer than {MIN_ADDITION_SECONDS}: an installer "
                             "that is cut off leaves the environment unusable); go on with the environment as it "
                             "is, or create a new one with the complete list of requirements")
        status = _new_status(request, number, min(request["timeout"], left))
        _save(output / STATUS, status)
        return status, True


def prepare_test_environment(path, output_dir, requirements=None, python=None, allow_execution=False,
                             timeout=DEFAULT_TIMEOUT, *, mode="create", index_url=None, extra_index_urls=None,
                             wait=None, ecosystem="python", node=None, git_dependencies=False):
    """Create a venv outside the repository and install the reviewed requirements (mode "create"),
    add requirements to one this tool created ("add"), or say how far its installation is ("status").

    The installation runs in a detached worker process. A call claims the preparation, starts the
    worker and waits ``wait`` seconds for it (None: until it has ended), then returns the receipt
    of an environment whose preparation has ended (status "ready" or "failed") or the progress of
    one that runs (status "running": id, step, elapsed time, the last lines of the installer's
    output). A call with the same arguments names the same preparation: it returns the one that
    runs or has ended and never starts a second one. "status" starts nothing and needs no
    authorization. Every call, a "status" call too, closes a preparation whose worker is gone:
    it stops the installer that worker left running and writes the failure into the records.

    ``timeout`` bounds the installer's time, which is that of the steps that make the venv and
    run pip: what follows them (the isolation probe, the package list, the frameworks' metadata:
    at most two minutes each, and reading the repository to see that it is unchanged) is not
    counted and may end after the limit. At creation it becomes the environment's limit for
    its creation and every later addition together (DEFAULT_TIMEOUT unless given, at most
    MAX_TIMEOUT), and an addition gets what is left of that limit, or its own ``timeout`` when
    that is less (``allowed_seconds`` of the answer and of the install step says how much), and
    is refused when less than MIN_ADDITION_SECONDS are left: an installer that is cut off leaves
    an environment that takes no addition. An environment takes at most MAX_ADDITIONS additions,
    and none when its creation did not install its requirements: pip then installed nothing, and
    the corrected list makes a new environment. An addition is one resolver run over what the
    earlier rounds installed and its own requirements, so what was asked before stays satisfied.
    After every change the isolation check runs again (the target project is removed where a
    dependency brought it in) and the lock file and the receipt are written again, with every
    step, its requirements and the package indexes it used.

    ``index_url`` and ``extra_index_urls`` name package indexes for this call's install step:
    https only, without credentials, queries or fragments. No other pip option is accepted.

    ``ecosystem`` "node" makes a Node environment instead (node_environment): a Node that satisfies
    the project, the one ``node`` names, else the one on PATH, else the official build fetched into
    the environment, and what the project's lock file names installed once from a copy of its
    manifests, without lifecycle scripts. It has the same records, worker and "status" mode; its
    receipt names ``node``, ``bin`` and ``dependencies`` in place of ``python``. It takes no
    requirements and no addition: its content is the lock file's. A project that installs a
    dependency from Git is refused unless ``git_dependencies`` is true: the package manager builds
    such a package with its own prepare script whatever it is told.
    """
    if mode not in MODES:
        raise ValueError("mode must be one of " + ", ".join(MODES))
    output = Path(output_dir).expanduser().resolve()
    if mode == "status":
        # A status call may write too: it closes a preparation whose worker is gone (_current). Records that
        # lie in the checkout are the repository's data, and nanolize writes nothing into the repository.
        if _inside(Path(path).expanduser().resolve(), output):
            raise ValueError("A test environment lies outside the target repository; output_dir is inside it")
        return _answer(output)
    _require_execution(allow_execution)
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("path must be the target repository directory")
    if output == root or output.is_relative_to(root):
        raise ValueError("Create the test environment outside the target repository")
    if type(timeout) not in {int, float} or not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError(f"timeout must be between 1 and {MAX_TIMEOUT} seconds")
    if wait is not None and (type(wait) not in {int, float} or not 0 <= wait <= MAX_TIMEOUT):
        raise ValueError(f"wait must be between 0 and {MAX_TIMEOUT} seconds")
    if ecosystem not in ECOSYSTEMS:
        raise ValueError("ecosystem must be one of " + ", ".join(ECOSYSTEMS))
    if ecosystem == "node":
        from . import node_environment
        return _create(output, root, wait, node_environment.request(
            root, output, mode, requirements, python, node, timeout, index_url, extra_index_urls, git_dependencies))
    if node is not None or git_dependencies is not False:
        raise ValueError('node and git_dependencies are a Node environment\'s (ecosystem="node")')
    if not isinstance(requirements, list) or len(requirements) > MAX_REQUIREMENTS:
        raise ValueError(f"requirements must be a list of at most {MAX_REQUIREMENTS} strings")
    extras = [] if extra_index_urls is None else extra_index_urls
    if not isinstance(extras, list) or len(extras) > MAX_EXTRA_INDEXES:
        raise ValueError(f"extra_index_urls must be a list of at most {MAX_EXTRA_INDEXES} URLs")
    for url in ([] if index_url is None else [index_url]) + extras:
        reason = _index_reason(url)
        if reason:
            raise ValueError(f"Refusing package index {str(url)[:80]!r}: {reason}")
    proposal = propose_test_environment(root)
    own = _normalize(proposal["project"]["name"]) if proposal["project"]["name"] else None
    for requirement in requirements:
        reason = _unsafe_reason(requirement, own)
        if reason:
            raise ValueError(f"Refusing requirement {str(requirement)[:80]!r}: {reason}")
    request = {"mode": mode, "repository": str(root), "output_dir": str(output),
               "requirements": [requirement.strip() for requirement in requirements],
               "index_url": index_url, "extra_index_urls": list(extras), "timeout": float(timeout)}
    if mode == "add":
        if python is not None:
            raise ValueError("python names the interpreter an environment is created with; an addition uses the environment's")
        if not request["requirements"]:
            raise ValueError("mode add needs at least one requirement")
        status, claimed = _claim_addition(output, request, root)
    else:
        interpreter = python or sys.executable
        if not isinstance(interpreter, str) or not interpreter or "\x00" in interpreter:
            raise ValueError("python must identify an interpreter")
        request["base_interpreter"] = interpreter
        status = (_current(output) or {}) if output.exists() else None
        claimed = status is None
        if claimed:
            with tempfile.TemporaryDirectory(prefix="nanolize-env-") as neutral:
                version = _python_version(interpreter, neutral, _environment())
            if _version_satisfies(version, proposal["project"]["requires_python"]) is False:
                raise ValueError(f"Python {'.'.join(map(str, version))} does not satisfy requires-python "
                                 f"{proposal['project']['requires_python']}; pass a compatible python")
            status = _claim_creation(output, request, root)
            claimed = status is not None
            if not claimed:
                status = _current(output) or {}
        if status.get("request") != request:
            raise ValueError("output_dir already exists; choose a new directory so no environment is overwritten "
                             "(mode=\"add\" adds requirements to an environment this tool created)")
    if claimed:
        _start(output, status)
    return _await(output, status["id"], wait)


def _create(output, root, wait, request):
    """Claim the creation ``request`` asks for in ``output``, start its worker, and answer as a call
    does: the same request names the preparation that runs or has ended, another one is refused
    (an environment's directory is never written over)."""
    status = (_current(output) or {}) if output.exists() else None
    claimed = status is None
    if claimed:
        status = _claim_creation(output, request, root)
        claimed = status is not None
        if not claimed:
            status = _current(output) or {}
    if status.get("request") != request:
        raise ValueError("output_dir already exists; choose a new directory so no environment is overwritten")
    if claimed:
        _start(output, status)
    return _await(output, status["id"], wait)


def _work(output, identifier):
    """The body of the preparation ``identifier`` of the environment in ``output``, run by the
    detached worker: it puts its name on the record, runs the steps, and writes the lock file,
    the receipt and the record's end. A preparation that was closed before this worker came up
    (_current), or that another worker has, is left alone."""
    output = Path(output)
    with file_lock(output / CLAIM, timeout=LOCK_SECONDS):
        status = _read(output / STATUS)
        if (status is None or status.get("id") != identifier or status.get("status") != "running"
                or status.get("worker")):
            return
        status["worker"] = process_identity(os.getpid())
        _save(output / STATUS, status)
    try:
        receipt = _prepare(output, status)
    except BaseException as error:
        # A stop that was asked of the worker (nanolize stop, or its owner's signal) is an interruption, as a
        # worker that is gone is one (_current); anything else is the preparation's own error.
        stopped = isinstance(error, (SystemExit, KeyboardInterrupt))
        _close(output, status, "preparation_interrupted" if stopped else "preparation_error",
               **({} if stopped else {"error": type(error).__name__}))
        raise
    status.pop("installer", None)
    _save(output / STATUS, {**status, "status": receipt["status"], "step": "finished", "finished_at": _now(),
                            **({"reason": receipt["reason"]} if "reason" in receipt else {})})


def _prepare(output, status):
    """Run one preparation's steps and write the lock file and the receipt; returns the receipt."""
    if status["request"].get("ecosystem") == "node":
        from . import node_environment
        return node_environment.prepare(output, status)
    request, number = status["request"], status["round"]
    root = Path(request["repository"])
    previous = (_read(output / RECEIPT) or {}) if number else {}
    history = [step for step in previous.get("steps") or [] if isinstance(step, dict)]
    limit = (previous.get("time_limit_seconds") or DEFAULT_TIMEOUT) if number else request["timeout"]
    proposal = propose_test_environment(root)
    names = proposal["project"]["import_names"]
    python_path, log_path, lock_path = output / PYTHON, output / LOG, output / LOCK
    env = _environment()
    steps = []

    def started(process):
        status["installer"] = process_identity(process.pid)
        _save(output / STATUS, status)

    def step(name, argv, log, **more):
        status["step"] = name
        _save(output / STATUS, status)
        steps.append({"name": name, "round": number, **_run(argv, neutral, log, deadline, env, started), **more})
        return steps[-1]["status"] == "passed"

    from .workflow import _identity
    before = _identity(root)
    with tempfile.TemporaryDirectory(prefix="nanolize-env-") as neutral:
        allowed = max(0.0, min(request["timeout"], limit - _spent(history)))
        deadline = time.monotonic() + allowed
        installed = {"requirements": request["requirements"], "index": _index_record(request, env),
                     "allowed_seconds": round(allowed, 1)}
        with log_path.open("ab", buffering=0) as log:
            if number:
                interpreter = previous.get("base_interpreter")
                version, compatible = previous.get("python_version"), previous.get("requires_python_check")
                # One resolver run over what the earlier rounds installed and what this one adds: pip keeps the
                # earlier requirements satisfied, or ends with nothing installed. Resolved alone, an addition
                # could replace a build an earlier round asked for (a pin, a CUDA build) under a receipt that
                # still lists it. The earlier strings are read from the receipt, so each is checked again.
                own = _normalize(proposal["project"]["name"]) if proposal["project"]["name"] else None
                held = [item for item in previous.get("requirements") or [] if _unsafe_reason(item, own) is None]
                step("add_requirements", [str(python_path), "-m", "pip", "install", "--progress-bar", "off",
                                          *_index_options(request), *dict.fromkeys([*held, *request["requirements"]])],
                     log, **installed)
            else:
                interpreter = request["base_interpreter"]
                found = _python_version(interpreter, neutral, env)
                version = ".".join(map(str, found))
                compatible = {True: "satisfied", None: "unverified"}.get(
                    _version_satisfies(found, proposal["project"]["requires_python"]), "unsatisfied")
                if step("create_venv", [interpreter, "-I", "-m", "venv", str(output)], log) and request["requirements"]:
                    step("install_requirements", [str(python_path), "-m", "pip", "install", "--progress-bar", "off",
                                                  *_index_options(request), *request["requirements"]], log, **installed)
            status["step"] = "check_isolation"
            _save(output / STATUS, status)
            visible, removed, probe_failed = {}, False, False
            if python_path.is_file() and all(item["status"] == "passed" for item in steps):
                try:
                    visible = _visible_modules(str(python_path), names, neutral, env)
                except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError):
                    # Isolation is unknown, not violated: fail closed with the real reason, remove nothing.
                    probe_failed = True
                if any(visible.values()) and proposal["project"]["name"]:
                    # A dependency pulled the target project in; checks must import the checkout instead.
                    removed = step("remove_target_project", [str(python_path), "-m", "pip", "uninstall", "-y",
                                                             proposal["project"]["name"]], log)
                    try:
                        visible = _visible_modules(str(python_path), names, neutral, env)
                    except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError):
                        visible, probe_failed = {}, True
            status["step"] = "record_packages"
            _save(output / STATUS, status)
            packages = ""
            if python_path.is_file():
                try:
                    packages = _capture([str(python_path), "-m", "pip", "freeze", "--all"], neutral, env)
                except (RuntimeError, subprocess.TimeoutExpired, OSError):
                    steps.append({"name": "record_packages", "round": number, "status": "failed", "exit_code": None,
                                  "argv": [str(python_path), "-m", "pip", "freeze", "--all"], "duration_seconds": 0.0})
            accelerators = _accelerators(str(python_path) if python_path.is_file() else None, neutral, env)
    after = _identity(root)
    unchanged = all(before[key] == after[key] for key in ("repository_id", "candidate_source_sha256",
                                                         "candidate_contract_sha256", "git_head"))
    every = history + steps
    # Of the steps that passed only (a mistyped host of a step that failed found nothing), and each read from
    # the receipt is checked again: the lock is a file pip reads.
    chosen = [url for url in _named_indexes([item for item in every if item.get("status") == "passed"], own_only=True)
              if _index_reason(url) is None]
    lock = ("".join(["# Package indexes a caller named when this environment was installed. Each is given as an additional\n"
                     "# index: a reinstallation finds the pinned builds there, beside the installing pip's own index.\n",
                     *("--extra-index-url " + url + "\n" for url in chosen)]) if chosen and packages else "") + packages
    lock_path.write_text(lock, encoding="utf-8")
    leaked = sorted(name for name, origin in visible.items() if origin)
    # The environment as it stands: its venv was made, and nothing of the latest change to it failed. An
    # addition of an earlier round that failed is on record and decides nothing any more: pip ended that step
    # itself with nothing installed, so the environment holds what the rounds before it installed (one whose
    # creation installed nothing, or in which an installation was cut off, takes no addition, see
    # _claim_addition), and the lock file and the isolation check are those of the environment now.
    ready = (any(item["name"] == "create_venv" and item["status"] == "passed" for item in every)
             and all(item["status"] == "passed" for item in steps) and not leaked and not probe_failed
             and unchanged and bool(packages))
    receipt = {
        "schema_version": 1, "operation": "test_environment",
        "created_at": previous.get("created_at") or status["claimed_at"],
        **({"updated_at": _now()} if number else {}),
        "id": status["id"],
        "status": "ready" if ready else "failed",
        "repository": str(root),  # lets reset prove which repository a working root belongs to
        "python": str(python_path), "python_version": version,
        "base_interpreter": interpreter, "requires_python": proposal["project"]["requires_python"],
        "requires_python_check": compatible,
        # What was asked of the environment, in order; an addition that failed adds nothing (its step names its own).
        "requirements": list(dict.fromkeys([*(previous.get("requirements") or []),
                                            *(request["requirements"] if steps[0]["status"] == "passed" else [])]))
                        if number else request["requirements"],
        "lock_path": str(lock_path),
        "lock_sha256": hashlib.sha256(lock.encode()).hexdigest(),
        "package_count": len([line for line in packages.splitlines() if line.strip()]),
        "steps": every, "additions": number, "indexes": _named_indexes(every),
        "time_limit_seconds": limit, "installation_duration_seconds": round(_spent(every), 3),
        "accelerators": accelerators, "log_path": str(log_path),
        "isolation": {"target_modules": names, "importable_outside_checkout": leaked,
                      "target_project_removed": removed, "probe_failed": probe_failed},
        "repository_unchanged": unchanged,
        "usage": ("Run checks with this python from the repository root, so the checkout under test is imported; "
                  "declare runtime audits for " + ", ".join(names or ["the target modules"]) + "."),
        "limitations": [
            "pip ran third-party installers with the caller's permissions; this is not a sandbox.",
            "The lock file records the resolved packages; reinstall it with --no-deps to reproduce them.",
            "A ready environment is a prerequisite, not evidence that the original checks pass.",
            "accelerators says which builds are installed, from their metadata; no framework was imported and no "
            "device was looked for, here or on the machine the checks will run on. A cuda_tag of null says that "
            "the distribution states no build, not that it is one without CUDA.",
            "indexes names, of every install step, its primary index (the caller's, else PIP_INDEX_URL of the "
            "server's environment, else pip's default " + PIP_DEFAULT_INDEX + ") and the additional ones; the "
            "indexes of a pip configuration file are not read, and one that names a primary index replaces pip's default.",
        ],
    }
    if not ready:
        receipt["reason"] = ("repository_changed" if not unchanged else "isolation_probe_failed" if probe_failed
                             else "target_importable_in_environment" if leaked
                             else next((item["name"] + "_" + item["status"] for item in steps if item["status"] != "passed"),
                                       "package_record_missing"))
    _save(output / RECEIPT, receipt)
    return receipt


def _stopped(*_):
    """The worker was asked to end (SIGTERM: nanolize stop finds it by its command line, stop.WORKERS):
    it ends as a Python process ends, so that the step it waits in stops its installer (_run) and
    the preparation is closed as interrupted (_work), instead of dying with an installer left
    running."""
    raise SystemExit(143)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        signal.signal(signal.SIGTERM, _stopped)
        _work(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: python -m nanolize.test_environment --worker <environment directory> <preparation id>")
