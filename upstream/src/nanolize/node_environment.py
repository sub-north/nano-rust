# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Node environment for the tests of a Node or TypeScript project.

``test_environment.prepare_test_environment(..., ecosystem="node")`` makes it with the records, the
detached worker and the ``status`` mode of a Python environment (that module), and this module is
what is Node's own:

- **What the project asks for** is read as data and nothing of it runs: ``package.json`` (``engines``,
  ``packageManager``, ``workspaces``), the lock file beside it, ``.nvmrc`` or ``.node-version``
  (``read_project``). A range is read in the grammar ``engines`` uses (``satisfies``); one that is not
  read is "unverified", never a refusal.
- **A Node that satisfies it**: the one the host names, else the one on the server's ``PATH``, else
  the official build for this machine, fetched from the release directory, held to the SHA-256 the
  release's own ``SHASUMS256.txt`` states and unpacked into the environment (``fetch_node``). The
  release's signature is not verified: the digest comes from the same server over https, and the
  receipt says so. ``engines`` decides; a version file is held to its major line where a Node that is
  already there is used, and names the release where one is fetched.
- **One installation from the lock file**, outside the repository: the manifests alone (the root's
  ``package.json`` and lock file, each workspace's ``package.json``) are copied into
  ``<environment>/project`` and installed there without lifecycle scripts. Nothing is written into
  the repository, and no script of the project or of a registry's package runs. A dependency fetched
  from Git is the exception: the package manager builds it with its own ``prepare`` script whatever
  it is told, so such a project is refused unless the host allows it (``git_dependencies``). A
  workspace pattern or a local dependency that leaves the repository is refused: the package manager
  would link a place of the host into the dependency directory.
- **The receipt** names Node's version and where it came from, the package manager and its version,
  the lock file's digest, the packages whose install scripts did not run, ``bin`` (links to
  ``node``, ``npm`` and ``npx``: put it first on a check's ``PATH``) and ``dependencies``: one entry
  ``{"path": <directory in a tree>, "directory": <where its content is>}`` for every dependency
  directory the installation left. ``capability_manifest`` holds them as the manifest field that
  lends them (dependencies.FIELD) and the proposed checks: a host copies it into the capability
  manifest, and every check then finds each directory at its own path in the tree it runs in (a
  mount or a copy, never a link from outside: a workspace's link in it is relative). The
  directories a test runner or a bundler writes its cache to (dependencies.SCRATCH) are made in
  each, because a check may write below a lent directory only there.

- **Checks from the test scripts** (``proposed_checks``): for each test runner that a script of
  ``package.json`` starts, one check whose argv starts with the environment's ``node`` and the
  runner's own entry file, never a shell. vitest and the Node test runner write a case report by an
  argument (``{junit_path}``), and so does jest, whose own report of a run is read in a JUnit
  file's place (``--json --outputFile={junit_path}``: case_reports.read_file), so their cases are
  compared one by one; mocha gets a check that is compared by its exit status (its report is not
  verified), and so does a script that starts none of them, as ``npm run``. A proposal reads the scripts as data; a receipt holds the same checks with
  the environment's own paths and says which runner is not installed.

Not supported, and said in the receipt: packages that need their install script (native add-ons:
they are named, not built), private registries and a project's ``.npmrc`` (of it only
``legacy-peer-deps`` is read), a project whose ``package.json`` is not at the repository's root,
yarn's Plug'n'Play, bun, and Windows.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import shutil
import tarfile
import time
import urllib.request

from . import ecosystems

NODE_DIST = "https://nodejs.org/dist"  # the release directory a Node is fetched from
PROJECT, NODE_HOME, BIN = "project", "node", "bin"  # in an environment's directory: the copy, a fetched Node, the links
MANIFEST = "package.json"
NODE = ("node",)  # the ecosystem, as the table of ecosystems is asked
TOOLS = ("npm", "npx", "corepack")  # what a Node installation holds beside node
MAX_INDEX_BYTES = 16 * 1024 * 1024    # the release directory's index.json and SHASUMS256.txt
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024  # one build of Node (about 45 MiB)
MAX_LOCK_BYTES = 64 * 1024 * 1024    # a lock file that is read for the packages with install scripts
MAX_WORKSPACES = 500
MAX_NAMED = 50  # the packages, workspaces and settings a receipt names; more are counted
MAX_RANGE = 200  # characters of the range engines states that are read
FETCH_SECONDS = 60  # what one answer of the release server may take
# How each package manager installs what its lock file names, without running a lifecycle script, and how
# without a lock file. ``beside``: what else of the project the manager reads to do so.
MANAGERS = {
    "npm": {"locks": ("package-lock.json", "npm-shrinkwrap.json"),
            "locked": ("ci", "--ignore-scripts", "--no-audit", "--no-fund"),
            "unlocked": ("install", "--ignore-scripts", "--no-audit", "--no-fund"), "beside": ()},
    "pnpm": {"locks": ("pnpm-lock.yaml",), "locked": ("install", "--frozen-lockfile", "--ignore-scripts"),
             "unlocked": ("install", "--ignore-scripts"), "beside": ("pnpm-workspace.yaml",)},
    "yarn": {"locks": ("yarn.lock",), "locked": ("install", "--frozen-lockfile", "--ignore-scripts"),
             "unlocked": ("install", "--ignore-scripts"), "beside": ()},
}
# yarn 2 and later: its own flag for a lock file that must not change, and its settings by environment (a
# node_modules directory instead of Plug'n'Play, no build scripts). yarn 1 reads none of these variables.
YARN_MODERN = ("install", "--immutable")
YARN_ENVIRONMENT = {"YARN_NODE_LINKER": "node-modules", "YARN_ENABLE_SCRIPTS": "0"}
LIMITATIONS = (
    "The package manager ran with the caller's permissions and the network; this is not a sandbox.",
    "The package manager was told to run no lifecycle script, of the project or of a dependency: a package "
    "that needs its install script (a native add-on) is not built, and install_scripts.packages names the "
    "ones the lock file marks. One kind runs all the same: a dependency fetched from Git is built with its "
    "own prepare script. Such a project is refused unless the host allows it (git_dependencies), and "
    "install_scripts.git_prepare then names those packages.",
    "Of the project's .npmrc only legacy-peer-deps is read. The lock file is installed from the addresses it "
    "names: other_hosts lists the ones that are not the public registry, which need no credentials here or fail.",
    "A fetched Node is held to the SHA-256 that its release's SHASUMS256.txt states, read from the same "
    "server over https; the release's signature is not verified.",
    "dependencies holds links that are relative to their place in the project (a workspace's): each "
    "directory belongs at its own path in a tree, as a copy or a mount, not as a link from outside.",
    "A ready environment is a prerequisite, not evidence that the project's tests pass.",
)

# What a proposed check's PATH holds after the environment's bin: the system's own directories, and nothing
# of the account that prepared the environment (its home directory, a toolchain of its own).
CHECK_PATH = "/usr/local/bin:/usr/bin:/bin"
CHECK_TIMEOUT = 600  # seconds a proposed check may take: a project's whole test run, not the 30 of a check that names none
MAX_SCRIPT, MAX_SCRIPTS, MAX_PACKAGES, MAX_CHECKS, SCRIPT_DEPTH = 500, 100, 5000, 8, 3
JUNIT = "{junit_path}"  # a check's placeholder for its case report (verification.JUNIT_PATH)
# The test runners a check is proposed for: the package that brings each, its entry file as the package
# places it, the word that makes it run once and end, and the arguments that add a case report to what it
# prints (None: it writes none by an argument).
# ``dropped``: the flags of the runner that a check does not pass on (a run that never ends, a report or a
# coverage of the script's own), each a flag's name as the runner spells it; ``valued``: those of them whose
# value is the next word. The tables are each runner's own: jest's -w is the number of its workers, vitest's
# and mocha's is their watch mode.
RUNNERS = {
    "vitest": {"entry": "node_modules/vitest/vitest.mjs", "once": ("run",),
               "report": ("--reporter=default", "--reporter=junit", "--outputFile.junit=" + JUNIT),
               "dropped": ("--watch", "-w", "--ui", "--open", "--coverage", "--silent", "--reporter", "--outputFile"),
               "valued": ("--reporter", "--outputFile")},
    # Jest writes its own report of a run to a file, which is read as the check's cases where a JUnit file is
    # (case_reports.read_file): no package has to be installed for it.
    "jest": {"entry": "node_modules/jest/bin/jest.js", "once": ("--ci",), "report": ("--json", "--outputFile=" + JUNIT),
             "dropped": ("--watch", "--watchAll", "--coverage", "--collectCoverage", "--json", "--reporters",
                         "--outputFile", "--coverageDirectory", "--coverageReporters", "--collectCoverageFrom"),
             "valued": ("--reporters", "--outputFile", "--coverageDirectory", "--coverageReporters",
                        "--collectCoverageFrom")},
    "mocha": {"entry": "node_modules/mocha/bin/mocha.js", "once": (), "report": None,
              "dropped": ("--watch", "-w", "--reporter", "-R", "--reporter-option", "--reporter-options", "-O",
                          "--watch-files", "--watch-ignore"),
              "valued": ("--reporter", "-R", "--reporter-option", "--reporter-options", "-O", "--watch-files",
                         "--watch-ignore")},
    "node-test": {"entry": None, "once": (), "report": None,
                  "dropped": ("--watch", "--test-reporter", "--test-reporter-destination"),
                  "valued": ("--test-reporter", "--test-reporter-destination")},
}
_SCRIPT_FLAG = re.compile(r"(?<![\w-])(--?[A-Za-z][\w.-]{0,38})")  # an option a script is written with, without its value
DIRECT = ("vitest",)  # the runners that are proposed directly where no script was read as starting them
NODE_TEST_REPORT = ("--test-reporter=spec", "--test-reporter-destination=stdout", "--test-reporter=junit",
                    "--test-reporter-destination=" + JUNIT)
# An argument that means the same without a shell: no pattern a shell would expand against the tree, no brace
# (a shell's, and a check's own placeholders are written with them), no quote, no space.
_PLAIN = re.compile(r"[A-Za-z0-9_@%+=:,./-]+\Z")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=\S*\Z")
_SCRIPT_RUNNERS = {"npm": ("run", "run-script"), "pnpm": ("run",), "yarn": ("run",)}

REGISTRY_HOSTS = frozenset({"registry.npmjs.org", "registry.yarnpkg.com"})  # the public registry, by its two names
# A dependency that is fetched from a Git repository, as a package.json or a lock file writes it: a Git URL,
# a hosting shorthand (github:owner/name, owner/name), an archive of a hosting site's commit.
_GIT_SPEC = re.compile(r"^(git\+|git://|git@|github:|gitlab:|bitbucket:|gist:)|\.git(#|$)"
                       r"|^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(#.*)?$|^https://codeload\.github\.com/")
_GIT_URL = re.compile(r"^(git\+|git://|git@|github:|gitlab:|bitbucket:|gist:)|^https://codeload\.github\.com/")
# A repository of a hosting site named by its address alone: a package manager fetches it with Git.
_HOSTED_GIT = re.compile(r"https?://(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org)/[^/\s#]+/[^/\s#]+?(?:\.git)?/?(?:#.*)?\Z")
_GIT_LINE = re.compile(r"""^.*(?:git\+(?:https?|ssh|file)://|git://|git@[\w.-]+:|github:|\.git#|\#commit=|"""
                       r"""codeload\.github\.com/|type: git\b).*$""", re.M)
_HOST = re.compile(r"https?://(?:[^/@\s\"']*@)?([A-Za-z0-9.-]+)")
# Where a lock file that is not npm's says what a package is fetched from (yarn 1's ``resolved``, pnpm's
# ``tarball``), and where it names a local path.
_FETCHED_HOST = re.compile(r"""(?:\bresolved\s+"?|\btarball:\s*"?)https?://(?:[^/@\s"']*@)?([A-Za-z0-9.-]+)""")
_LOCAL_LINE = re.compile(r"""(?<![A-Za-z0-9_-])(?:link|portal|file):([^\s"'#,}]+?)(?=::|[\s"'#,}]|$)""")
# The part of a version after its three numbers (a pre-release, a build): a release of Node has none, and
# against a release a comparator means the same without it.
_PARTIAL = re.compile(r"v?(\d{1,6}|[xX*])(?:\.(\d{1,6}|[xX*]))?(?:\.(\d{1,6}|[xX*])(?:[-+][0-9A-Za-z.+-]{1,60})?)?\Z")
_COMPARATOR = re.compile(r"(\^|~>|~|>=|<=|>|<|=)?(.*)\Z")
_VERSION = re.compile(r"v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})\s*\Z")
_PACKAGE_MANAGER = re.compile(r"(npm|pnpm|yarn|bun)@(\d+)[0-9A-Za-z.+_-]*\Z")
_SHA256_LINE = re.compile(r"^([0-9a-f]{64})\s+\*?(\S+)$", re.M)
_WORKSPACE_ITEM = re.compile(r"""^\s*-\s*(['"]?)([^'"#\n]+?)\1\s*(?:#.*)?$""")


def _partial(text):
    """The version ``text`` names as (major, minor, patch), None for a part it leaves out or leaves
    open (``18``, ``18.x``); None where it is no such version."""
    found = _PARTIAL.match(text)
    if not found:
        return None
    parts = [None if part is None or part in "xX*" else int(part) for part in found.groups()]
    for position, part in enumerate(parts):
        if part is None:  # the parts after an open one are open too
            parts[position:] = [None] * (3 - position)
            break
    return tuple(parts)


def _bounds(comparator):
    """What one comparator of a range allows, as (the lowest version, the first version above), None
    for no bound on that side; None where the comparator is not read."""
    operator, rest = _COMPARATOR.match(comparator).groups()
    version = _partial(rest.strip())
    if version is None:
        return None
    major, minor, patch = version
    low = (major or 0, minor or 0, patch or 0)
    above = (None if major is None else (major + 1, 0, 0) if minor is None
             else (major, minor + 1, 0) if patch is None else (major, minor, patch + 1))
    if major is None:
        return (None, None) if operator in (None, "=", ">=", "<=", "^", "~", "~>") else None
    if operator in (None, "="):
        return low, above
    if operator == ">=":
        return low, None
    if operator == ">":
        return above, None
    if operator == "<":
        return None, low
    if operator == "<=":
        return None, above
    if operator == "^":  # up to the next change of the first part that is not zero
        return low, ((major + 1, 0, 0) if major or minor is None else (0, minor + 1, 0) if minor or patch is None
                     else (0, 0, patch + 1))
    return low, (major + 1, 0, 0) if minor is None else (major, minor + 1, 0)  # ~: the same minor line


def satisfies(version, spec):
    """Whether the Node release ``version`` (major, minor, patch) lies in the range ``spec``, in the
    grammar a package.json's ``engines`` uses: comparators joined by spaces, alternatives by ``||``,
    ``a - b``, ``^``, ``~``, open parts. True or False; None for no range at all and for a range of
    which any part is not read (a tag, a word): a range is one statement, and half of one is none.
    A pre-release or build part of a comparator is left out: against a release it changes nothing."""
    if not isinstance(spec, str) or not spec.strip():
        return None
    unread, allowed = False, False
    for alternative in spec.split("||"):
        alternative = re.sub(r"(\^|~>|~|>=|<=|>|<|=)\s+", r"\1", alternative.strip())
        hyphen = re.fullmatch(r"(\S+)\s+-\s+(\S+)", alternative)
        comparators = [">=" + hyphen[1], "<=" + hyphen[2]] if hyphen else (alternative.split() or ["*"])
        bounds = [_bounds(comparator) for comparator in comparators]
        if any(bound is None for bound in bounds):
            unread = True
        elif all((low is None or tuple(version) >= low) and (above is None or tuple(version) < above)
                 for low, above in bounds):
            allowed = True
    return None if unread else allowed


def _json(path, limit):
    """The JSON object in the file at ``path``; {} with a reason where it is none that can be read."""
    try:
        if path.stat().st_size > limit:
            return {}, "it is larger than this version reads"
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):  # RecursionError: nested deeper than the parser goes
        return {}, "it does not parse as JSON"
    return (value, None) if isinstance(value, dict) else ({}, "it holds no object")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pattern(glob):
    """A workspace pattern as an expression over a directory's path: ``*`` stays inside one name,
    ``**`` crosses directories."""
    parts = re.split(r"(\*\*/?|\*)", glob.strip().strip("/").removeprefix("./"))
    return re.compile("".join(".*" if part.startswith("**") else "[^/]*" if part == "*" else re.escape(part)
                              for part in parts) + r"\Z")


def _leaves(path):
    """Whether a path a project writes (a workspace pattern, a local dependency's target) names a
    place outside the directory it is read from: an absolute one, or one that goes up out of it."""
    path = path.strip()
    return (path.startswith(("/", "~/", "\\")) or path == "~" or bool(re.match(r"[A-Za-z]:", path))
            or os.path.normpath(path.replace("\\", "/")).split("/")[0] == "..")


def _has_symlink_component(root, name):
    """Whether ``name`` or any ancestor directory between ``root`` and ``root / name`` is a symbolic link."""
    current = root
    for part in PurePosixPath(str(name).replace("\\", "/")).parts:
        if part in ("", "."):
            continue
        current = current / part
        if current.is_symlink():
            return True
    return False


def _own_file(root, name):
    """Refuse the project's file ``name`` where it or any ancestor directory is a symbolic link
    or resolves outside ``root``: an environment is made from the files the repository itself holds,
    read and copied by one rule."""
    target = root / name
    if _has_symlink_component(root, name) or (target.exists() and not target.resolve().is_relative_to(root.resolve())):
        raise ValueError(name + " is a symbolic link: a Node environment is made from files the repository "
                         "itself holds")


def _local_target(spec):
    """The path a dependency's spec names, where a package manager reads the spec as a local path:
    after ``file:``, ``link:`` or yarn's ``portal:``, or the spec itself where it is written as a
    path (``./x``, ``../x``, ``/x``, ``~/x``, a drive). None for any other spec."""
    for prefix in ("file:", "link:", "portal:"):
        if spec.startswith(prefix):
            target = spec[len(prefix):]
            return target[2:] if target.startswith("///") else target
    # A path of the home directory is ``~`` alone or ``~/…``: ``~5.4.5`` is a range of versions.
    if spec.startswith(("./", "../", "/", "~/")) or spec in (".", "..", "~") or re.match(r"[A-Za-z]:[\\/]", spec):
        return spec
    return None


def _specs(data):
    """The (name, spec) pairs of a package.json that a package manager installs from: its four
    tables of dependencies, and what overrides them (npm's ``overrides``, which nest; yarn's
    ``resolutions``; pnpm's ``pnpm.overrides``)."""
    for table in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        for name, spec in (data.get(table) if isinstance(data.get(table), dict) else {}).items():
            if isinstance(name, str) and isinstance(spec, str):
                yield name, spec

    def overridden(value, name, depth=0):
        if isinstance(value, str):
            yield name, value
        elif isinstance(value, dict) and depth < 8:
            for key, inner in value.items():
                if isinstance(key, str):
                    yield from overridden(inner, name if key == "." else key, depth + 1)
    pnpm = data.get("pnpm") if isinstance(data.get("pnpm"), dict) else {}
    for table in (data.get("overrides"), data.get("resolutions"), pnpm.get("overrides")):
        yield from overridden(table if isinstance(table, dict) else {}, "")


def _workspace_overrides(root):
    """The (name, spec) pairs under ``overrides:`` of the root's pnpm-workspace.yaml (pnpm 10 reads
    them there), each a line ``name: spec`` below it. The file is read for that one table without a
    YAML parser: an entry that is more than a name and a plain value on one line is refused
    (ValueError), since what it overrides a dependency with cannot be read with certainty."""
    try:
        lines = (root / "pnpm-workspace.yaml").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return []
    found, inside = [], False
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            inside = bool(re.match(r"overrides\s*:\s*(#.*)?$", line))
            if re.match(r"overrides\s*:\s*\S", line) and not inside:
                raise ValueError("The overrides of pnpm-workspace.yaml are not one entry a line: this version does "
                                 "not read them")
            continue
        if inside:
            entry = re.fullmatch(r"\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s:'\"#][^:#]*?))\s*:\s*"
                                 r"(?:'([^']*)'|\"([^\"]*)\"|([^\s#'\"{\[|>&*!][^#]*?))\s*(?:#.*)?", line)
            if entry is None:
                raise ValueError("An override of pnpm-workspace.yaml is not a name and a plain value on one line: "
                                 "this version does not read it")
            groups = entry.groups()
            found.append((next(part for part in groups[:3] if part is not None).strip(),
                          next(part for part in groups[3:] if part is not None).strip()))
    return found


def _lock_locals(text, lock):
    """The local paths a lock file that is not npm's names, each as (the directory it is relative
    to, or None where the file does not say, the path): pnpm's lock file names a workspace's own
    under ``importers``, yarn's in the locator after the path; anything else is not placed."""
    found, importer, inside = [], None, False
    for line in text.splitlines():
        if lock == "pnpm-lock.yaml":
            if not line.startswith((" ", "\t")) and line.strip():
                inside, importer = line.startswith("importers:"), None
            elif inside and (named := re.match(r"  (?:'([^']+)'|\"([^\"]+)\"|([^\s:'\"][^:]*)):\s*$", line)):
                importer = next(part for part in named.groups() if part)
        for match in _LOCAL_LINE.finditer(line):
            target = match.group(1)
            if target.startswith("///"):
                target = target[2:]
            place = importer if lock == "pnpm-lock.yaml" else None
            locator = re.search(r"::locator=[^\s\"']*?workspace%3A([^\s\"'&]*)", line)
            if locator:
                place = re.sub(r"%2F", "/", locator.group(1), flags=re.I)
            found.append((place, target))
    return found


def _sources(root, manifests, lock):
    """Where the project's dependencies come from other than a registry's archives, read from the
    package.json files ``manifests`` (paths from ``root``) and the lock file ``lock``:

    - ``git``: the packages fetched from a Git repository, by name where the file gives one, and
      ``git_lock_entries``, how many entries of a lock file that is not npm's name one. A package
      manager builds such a package with the package's own ``prepare`` script, also where it is told
      to run no script, so a host has to allow them (request).
    - ``local``: the directories of the repository that a dependency names as a local path, in
      any form a package manager takes one (_local_target), in a table of dependencies or of
      overrides; their package.json is copied like a workspace's. A path is placed from the
      directory of the file that names it. One that leaves the repository, or names anything but
      a directory with a package.json, is refused (ValueError): the package manager would link a
      place of the host into the dependency directory. A local path of a lock file that this
      version cannot place inside the repository is refused too, rather than passed.
    - ``other_hosts``: the hosts the lock file fetches packages from other than the public
      registry's (the addresses of its packages alone, not every address it mentions)."""
    git, local, placed, entries, hosts = set(), [], set(), 0, set()

    def inside(directory, target, what):
        """The place of the local path ``target`` named from ``directory``, a path from the root; refused
        where it leaves the repository."""
        written = target.replace("\\", "/")
        place = os.path.normpath(os.path.join(directory or ".", written))
        if (written.startswith(("/", "~/")) or written == "~" or re.match(r"[A-Za-z]:", written)
                or place == ".." or place.startswith("../")):
            raise ValueError(what + " is a local path that leaves the repository")
        return place

    pending, seen = list(manifests), set()
    resolved_root = root.resolve()
    while pending:
        manifest = pending.pop(0)
        if manifest in seen:
            continue
        seen.add(manifest)
        data, _ = _json(root / manifest, 2 * 1024 * 1024)
        directory = str(PurePosixPath(manifest).parent)
        for name, spec in [*_specs(data), *(_workspace_overrides(root) if manifest == MANIFEST else [])]:
            target = _local_target(spec)
            if target is not None:
                what = "The dependency %s of %s" % (name[:80] or "(an override)", manifest)
                place = inside(directory, target, what)
                manifest_rel = (place + "/" + MANIFEST) if place != "." else MANIFEST
                manifest_path = root / manifest_rel
                if (not manifest_path.is_file() or _has_symlink_component(root, manifest_rel)
                        or not manifest_path.resolve().is_relative_to(resolved_root)):
                    raise ValueError(what + " is a local path that is no directory of the repository with a "
                                     "package.json (an archive is not supported)")
                placed.add(place)
                if place != "." and place not in local:
                    if len(local) >= MAX_WORKSPACES:
                        raise ValueError("More than %d local dependencies are not supported" % MAX_WORKSPACES)
                    local.append(place)
                    if manifest_rel not in seen:
                        pending.append(manifest_rel)
            elif _GIT_SPEC.search(spec) or _HOSTED_GIT.match(spec):
                git.add(name[:120])
    text = ""
    if lock is not None:
        try:
            if (root / lock).stat().st_size > MAX_LOCK_BYTES:
                raise ValueError("The lock file " + lock + " is larger than this version reads")
            text = (root / lock).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        packages = None
        if lock in MANAGERS["npm"]["locks"]:
            data, _ = _json(root / lock, MAX_LOCK_BYTES)
            packages = data.get("packages") if isinstance(data.get("packages"), dict) else None
        if packages is not None:
            for key, entry in packages.items():
                resolved = entry.get("resolved") if isinstance(entry, dict) else None
                if not isinstance(resolved, str) or not key:
                    continue
                target = _local_target(resolved)
                if entry.get("link") is True or target is not None:  # a workspace or a local package: a path from the root
                    inside("", resolved if target is None else target, "What the lock file gives for the package " + key[:120])
                elif _GIT_URL.search(resolved) or _HOSTED_GIT.match(resolved):
                    git.add(key.rpartition("node_modules/")[2][:120])
                elif (host := _HOST.match(resolved)):
                    hosts.add(host.group(1).lower())
        else:  # another manager's lock file, or an old one of npm: its lines are read
            entries = len(_GIT_LINE.findall(text))
            hosts = {host.lower() for host in _FETCHED_HOST.findall(text)}
            for directory, target in _lock_locals(text, lock):
                what = "The local path %s of the lock file" % target[:120]
                if directory is None and os.path.normpath(target.replace("\\", "/")).startswith(".."):
                    # Relative to a package the file does not name here: placed only as a manifest placed it.
                    if not any(os.path.normpath(os.path.join(known, target)) in placed | {"."}
                               for known in {str(PurePosixPath(manifest).parent) for manifest in manifests}):
                        raise ValueError(what + " cannot be placed inside the repository by this version")
                else:
                    inside(directory, target, what)
    return {"git": sorted(git)[:MAX_NAMED], "git_count": len(git), "git_lock_entries": entries,
            "local": local[:MAX_WORKSPACES], "other_hosts": sorted(hosts - REGISTRY_HOSTS)[:MAX_NAMED]}


def _workspaces(root, data, held):
    """The directories of the project's workspaces: those of the files ``held`` that hold a
    package.json and match a pattern the root declares (``workspaces`` of its package.json, or the
    list ``packages`` of a pnpm-workspace.yaml), without the ones a ``!`` pattern leaves out."""
    declared = data.get("workspaces")
    declared = declared.get("packages") if isinstance(declared, dict) else declared
    patterns = [item for item in declared if isinstance(item, str)] if isinstance(declared, list) else []
    try:
        lines = (root / "pnpm-workspace.yaml").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        lines = []
    listed = False
    for line in lines:  # the one list this file is read for; the rest of it is the package manager's
        if re.match(r"packages\s*:", line):
            listed = True
        elif listed and (item := _WORKSPACE_ITEM.match(line)):
            patterns.append(item.group(2).strip())
        elif listed and line.strip() and not line.startswith((" ", "\t", "#")):
            listed = False
    for item in patterns:
        if _leaves(item.removeprefix("!")):
            # nanolize copies nothing from outside, but the package manager reads the pattern itself and would
            # link a directory of the host into the dependency directory that is lent to every check.
            raise ValueError("The workspace pattern %r leaves the repository" % item[:80])
    wanted = [_pattern(item) for item in patterns if not item.startswith("!")]
    unwanted = [_pattern(item[1:]) for item in patterns if item.startswith("!")]
    directories = sorted({str(PurePosixPath(name).parent) for name in held
                          if PurePosixPath(name).name == MANIFEST and len(PurePosixPath(name).parts) > 1})
    return [directory for directory in directories
            if any(pattern.match(directory) for pattern in wanted)
            and not any(pattern.match(directory) for pattern in unwanted)][:MAX_WORKSPACES]


def read_project(root, held=None):
    """What the Node project at the root of ``root`` says of how it is installed, read as data:
    its package manager (``packageManager``, else the lock file's, else npm), the lock file, the Node
    it asks for (``engines.node`` and a version file), its workspaces, and what of ``.npmrc`` is
    applied. ``held`` is the repository's files (test_environment._held_files), read when it is not
    given. Raises ValueError where there is nothing to install an environment from: no package.json
    at the root, one that does not parse, or a package manager this version does not run."""
    root = Path(root)
    if not (root / MANIFEST).is_file():
        raise ValueError("A Node environment is made from the package.json at the repository's root; there is none")
    _own_file(root, MANIFEST)
    data, problem = _json(root / MANIFEST, 2 * 1024 * 1024)
    if problem:
        raise ValueError("The repository's package.json was not read: " + problem)
    declared = data.get("packageManager") if isinstance(data.get("packageManager"), str) else None
    named = _PACKAGE_MANAGER.match(declared or "")
    locks = [(manager, name) for manager, table in MANAGERS.items() for name in table["locks"]
             if (root / name).is_file()]
    other = sorted(name for name in ecosystems.lock_files(NODE) + ("bun.lockb", "bun.lock")
                   if (root / name).is_file() and name not in {name for _, name in locks})
    manager = named.group(1) if named else locks[0][0] if locks else "bun" if other else "npm"
    if manager not in MANAGERS:
        raise ValueError("The project is installed with " + manager + ", which this version does not run "
                         "(npm, pnpm and yarn are)")
    lock = next((name for tool, name in locks if tool == manager), None)
    for name in [*([lock] if lock else []), *MANAGERS[manager]["beside"]]:
        _own_file(root, name)
    if held is None:
        from .test_environment import _held_files
        held = _held_files(root)
    engines = data.get("engines") if isinstance(data.get("engines"), dict) else {}
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    version_file = None
    for name in ecosystems.version_files(NODE):
        try:
            lines = (root / name).read_text(encoding="utf-8").split()
        except (OSError, ValueError):
            continue
        if lines:
            version_file = {"name": name, "value": lines[0][:40]}
            break
    settings, unapplied = {}, []
    try:
        npmrc = (root / ".npmrc").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        npmrc = []
    for line in npmrc:
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key or key.startswith(("#", ";")):
            continue
        if key == "legacy-peer-deps" and value.strip().lower() == "true":
            settings[key] = True
        elif re.fullmatch(r"[A-Za-z0-9_.@:/-]{1,80}", key):
            unapplied.append(key)  # the key alone: a value may be a credential
    workspaces = _workspaces(root, data, held)
    for directory in workspaces:
        _own_file(root, directory + "/" + MANIFEST)
    sources = _sources(root, [MANIFEST, *(directory + "/" + MANIFEST for directory in workspaces)], lock)
    asked = engines.get("node") if isinstance(engines.get("node"), str) else None
    return {
        "name": data.get("name") if isinstance(data.get("name"), str) else None,
        "package_manager": manager, "package_manager_declared": declared[:80] if declared else None,
        "modern_yarn": manager == "yarn" and (bool(named and int(named.group(2)) >= 2)
                                              or (root / ".yarnrc.yml").is_file()),
        "lock_file": lock, "other_lock_files": sorted({name for _, name in locks if name != lock} | set(other)),
        # A range longer than MAX_RANGE is shown cut, with a mark that no reader takes for a comparator: it
        # is then "unverified", never a verdict on the part that was kept.
        "node_asked": {"engines": asked if asked is None or len(asked) <= MAX_RANGE else asked[:MAX_RANGE] + " …",
                       "version_file": version_file},
        "workspaces": workspaces, "sources": sources,
        "npmrc": {"applied": settings, "not_applied": sorted(set(unapplied))[:MAX_NAMED]},
        "scripts": {name: text[:MAX_SCRIPT] for name, text in list(scripts.items())[:MAX_SCRIPTS]
                    if isinstance(name, str) and isinstance(text, str)},
        "packages": sorted({name for table in ("dependencies", "devDependencies")
                            if isinstance(data.get(table), dict) for name in data[table]
                            if isinstance(name, str)})[:MAX_PACKAGES],
    }


def _commands(script):
    """The commands of a script line, each a list of words, as a shell would split them; None where
    the line is more than commands joined by ``&&``, ``||`` or ``;`` (a pipe, a redirection, a
    substitution, an unclosed quote): such a line means what it means only in a shell."""
    if re.search(r"[`$<>()|&;\n\r]", re.sub(r"&&|\|\||;", " ", script)):
        return None  # a line break ends a command for a shell: such a script is several
    try:
        words = shlex.split(re.sub(r"(&&|\|\||;)", r" \1 ", script))
    except ValueError:
        return None
    commands, current = [], []
    for word in words:
        if word in ("&&", "||", ";"):
            commands.append(current)
            current = []
        else:
            current.append(word)
    return [command for command in [*commands, current] if command]


def _started(command, scripts, depth=0):
    """What a command of a script starts, as (runner, its arguments, the variables set before it),
    following a script that runs another script (with what that one is given after ``--``): a
    runner of RUNNERS, or None for anything else."""
    variables = {}
    while command and (_ASSIGNMENT.match(command[0]) or command[0] == "cross-env"):
        if command[0] != "cross-env":  # a variable set before the program: the check's own to set
            name, _, value = command[0].partition("=")
            variables[name] = value
        command = command[1:]
    if not command:
        return None
    program, rest = command[0], command[1:]
    found = None
    if program in ("npx", "pnpx") or (program in ("pnpm", "yarn", "npm") and rest[:1] == ["exec"]):
        found = _started(rest[1:] if rest[:1] == ["exec"] else rest, scripts, depth)
    elif program in RUNNERS and program != "node-test":
        found = program, rest, {}
    elif program == "node" and "--test" in rest:
        found = "node-test", [word for word in rest if word != "--test"], {}
    elif program in _SCRIPT_RUNNERS and depth < SCRIPT_DEPTH:
        given = rest[rest.index("--") + 1:] if "--" in rest else []  # what the script it runs is given
        rest = rest[:rest.index("--")] if "--" in rest else rest
        name = (rest[1] if rest[:1] and rest[0] in _SCRIPT_RUNNERS[program] and len(rest) > 1
                else rest[0] if rest and (program != "npm" or rest[0] == "test") else None)
        for line in ([scripts[name]] if name in scripts else []):
            inner = _commands(line) or []
            for position, words in enumerate(inner):
                started = _started(words, scripts, depth + 1)
                if started:
                    # What is given after -- goes to the script's last command, as its runner appends it.
                    found = (started[0], [*started[1], *(given if position == len(inner) - 1 else [])], started[2])
                    break
        if found is None and name not in scripts and program != "npm":
            found = _started(rest, scripts, depth + 1)  # pnpm and yarn start a program of the project by its name
    return (found[0], found[1], {**variables, **found[2]}) if found else None


def _passed_on(arguments, runner):
    """The arguments of a script's command that a check passes on, and whether all of them could be.
    A flag of the runner's own table (``dropped``) is left out on purpose, with its value: the word
    that follows a flag that takes one, and a ``true`` or ``false`` after any other (the check ends,
    and writes the report it is given). An argument that needs a shell to mean what it means (a
    pattern, a quote, a variable) cannot be passed on: the script is then run as it is written."""
    table = RUNNERS[runner]
    kept, whole, skip = [], True, None
    for word in arguments:
        flag = word.partition("=")[0]
        named = next((name for name in table["dropped"] if flag == name or flag.startswith(name + ".")), None)
        if skip == "value" or (skip == "boolean" and word in ("true", "false")):
            skip = None
        elif skip == "dotted" and not word.startswith("-"):
            # After a dotted option (--coverage.reporter text): its value, or the first test filter. Which of
            # the two only the runner knows, so the script is run as it is written.
            whole, skip = False, None
        elif named:
            skip = (None if "=" in word else "value" if named in table["valued"]
                    else "dotted" if flag != named else "boolean")
        elif _PLAIN.match(word):
            kept.append(word)
            skip = None
        else:
            whole, skip = False, None
    return kept, whole


def proposed_checks(project, node="node", npm="npm", path=None, installed=None):
    """The checks that run the project's own tests, proposed from its scripts (``project``:
    read_project): for every script whose name is ``test`` or starts with ``test:``, one check for
    the first test runner it starts; and, where a script was not read as starting a runner and a
    runner of DIRECT is among the project's dependencies (vitest: it finds its tests by its own
    configuration, where a Jest that a script wraps is told its configuration by that script),
    one check that starts that runner itself (its ``script`` is None, and its notes say which
    scripts were not followed and why). Each entry is {"name", "script", "runner", "cases", "check",
    "notes"}; ``check`` has the form a manifest's check has (name, argv, compare, timeout, and
    ``env`` with a PATH where ``path`` gives one), ``cases`` says whether its cases are compared one
    by one (the argv holds {junit_path}).

    ``node`` and ``npm`` begin the argv: the words in a proposal, the environment's own programs in
    its receipt. ``installed`` is the directory an installation was made in: a runner whose entry
    file is not there is looked for where its package says (``bin``), and the entry says
    ``"installed": false`` when the package is not there at all."""
    scripts, entries = project["scripts"], []
    names = [name for name in scripts if name == "test" or name.startswith("test:")][:MAX_CHECKS]
    used, unread, flags = set(), [], []
    for name in names:
        commands = _commands(scripts[name])
        started = next((found for command in commands or [] if (found := _started(command, scripts))), None)
        notes = []
        runner, arguments, variables = started if started else (None, [], {})
        kept, whole = _passed_on(arguments, runner) if runner else ([], False)
        if runner and whole and not (runner == "vitest" and kept[:1] and kept[0] in ("bench", "typecheck", "related")):
            if variables:
                notes.append("the script sets " + ", ".join(sorted(variables)) + " before the test runner: the check "
                             "sets the same in its env")
            if runner == "node-test":
                argv = [node, "--test", *NODE_TEST_REPORT, *kept]
                notes.append("the Node test runner's case report names no file before Node 22: two tests of one "
                             "name in two files of this check are one case there, with the worse outcome; give "
                             "the runner one file a check where that matters")
            else:
                table = RUNNERS[runner]
                entry = table["entry"]
                if installed is not None and not (Path(installed) / entry).is_file():
                    entry = _entry(Path(installed), runner)
                    if entry is None:
                        notes.append(runner + " is not installed in the environment: this check cannot run")
                        entry = table["entry"]
                if runner == "vitest" and kept[:1] and kept[0] in ("run", "watch", "dev"):
                    kept = kept[1:]  # the script's own mode: a check runs once
                argv = [node, entry, *table["once"], *kept, *(table["report"] or ())]
                if table["report"] is None:
                    notes.append(runner + " writes no case report by an argument: the check is compared by its "
                                 "exit status, not case by case")
            if commands and len(commands) > 1:
                notes.append("the script runs %d commands; the check runs the test runner alone" % len(commands))
        else:
            # What the script does is not one runner's command line: it is run as the script, by npm.
            unread.append(name + ": " + (
                "only a shell runs it as it is written" if commands is None
                else "it starts " + " ".join(commands[0][:2])[:60] + ", no test runner this version reads" if not started
                else "one of its arguments needs a shell" if not whole else "it runs another mode of the runner"))
            # The options the script itself is written with: what a runner started without the script does not get.
            flags.extend(flag for flag in _SCRIPT_FLAG.findall(scripts[name]) if flag not in flags)
            runner, argv, variables = None, [npm, "run", name], {}
            notes.append("the script is run as it is written (npm run): no test runner this version knows was "
                         "read out of it, so it is compared by its exit status, not case by case")
        label = runner or ("npm-" + name.replace(":", "-"))
        label = label if label not in used else label + "-" + name.replace(":", "-")
        used.add(label)
        check = {"name": label, "argv": argv, "compare": "exit", "timeout": CHECK_TIMEOUT}
        if path or variables:
            check["env"] = {**variables, **({"PATH": path} if path else {})}
        cases = any(JUNIT in word for word in argv)
        entries.append({"name": label, "script": name, "runner": runner, "cases": cases,
                        "check": check, "notes": notes,
                        **({"installed": False} if any("is not installed" in note for note in notes) else {})})
    # A project whose scripts wrap its runner (``node scripts/run-tests.mjs``) would get no check with a case
    # report, so no case to compare and no test file to name. Where the runner that writes one by an argument is
    # among the project's dependencies and no script was read as starting it, it is also proposed directly.
    for runner in DIRECT:
        if not unread or runner in used or runner not in (project.get("packages") or ()):
            continue
        table, notes = RUNNERS[runner], []
        entry = table["entry"]
        if installed is not None and not (Path(installed) / entry).is_file():
            entry = _entry(Path(installed), runner) or entry
            if not (Path(installed) / entry).is_file():
                notes.append(runner + " is not installed in the environment: this check cannot run")
        others = sorted(name for name in RUNNERS if name != runner and name in (project.get("packages") or ()))
        notes.insert(0, "no script of the project was read as starting " + runner + " (" + "; ".join(unread)[:300]
                     + "). " + runner + " is among the project's dependencies, so this check starts it directly, "
                     "with its own configuration and without what a script adds. It finds its tests itself, and "
                     "that can be another set than the scripts run: where a script gives its runner a "
                     "configuration or a project, or where the tests are another runner's"
                     + (" (the scripts are written with " + ", ".join(flags[:8]) + ")" if flags else "")
                     + (" (" + " and ".join(others) + " " + ("is" if len(others) == 1 else "are")
                        + " among the dependencies too)" if others else "")
                     + ". Look at the cases it runs on the original before you rely on it, and give it a test "
                     "file or directory as an argument for a check of one capability. The scripts' own checks "
                     "stay proposed beside it.")
        check = {"name": runner, "argv": [node, entry, *table["once"], *table["report"]], "compare": "exit",
                 "timeout": CHECK_TIMEOUT, **({"env": {"PATH": path}} if path else {})}
        used.add(runner)
        entries.append({"name": runner, "script": None, "runner": runner, "cases": True, "check": check, "notes": notes,
                        **({"installed": False} if any("is not installed" in note for note in notes) else {})})
    return entries


def _entry(installed, runner):
    """The entry file of the runner's package as the installed package itself names it (``bin`` of
    its package.json), as a path from the installation's directory; None where it is not installed."""
    data, problem = _json(installed / "node_modules" / runner / MANIFEST, 2 * 1024 * 1024)
    binary = data.get("bin")
    binary = binary.get(runner) if isinstance(binary, dict) else binary
    if problem or not isinstance(binary, str) or ".." in PurePosixPath(binary).parts or binary.startswith("/"):
        return None
    entry = (PurePosixPath("node_modules") / runner / binary).as_posix()
    return entry if (installed / entry).is_file() else None


NOT_SUPPORTED = (
    "a package that needs its install script (a native add-on): no lifecycle script runs, the receipt names it",
    "a private registry, and a project's .npmrc beyond legacy-peer-deps",
    "a package.json that is not at the repository's root",
    "yarn's Plug'n'Play, bun, and Windows",
)


def describe(root, held):
    """What a test environment proposal says of the Node project at the root of ``root`` (None where
    its root holds no package.json; ``refused`` with the reason where no environment can be made
    from the one there): what a Node environment would be made from
    (``environment``: the package manager and its command, the lock file, the Node the project asks
    for, how many workspaces), the checks its test scripts give (proposed_checks, with the words
    ``node`` and ``npm`` where a receipt has its own paths), the installation checks for the package
    (installation_steps), and what is not supported."""
    try:
        project = read_project(root, held)
    except ValueError as error:
        if not (Path(root) / MANIFEST).is_file():
            return None
        return {"environment": None, "refused": str(error)[:300], "checks": [],
                "installation": {"checks": [], "notes": []}, "not_supported": list(NOT_SUPPORTED)}
    table = MANAGERS[project["package_manager"]]
    arguments = (YARN_MODERN if project["modern_yarn"] and project["lock_file"]
                 else table["locked"] if project["lock_file"] else table["unlocked"])
    sources = project["sources"]
    return {"environment": {"ecosystem": "node", "package_manager": project["package_manager"],
                            "install": [project["package_manager"], *arguments], "lock_file": project["lock_file"],
                            "node_asked": project["node_asked"], "workspaces": len(project["workspaces"]),
                            "npmrc_not_applied": project["npmrc"]["not_applied"],
                            # Dependencies fetched from Git: the host has to allow them (git_dependencies).
                            "git_dependencies": sources["git"], "git_lock_entries": sources["git_lock_entries"],
                            "other_hosts": sources["other_hosts"]},
            "checks": proposed_checks(project),
            # The installation checks a host can pass on (installation_checks of a review).
            "installation": installation_steps(root),
            "not_supported": list(NOT_SUPPORTED)}


# The smoke step of an installation: a module file beside the installed package imports it by its name, as a
# program that depends on it would, and the step ends as that import ends. A file, because a bare name is
# resolved from where the importing file lies, and a step cannot choose its working directory.
_IMPORT_ENTRY = ("const fs = require('fs'), path = require('path'), run = require('child_process').spawnSync;"
                 "const file = path.join(process.argv[1], 'nanolize-import.mjs');"
                 "fs.writeFileSync(file, 'await import(' + JSON.stringify(process.argv[2]) + ')\\n');"
                 "const done = run(process.execPath, [file], {stdio: 'inherit'});"
                 "process.exit(done.status === null ? 1 : done.status)")
_REQUIRE_ENTRY = _IMPORT_ENTRY.replace("nanolize-import.mjs", "nanolize-require.cjs").replace("'await import('", "'require('")


def _entry_request(data, name):
    """How a program that depends on the package loads its entry, read from package.json: ("import",
    what to import) or ("require", what to require), or (None, why no step is proposed), or (None,
    None) where the package names no entry at all. ``exports`` decides where it is there: its root
    (a string, a list, ``"."``, or conditions without a subpath), else its first plain subpath; a
    root that only ``require`` reaches is required, and one no condition of Node's reaches is not
    loaded. Without ``exports``, ``main`` is the entry (``module`` alone is none that Node loads)."""
    exports = data.get("exports")
    if exports is None:
        return ("import", name) if isinstance(data.get("main"), str) else (None, None)
    target, specifier = exports, name
    if isinstance(exports, dict) and any(isinstance(key, str) and key.startswith(".") for key in exports):
        if "." in exports:
            target = exports["."]
        else:
            subpath = next((key for key in exports if isinstance(key, str) and re.fullmatch(r"\./[A-Za-z0-9_@.-]+(?:/[A-Za-z0-9_@.-]+)*", key)
                            and not key.endswith((".json", ".css"))), None)
            if subpath is None:
                return None, ("exports of package.json names no root and no plain subpath: no step that imports "
                              "the package is proposed")
            target, specifier = exports[subpath], name + subpath[1:]
    if isinstance(target, list):
        target = next((item for item in target if isinstance(item, (str, dict))), None)
    if isinstance(target, str):
        return "import", specifier
    if isinstance(target, dict):
        if any(condition in target for condition in ("import", "default", "node")):
            return "import", specifier
        if "require" in target:
            return "require", specifier
    return None, ("exports of package.json gives " + specifier + " under no condition a Node program loads it by "
                  "(import, require, node, default): no step that loads it is proposed")


_PACKAGE_NAME = re.compile(r"(?:@[a-z0-9][a-z0-9._~-]*/)?[a-z0-9][a-z0-9._~-]*\Z")
_PACKAGE_VERSION = re.compile(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?\Z")
_RELATIVE_FILE = re.compile(r"(?:\./)?[A-Za-z0-9_@][A-Za-z0-9_@.+-]*(?:/[A-Za-z0-9_@][A-Za-z0-9_@.+-]*)*\Z")
INSTALL_TIMEOUT = 1800  # seconds a step that installs or builds may take


_MANAGER_VERSION = re.compile(r"\d+(?:\.\d+){0,2}(?:-[0-9A-Za-z.]+)?\Z")  # of packageManager, without its digest


def _lock_step(root, quiet, needs=None, wanted="what that script needs"):
    """The step that installs what the project's lock file names into the copy ({repo}), with the
    package manager the project is installed with and without lifecycle scripts, and the notes on
    it: (step or None, [notes]). ``needs`` is what a note on a step the host adds begins with (why
    the step is needed: unless given, for the packing of this package) and ``wanted`` what that
    step installs.

    npm installs its own lock file. pnpm and yarn 1 are fetched by npm, at the version package.json
    declares (``packageManager``), and keep their store or cache in {environment}: the step still
    starts with {npm}, and what it fetches lies in the installation's own scratch directory. No
    step is proposed for a project without a lock file, nor for yarn 2 and later, which npm does not
    fetch under yarn's name: the note then says what the host adds."""
    needs = needs or "packing this package runs a script of its own (build, prepack or prepare) and the project "
    step = {"name": "install-dependencies", "timeout": INSTALL_TIMEOUT}
    try:
        project = read_project(root)
    except ValueError:
        project = None
    manager = project["package_manager"] if project else "npm"
    if manager == "npm" or not project["lock_file"]:
        if any((Path(root) / lock).is_file() for lock in MANAGERS["npm"]["locks"]):
            return {**step, "argv": ["{npm}", "ci", "--prefix", "{repo}", *quiet]}, []
        return None, [needs + "has no lock file: add the step that installs " + wanted + " before the others"]
    if project["modern_yarn"]:
        return None, [needs + "is installed with yarn 2 or later, for which no step is proposed: add, before the "
                      "others, a step that starts {node} with the yarn the test environment fetched (below its "
                      "corepack directory) and installs the lock file into {repo} (install --immutable, with "
                      "YARN_NODE_LINKER=node-modules and YARN_ENABLE_SCRIPTS=0 in its env)"]
    declared = (project["package_manager_declared"] or "").partition("@")[2].partition("+")[0]
    version = declared if _MANAGER_VERSION.match(declared) else None
    package = manager + "@" + version if version else "yarn@1" if manager == "yarn" else manager
    fetched = ["{npm}", "exec", "--yes", "--package=" + package, "--", manager]
    notes = [] if version else [
        "package.json declares no version of " + manager + " (packageManager): install-dependencies fetches "
        + ("the newest yarn 1" if manager == "yarn" else "the current one, which has to read this lock file")
        + "; name the version in the step where another is needed"]
    if manager == "pnpm":
        return {**step, "argv": [*fetched, "install", "--frozen-lockfile", "--ignore-scripts", "--dir", "{repo}",
                                 "--store-dir", "{environment}/.pnpm/store", "--cache-dir", "{environment}/.pnpm/cache"]}, notes
    return {**step, "argv": [*fetched, "install", "--frozen-lockfile", "--ignore-scripts", "--non-interactive",
                             "--cwd", "{repo}", "--cache-folder", "{environment}/.yarn-cache"]}, notes


NO_ARCHIVE = "package.json states no name and version that an archive is named after: no installation check is proposed"
# What a job without an installation check ends as (job_tools.acceptance.caps), as a proposal and a review say it.
WITHOUT_INSTALLATION = "completed_with_gaps at best, with the gap installation_not_passed (not_configured)"


def _unnamed_root(root, data, problem):
    """What is proposed for a root whose package.json names no archive (a workspace root, an
    application): no installation check, since nothing here says what a user of the project
    installs, and what a host's own list is made from. ``checks`` stays empty, so that a list
    passed on as it is configures nothing: a step that only installs dependencies would pass for
    an edition that does not build or load. ``first_steps`` holds the one step that is sure (the
    lock file's install into the copy, _lock_step), ``workspaces`` the project's workspace
    packages (directory, name and version where they are well formed, whether it is private, and
    whether an archive could be named after it: ``packs``), the first MAX_NAMED of
    ``workspace_count``, and the notes say what the host adds after the first step, why, and what
    a job without any installation check ends as. A package.json that does not parse gives the
    one sentence it always gave."""
    if problem:
        return {"checks": [], "notes": [NO_ARCHIVE]}
    try:
        directories = read_project(root)["workspaces"]
    except ValueError:
        directories = []
    packages = []
    for directory in directories:
        if not _RELATIVE_FILE.match(directory):
            continue  # counted, not named: a name this answer does not repeat
        inner, failed = _json(Path(root) / directory / MANIFEST, 2 * 1024 * 1024)
        inner = {} if failed else inner
        named = inner.get("name") if isinstance(inner.get("name"), str) and _PACKAGE_NAME.match(inner["name"]) else None
        stated = (inner.get("version") if isinstance(inner.get("version"), str) and _PACKAGE_VERSION.match(inner["version"])
                  else None)
        packages.append({"directory": directory, "name": named, "version": stated, "private": inner.get("private") is True,
                         "packs": bool(named and stated)})
    quiet = ["--ignore-scripts", "--no-audit", "--no-fund"]
    step, said = _lock_step(root, quiet, "what builds or loads the project needs its dependencies, and the project ", "them")
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    what = ("the root of %d workspace%s and no package itself" % (len(directories), "" if len(directories) == 1 else "s")
            if directories else "no package that is packed as it stands")
    notes = [NO_ARCHIVE + " (checks is empty). This is " + what + ", and nothing here says what a user of the "
             "project installs. That is no reason to submit without an installation check: a job without one ends "
             + WITHOUT_INSTALLATION + ", whatever its checks say. Write the list yourself, from what follows."]
    if step:
        notes.append("first_steps holds the one step that is sure, the lock file's install into the copy ({repo})"
                     + (", which also links the workspaces' packages to each other by name" if directories else "")
                     + ". It proves nothing of an edition by itself: never pass it on alone.")
    notes.extend(said)
    notes.append(
        ("Add after it" if step else "Add after the step that installs the dependencies")
        + " (1) the step that makes what a user installs, which only the project says: its own build of "
        "the packages the selection keeps (package.json's scripts hold "
        + ("a build script, which may build far more than the selection keeps" if isinstance(scripts.get("build"), str)
           else "no build script: look for the build among the project's own scripts and its CI")
        + "; a build that writes where it stands is started from inside {repo}, and a program it needs, a Java for a "
        "compiler for instance, has to be on the step's PATH)"
        + (", or, for a workspace package that is published as its files stand (workspaces: packs true, private "
           "false), {npm} pack {repo}/<directory> --pack-destination {environment} and {npm} install --prefix "
           "{environment} of that archive" if any(package["packs"] and not package["private"] for package in packages)
           else "")
        + "; and (2) a {node} step that loads what (1) made and fails unless something of it is there (an export by "
        "its name): a list that loads nothing shows no installation.")
    notes.append("Try the whole list on the original before Submit (the trial of the checks, "
                 "capture_capability_baseline's trial, runs the installation checks of the list the review gets on a "
                 "copy of the original): a step that fails on the original is the list's fault, and is corrected "
                 "there. Submit without installation_checks only where no list passes on the original, and say so "
                 "with what the job then ends as.")
    return {"checks": [], **({"first_steps": [step]} if step else {}),
            **({"workspaces": packages[:MAX_NAMED], "workspace_count": len(directories)} if directories else {}),
            "notes": notes}


def installation_steps(root):
    """The installation checks proposed for the package at the root of ``root``, in the form
    workflow.check_installation takes ({npm}, {node}, {repo}, {environment}), with notes: pack the
    package as it would be published, install the archive in an empty place, and import its entry
    (or start its program). Before them, where packing needs the project built: install its lock
    file with the project's own package manager (_lock_step) and run its ``build`` script. Read
    from package.json as data. Where the package has no name and version an archive is named
    after, no check is proposed (``checks`` is empty) and the answer says what a host's own list
    begins with and what it adds (_unnamed_root)."""
    data, problem = _json(Path(root) / MANIFEST, 2 * 1024 * 1024)
    name, version = data.get("name"), data.get("version")
    if (problem or not isinstance(name, str) or not _PACKAGE_NAME.match(name)
            or not isinstance(version, str) or not _PACKAGE_VERSION.match(version)):
        return _unnamed_root(root, data, problem)
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}
    archive = name.lstrip("@").replace("/", "-") + "-" + version + ".tgz"  # as npm pack names it
    quiet = ["--ignore-scripts", "--no-audit", "--no-fund"]
    builds = isinstance(scripts.get("build"), str)
    packs = any(isinstance(scripts.get(script), str) for script in ("prepack", "prepare"))
    checks, notes = [], []
    if builds or packs:
        step, said = _lock_step(root, quiet)
        checks.extend([step] if step else [])
        notes.extend(said)
        if builds:
            checks.append({"name": "build", "timeout": INSTALL_TIMEOUT, "argv": ["{npm}", "run", "build", "--prefix", "{repo}"]})
    checks.append({"name": "pack", "timeout": CHECK_TIMEOUT,
                   "argv": ["{npm}", "pack", "{repo}", "--pack-destination", "{environment}",
                            *(["--ignore-scripts"] if builds or not packs else [])]})
    checks.append({"name": "install-archive", "timeout": INSTALL_TIMEOUT,
                   "argv": ["{npm}", "install", "--prefix", "{environment}", "{environment}/" + archive, *quiet]})
    how, what = _entry_request(data, name)
    if how:
        checks.append({"name": how + "-entry", "timeout": CHECK_TIMEOUT,
                       "argv": ["{node}", "-e", _IMPORT_ENTRY if how == "import" else _REQUIRE_ENTRY, "{environment}", what]})
    elif what:
        notes.append(what)
    binary = data.get("bin")
    binaries = {name.rpartition("/")[2]: binary} if isinstance(binary, str) else binary if isinstance(binary, dict) else {}
    for program, file in list(binaries.items())[:3]:
        if isinstance(program, str) and isinstance(file, str) and _RELATIVE_FILE.match(file):  # a path inside the package
            checks.append({"name": "run-" + re.sub(r"[^A-Za-z0-9_.-]", "-", program)[:40], "timeout": CHECK_TIMEOUT,
                           "argv": ["{node}", "{environment}/node_modules/" + name + "/" + file.removeprefix("./"), "--help"]})
            notes.append("run-" + program + " starts the program with --help, which is a guess: give it the "
                         "arguments with which this program ends successfully")
    if not how and not what and not any(check["name"].startswith("run-") for check in checks):
        notes.append("package.json names no entry (main, exports) and no program (bin): the archive is "
                     "installed and nothing of it is started")
    return {"checks": checks, "notes": notes}


def lent_by_checks(manifest):
    """The dependency directories a manifest's checks need lent, where it states none itself: those
    of the one Node environment its checks run with, in the manifest's own form (the receipt's
    ``capability_manifest``); None where no check runs with one, or the checks run with several.
    A check runs with an environment when it starts ``node`` or ``npm`` by name with that
    environment's ``bin`` first on the PATH of its ``env`` (as its receipt proposes checks), or
    names the program there by its path."""
    from .test_environment import RECEIPT, _read
    found = {}
    checks = manifest.get("checks") if isinstance(manifest, dict) else None
    for check in checks if isinstance(checks, list) else []:
        argv = check.get("argv") if isinstance(check, dict) else None
        if not isinstance(argv, list) or not argv or not isinstance(argv[0], str):
            continue
        env = check.get("env") if isinstance(check.get("env"), dict) else {}
        first = str(env.get("PATH") or "").split(os.pathsep)[0]
        place = (Path(argv[0]).parent if os.path.isabs(argv[0]) and Path(argv[0]).name in ("node", *TOOLS)
                 else Path(first) if argv[0] in ("node", *TOOLS) and os.path.isabs(first) else None)
        if place is None or place.name != BIN or str(place.parent) in found:
            continue
        receipt = _read(place.parent / RECEIPT) or {}
        entries = (receipt.get("capability_manifest") or {}).get("dependency_directories") \
            if isinstance(receipt.get("capability_manifest"), dict) else None
        if (receipt.get("operation") == "test_environment" and receipt.get("ecosystem") == "node"
                and receipt.get("status") == "ready" and isinstance(entries, list) and entries):
            found[str(place.parent)] = entries
    return next(iter(found.values())) if len(found) == 1 else None


def node_check(version, asked):
    """How the Node release ``version`` stands to what the project asks (``node_asked`` of
    read_project): ``engines`` is "satisfied", "unsatisfied", "unverified" (a range that is not read)
    or "not_stated"; ``version_file`` is "exact", "same_major", "other_major", "unverified" (an alias
    such as lts/*) or "not_stated"."""
    engines = asked.get("engines")
    file = (asked.get("version_file") or {}).get("value")
    named = _partial(file) if file else None
    return {
        "engines": "not_stated" if not engines else {True: "satisfied", False: "unsatisfied"}.get(
            satisfies(version, engines), "unverified"),
        "version_file": ("not_stated" if not file else "unverified" if named is None or named[0] is None
                         else "other_major" if named[0] != version[0]
                         else "exact" if all(part is None or part == have for part, have in zip(named, version))
                         and None not in named else "same_major"),
    }


def acceptable(version, asked):
    """Whether a Node that is already there is used for the project: ``engines`` does not exclude it,
    and a version file does not name another major line."""
    check = node_check(version, asked)
    return check["engines"] != "unsatisfied" and check["version_file"] != "other_major"


def node_version(node, env):
    """The release of the Node at ``node`` as (major, minor, patch), asked of it; ValueError where it
    does not answer as a Node does."""
    from .test_environment import _capture
    try:
        found = _VERSION.match(_capture([str(node), "--version"], None, env, timeout=60).strip())
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError("%s did not answer --version as a Node does (%s)" % (node, type(error).__name__)) from None
    except Exception as error:  # a timeout of the subprocess module
        raise ValueError("%s did not answer --version in time (%s)" % (node, type(error).__name__)) from None
    if not found:
        raise ValueError("%s did not answer --version as a Node does" % node)
    return tuple(int(part) for part in found.groups())


def target():
    """This machine as the release directory names it: the entry of a release's ``files`` and the
    part of an archive's name; None where no official archive is known for it."""
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    if arch is None:
        return None
    if platform.system() == "Linux":
        return {"file": "linux-" + arch, "archive": "linux-" + arch}
    if platform.system() == "Darwin":
        return {"file": "osx-" + arch + "-tar", "archive": "darwin-" + arch}
    return None


def choose_release(index, asked, machine):
    """The release to fetch for what the project asks, out of the release directory's index (a list of
    {"version": "v20.18.1", "files": [...], "lts": <name or false>}): one with a build for
    ``machine`` that ``engines`` does not exclude; the release a version file names in full, else
    the newest of the major line or the long-term-support line it names; long-term-support releases
    before others. Its version as (major, minor, patch), or None where there is none."""
    file = ((asked.get("version_file") or {}).get("value") or "").lower()
    named = _partial(file) if file else None
    line = file.removeprefix("lts/") if file.startswith("lts/") else None
    releases = []
    for entry in index if isinstance(index, list) else []:
        found = _VERSION.match(str(entry.get("version", ""))) if isinstance(entry, dict) else None
        if (not found or machine["file"] not in (entry.get("files") or [])
                or satisfies(tuple(map(int, found.groups())), asked.get("engines")) is False):
            continue
        version, lts = tuple(map(int, found.groups())), entry.get("lts") or None
        if named and named[0] is not None and named[0] != version[0]:
            continue
        if line and line != "*" and str(lts or "").lower() != line:
            continue
        if line == "*" and not lts:
            continue
        releases.append((bool(lts), version))
    if named and named[0] is not None:  # the release the file names, where there is one, before the line's newest
        exact = [item for item in releases if all(part is None or part == have for part, have in zip(named, item[1]))]
        releases = exact or releases
    return max(releases)[1] if releases else None


class _SecureRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to an https address: the digest a release is held to is read over
    the same channel as the release, so the channel must not be given up on the way."""

    def redirect_request(self, request, stream, code, message, headers, new_url):
        if not new_url.lower().startswith("https://"):
            raise ValueError("the server redirected to an address that is not https")
        return super().redirect_request(request, stream, code, message, headers, new_url)


def _download(url, limit, deadline):
    """The bytes at ``url``, at most ``limit`` of them and no later than ``deadline``."""
    with urllib.request.build_opener(_SecureRedirects).open(url, timeout=FETCH_SECONDS) as answer:
        parts, size = [], 0
        while True:
            part = answer.read(1024 * 1024)
            if not part:
                return b"".join(parts)
            size += len(part)
            if size > limit:
                raise ValueError("more than %d bytes" % limit)
            if time.monotonic() > deadline:
                raise TimeoutError("the environment's time ended")
            parts.append(part)


def _unpack(data, home, top):
    """Unpack the archive ``data`` of one Node release into the new directory ``home`` without its
    leading directory ``top``. Every entry is a file, a directory or a relative link that stays
    inside the release, and none lies below a link of the archive or at a name that is taken: each
    link alone can stay inside while a chain of them leads out, so no entry is placed through one,
    and where every link leads is asked of the disk once all are unpacked. Anything else refuses the archive
    (it was held to its digest, and is still not trusted to place files), and what was unpacked of a
    refused archive is removed."""
    home.mkdir(parents=True)
    inside, links = os.path.realpath(home), set()
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if not parts or parts[0] != top or ".." in parts or member.name.startswith("/"):
                    raise ValueError("the archive holds an entry outside its release directory")
                if len(parts) == 1:
                    continue
                inner = parts[1:]
                if any(inner[:length] in links for length in range(1, len(inner))):
                    raise ValueError("the archive holds an entry below one of its own links")
                place = home.joinpath(*inner)
                if member.isdir():
                    if place.is_symlink():
                        raise ValueError("the archive names an entry twice")
                    place.mkdir(parents=True, exist_ok=True)
                elif member.isreg():
                    place.parent.mkdir(parents=True, exist_ok=True)
                    # A new file of this name, never one that is there: a link at the name is not followed.
                    descriptor = os.open(place, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                                         0o755 if member.mode & 0o111 else 0o644)
                    with archive.extractfile(member) as source, os.fdopen(descriptor, "wb") as copy:
                        shutil.copyfileobj(source, copy)
                elif member.issym():
                    leads = os.path.normpath(os.path.join(*inner[:-1], member.linkname))
                    if member.linkname.startswith("/") or leads == ".." or leads.startswith("../"):
                        raise ValueError("the archive holds a link that leads out of its release directory")
                    place.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(member.linkname, place)
                    links.add(inner)
                else:
                    raise ValueError("the archive holds an entry that is no file, directory or link")
            # A link's own words can stay inside while the way they describe passes through another link and
            # ends outside: where each leads is asked of the disk once all of them are there.
            for inner in links:
                leads = os.path.realpath(home.joinpath(*inner))
                if leads != inside and not leads.startswith(inside + os.sep):
                    raise ValueError("the archive holds a link that leads out of its release directory")
    except BaseException as error:
        shutil.rmtree(home, ignore_errors=True)
        if isinstance(error, FileExistsError):
            raise ValueError("the archive names an entry twice") from None
        raise


def fetch_node(home, asked, deadline, *, dist=NODE_DIST, read=_download, machine=None):
    """Fetch the official build of Node for this machine that the project's request allows
    (choose_release) and unpack it into ``home``. The archive is held to the SHA-256 that the
    release's SHASUMS256.txt states for it. Returns {"version", "url", "sha256"}; ValueError says
    why none was fetched (no build for this machine, no release that the request allows, a digest
    that differs). ``read`` fetches a URL's bytes; a test gives its own."""
    machine = machine or target()
    if machine is None:
        raise ValueError("no official build of Node is known for this machine (%s %s)"
                         % (platform.system(), platform.machine()))
    version = choose_release(json.loads(read(dist + "/index.json", MAX_INDEX_BYTES, deadline)), asked, machine)
    if version is None:
        raise ValueError("no release of Node with a build for this machine satisfies what the project asks")
    name = "node-v%d.%d.%d" % version
    archive = name + "-" + machine["archive"] + ".tar.gz"
    base = dist + "/v%d.%d.%d/" % version
    stated = {file: digest for digest, file in _SHA256_LINE.findall(
        read(base + "SHASUMS256.txt", MAX_INDEX_BYTES, deadline).decode("utf-8", errors="replace"))}
    if archive not in stated:
        raise ValueError("the release's SHASUMS256.txt names no " + archive)
    data = read(base + archive, MAX_ARCHIVE_BYTES, deadline)
    found = hashlib.sha256(data).hexdigest()
    if found != stated[archive]:
        raise ValueError("the fetched " + archive + " does not have the SHA-256 its release states")
    _unpack(data, home, name + "-" + machine["archive"])
    return {"version": "%d.%d.%d" % version, "url": base + archive, "sha256": found}


def request(root, output, mode, requirements, python, node, timeout, index_url, extra_index_urls,
            git_dependencies=False):
    """The request of a Node environment as its record holds it, after what can be refused before
    anything is made: a mode, an argument that is Python's, a project there is nothing to install
    from (read_project), dependencies fetched from Git unless ``git_dependencies`` allows them (the
    package manager runs such a package's own ``prepare`` script whatever it is told), and a Node
    the host names that is none or that the project excludes."""
    from .test_environment import _allowed_environment
    if mode != "create":
        raise ValueError("A Node environment holds what the project's lock file names and takes no addition: "
                         "after the lock file changed, create a new environment in a new directory")
    if requirements or python is not None or index_url is not None or extra_index_urls:
        raise ValueError("requirements, python and the package indexes are a Python environment's; a Node "
                         "environment installs the project's lock file (node names a Node to use)")
    if type(git_dependencies) is not bool:
        raise ValueError("git_dependencies must be true or false")
    project = read_project(root)
    sources = project["sources"]
    if (sources["git_count"] or sources["git_lock_entries"]) and not git_dependencies:
        raise ValueError(
            "The project installs dependencies from Git ("
            + (", ".join(sources["git"][:10]) + (" and %d more" % (sources["git_count"] - 10)
                                                 if sources["git_count"] > 10 else "")
               if sources["git_count"] else "%d entries of its lock file" % sources["git_lock_entries"])
            + "). A package manager builds such a package with the package's own prepare script, also where it "
            "is told to run no script, so the installation would run code of those repositories. Allow it "
            "with git_dependencies=true after the user has agreed; the receipt then names them.")
    if node is not None:
        if not isinstance(node, str) or "\x00" in node or not Path(node).is_absolute() or not Path(node).is_file():
            raise ValueError("node must be the absolute path of a Node executable")
        version = node_version(node, _allowed_environment())
        if not acceptable(version, project["node_asked"]):
            raise ValueError("Node %d.%d.%d does not satisfy what the project asks (engines %s, %s); name a "
                             "compatible node, or none: one is then looked for on PATH or fetched"
                             % (*version, project["node_asked"]["engines"] or "not stated",
                                (project["node_asked"]["version_file"] or {}).get("value") or "no version file"))
    return {"mode": "create", "ecosystem": "node", "repository": str(root), "output_dir": str(output),
            "node": node, "timeout": float(timeout), "git_dependencies": git_dependencies}


def _scripted(lock_path):
    """The packages a package-lock.json marks as having an install script (``hasInstallScript``), by
    name; None where the lock file is another manager's or is not read, so nothing is known."""
    if lock_path is None or lock_path.name not in MANAGERS["npm"]["locks"]:
        return None
    data, problem = _json(lock_path, MAX_LOCK_BYTES)
    packages = data.get("packages")
    if problem or not isinstance(packages, dict):
        return None
    return sorted({key.rpartition("node_modules/")[2] for key, entry in packages.items()
                   if isinstance(entry, dict) and entry.get("hasInstallScript") is True and key})


def _left(staging, workspaces):
    """The dependency directories an installation left in ``staging``: the root's and each
    workspace's, as {"path": the directory's path in a tree, "directory": where its content is}."""
    found = []
    for directory in ["", *workspaces]:
        for name in ecosystems.dependency_directories(NODE):
            place = staging / directory / name
            if place.is_dir() and not place.is_symlink():
                found.append({"path": (directory + "/" if directory else "") + name, "directory": str(place)})
    return found


def prepare(output, status):
    """Run the preparation ``status`` of the Node environment in ``output`` (the detached worker's
    body, test_environment._prepare) and write the receipt; returns it."""
    from . import test_environment as base
    request_, root = status["request"], Path(status["request"]["repository"])
    env = base._allowed_environment()
    steps, receipt = [], {}
    deadline = time.monotonic() + request_["timeout"]
    project = read_project(root)
    asked = project["node_asked"]

    def at(name):
        status["step"] = name
        base._save(output / base.STATUS, status)

    def started(process):
        status["installer"] = base.process_identity(process.pid)
        base._save(output / base.STATUS, status)

    def failed(reason):
        return finish("failed", reason)

    def scripts(marked):
        """What the receipt says of lifecycle scripts: none was asked to run; ``packages`` are the ones the
        lock file marks as needing theirs (None: it does not say); ``git_prepare`` are the dependencies
        fetched from Git, whose own prepare script the package manager runs all the same."""
        sources = project["sources"]
        return {"run": False, "packages": None if marked is None else marked[:MAX_NAMED],
                **({} if marked is None else {"count": len(marked)}),
                **({"git_prepare": sources["git"], "git_prepare_count": sources["git_count"],
                    "git_lock_entries": sources["git_lock_entries"]}
                   if sources["git_count"] or sources["git_lock_entries"] else {})}

    def finish(state, reason=None):
        receipt.update({
            "schema_version": 1, "operation": "test_environment", "ecosystem": "node",
            "created_at": status["claimed_at"], "id": status["id"], "status": state,
            **({"reason": reason} if reason else {}),
            "repository": str(root), "node_asked": asked,
            "package_manager": {"name": project["package_manager"], "declared": project["package_manager_declared"],
                                **receipt.pop("manager", {})},
            "manifest": MANIFEST, "workspaces": project["workspaces"][:MAX_NAMED],
            "workspace_count": len(project["workspaces"]), "npmrc": project["npmrc"],
            "steps": steps, "time_limit_seconds": request_["timeout"],
            "installation_duration_seconds": round(base._spent(steps), 3), "log_path": str(output / base.LOG),
            "limitations": list(LIMITATIONS),
        })
        base._save(output / base.RECEIPT, receipt)
        return receipt

    with (output / base.LOG).open("ab", buffering=0) as log:
        # A Node that satisfies the project: the host's, the one on PATH, else the official build.
        at("find_node")
        node, source, origin = request_["node"], "named", None
        if node is None:
            found = shutil.which("node", path=env.get("PATH"))
            try:
                if found and acceptable(node_version(found, env), asked):
                    node, source = os.path.abspath(found), "path"
            except ValueError:
                pass
        if node is None:
            at("fetch_node")
            begun = time.monotonic()
            log.write(("\n$ fetch Node from " + NODE_DIST + "\n").encode())
            try:
                origin = fetch_node(output / NODE_HOME, asked, deadline)
                node, source = str(output / NODE_HOME / "bin" / "node"), "fetched"
                steps.append({"name": "fetch_node", "status": "passed", **origin,
                              "duration_seconds": round(time.monotonic() - begun, 3)})
            except Exception as error:  # the network, the server's answer, the archive: each is why none was fetched
                log.write((type(error).__name__ + ": " + str(error)[:300] + "\n").encode())
                steps.append({"name": "fetch_node", "status": "timed_out" if isinstance(error, TimeoutError)
                              else "failed", "error": type(error).__name__,
                              "duration_seconds": round(time.monotonic() - begun, 3)})
                return failed("fetch_node_" + steps[-1]["status"])
        try:
            version = node_version(node, env)
        except ValueError:
            return failed("node_does_not_run")
        links = output / BIN
        links.mkdir(exist_ok=True)
        os.symlink(node, links / "node")
        for name in TOOLS:
            if (Path(node).parent / name).exists():
                os.symlink(str(Path(node).parent / name), links / name)
        searched = env.get("PATH", os.defpath)  # the caller's PATH, before the environment's own bin
        env = {**env, "PATH": str(links) + os.pathsep + searched}
        receipt.update(node=str(links / "node"), node_version="%d.%d.%d" % version, node_source=source,
                       node_origin=origin or {"path": os.path.realpath(node)}, node_check=node_check(version, asked),
                       bin=str(links))
        # The package manager: npm is the Node's own; another is the one on PATH, else corepack's.
        manager = project["package_manager"]
        if manager == "npm":
            program = [str(links / "npm")] if (links / "npm").exists() else None
        else:
            on_path = shutil.which(manager, path=env["PATH"])
            # corepack: the caller's before the Node's own, which can be too old to take a current manager.
            corepack = shutil.which("corepack", path=searched) or (str(links / "corepack") if (links / "corepack").exists() else None)
            program = [on_path] if on_path else [corepack, manager] if corepack else None
        if program is None:
            return failed("package_manager_missing")
        # The manifests alone, copied: the installation runs outside the repository.
        at("copy_manifests")
        staging = output / PROJECT
        table = MANAGERS[manager]
        copied = {}
        packages = [*project["workspaces"], *(directory for directory in project["sources"]["local"]
                                               if directory not in project["workspaces"])]
        resolved_root = root.resolve()
        for name in [MANIFEST, *([project["lock_file"]] if project["lock_file"] else []), *table["beside"],
                     *(directory + "/" + MANIFEST for directory in packages)]:
            origin_file = root / name
            if (origin_file.is_file() and not _has_symlink_component(root, name)
                    and origin_file.resolve().is_relative_to(resolved_root)):
                (staging / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin_file, staging / name)
                copied[name] = _sha256(staging / name)
        lock_path = staging / project["lock_file"] if project["lock_file"] else None
        arguments = list(YARN_MODERN if project["modern_yarn"] and lock_path else
                         table["locked"] if lock_path else table["unlocked"])
        if manager == "npm" and project["npmrc"]["applied"].get("legacy-peer-deps"):
            arguments.append("--legacy-peer-deps")
        # Whatever a manager fetches or keeps stays inside the environment's directory, said by argv where the
        # manager takes it and by its own variables: pnpm puts its store at the top of the project's file
        # system when nothing names one, corepack keeps a manager it fetches in the home directory.
        cache, store = output / "cache", output / "store"
        if manager == "npm":
            arguments += ["--cache", str(cache)]
        elif manager == "pnpm":
            arguments += ["--store-dir", str(store)]
        elif not project["modern_yarn"]:
            arguments += ["--cache-folder", str(cache)]
        env = {**env, **(YARN_ENVIRONMENT if manager == "yarn" else {}),
               "npm_config_cache": str(cache), "npm_config_store_dir": str(store), "YARN_CACHE_FOLDER": str(cache),
               "YARN_GLOBAL_FOLDER": str(output / "yarn"), "COREPACK_HOME": str(output / "corepack"),
               # pnpm keeps a cache of what registries answer, its state and its data where these three say,
               # else under the home directory.
               "XDG_CACHE_HOME": str(output / "xdg" / "cache"), "XDG_STATE_HOME": str(output / "xdg" / "state"),
               "XDG_DATA_HOME": str(output / "xdg" / "data"),
               "COREPACK_ENABLE_DOWNLOAD_PROMPT": "0", "npm_config_update_notifier": "false", "CI": "1"}
        try:
            manager_version = base._capture([*program, "--version"], str(staging), env).strip()[:40]
        except Exception:  # it is asked again by the installation itself, which then says why
            manager_version = None
        receipt["manager"] = {"version": manager_version, "argv": [*program, *arguments]}
        receipt.update(lock_file=({"path": project["lock_file"], "sha256": copied[project["lock_file"]]}
                                  if lock_path else None),
                       other_lock_files=project["other_lock_files"], manifests=copied, project_dir=str(staging),
                       local_packages=project["sources"]["local"][:MAX_NAMED],
                       other_hosts=project["sources"]["other_hosts"], install_scripts=scripts(None))
        at("install_dependencies")
        steps.append({"name": "install_dependencies", **base._run([*program, *arguments], str(staging), log,
                                                                 deadline, env, started),
                      "allowed_seconds": round(request_["timeout"], 1)})
        # A download cache goes: its content is installed. pnpm's store stays, the installed files are links
        # to it; so does the package manager corepack fetched, which a later check may start.
        shutil.rmtree(cache, ignore_errors=True)
        shutil.rmtree(output / "yarn", ignore_errors=True)
        shutil.rmtree(output / "xdg", ignore_errors=True)
        if steps[-1]["status"] != "passed":
            return failed("install_dependencies_" + steps[-1]["status"])
        at("record_dependencies")
        scripted = _scripted(lock_path if lock_path else staging / "package-lock.json")
        from . import dependencies as lending
        left = _left(staging, packages)
        for entry in left:
            # Where a bundler or a test runner keeps what it writes as it runs. A check may write below a lent
            # directory only into a directory of such a name that the install holds (it then gets an empty one
            # of its own), so each is made here: vitest and vite write a cache there on every run.
            for name in lending.SCRATCH:
                try:
                    (Path(entry["directory"]) / name).mkdir(exist_ok=True)
                except OSError:
                    pass  # the install left something else of that name: it stays as it is
        # The checks start `node` by its name, found first on the PATH each sets: a check that names a program
        # by an absolute path of this host is no portable one, and a job could not export its verification bundle.
        checks = proposed_checks(project, "node", "npm", str(links) + os.pathsep + CHECK_PATH, staging)
        receipt.update(
            dependencies=left,
            checks=checks,
            # What goes into the capability manifest as it stands here: the field that lends the dependency
            # directories to every tree a check runs in (dependencies.FIELD), and the checks that can run.
            capability_manifest={lending.FIELD: left[:lending.MAX],
                                 "checks": [entry["check"] for entry in checks if entry.get("installed", True)]},
            **({"dependencies_not_lent": len(left) - lending.MAX} if len(left) > lending.MAX else {}),
            install_scripts=scripts(scripted),
            usage=("Copy nothing of capability_manifest.dependency_directories: planning fills the capability "
                   "manifest's dependency_directories with it by itself, for a manifest that names none and whose "
                   "checks run with this environment (they start node, npm, npx or corepack by name with "
                   + str(links) + " first on the PATH of their env, as capability_manifest.checks do, or by its "
                   "path there), and every check then finds the project's dependencies at their path in whatever "
                   "tree it runs in. capability_manifest.checks are the checks proposed from the project's test "
                   "scripts, in the form a manifest declares a check: give each to the capabilities its tests "
                   "cover. Write any other check the same way: `node` as its program, and in its env a PATH "
                   "that begins with " + str(links) + "."))
    return finish("ready")
