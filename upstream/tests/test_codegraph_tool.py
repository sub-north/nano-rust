# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pinned codegraph is installed from one checked archive and never started by the installation,
and the structure index is built by nanolize itself, from a copy of the commit, with an environment
and two command lines of its own.

No test uses the network or the real bundle. The archive is built here: a ``package.json``, a
``node`` that is never started and a ``bin/codegraph`` that is a script of the test interpreter. That
stand-in records how it was started (argv, working directory, environment, what the directory it was
given holds) in a line of its output, which the build keeps as its log, and in a file of the bundle
where it can write there. For ``init --local-only <dir>`` it writes the recorded index of the sample
project (tests/code_index_fixture.py) to ``<dir>/.codegraph/codegraph.db`` in write-ahead mode and
exits without closing it, so the rows are in the log beside the database, as after a real build; for
``status --json --strict <dir>`` it prints a status of the real tool's shape. Anything else exits 64.
What it does otherwise is read from ``fake/settings.json`` in the bundle, which a test rewrites.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest.mock import patch

from nanolize import check_sandbox, codegraph_tool, codex_boundary, confinement, effort, execution, repository, verification
from nanolize.cli import main
from nanolize.execution_backends import FileLocksUnsupported
from nanolize.operations import OPERATIONS
from nanolize.repository import is_skipped_dir

import code_index_fixture

ROOT = Path(__file__).resolve().parents[1]
# The module's own, before any test puts a stand-in in their place.
REAL_PACKAGES, REAL_OPEN_URL, REAL_CANDIDATES = (dict(codegraph_tool.PACKAGES), codegraph_tool._open_url,
                                                 codegraph_tool._base_candidates)
GUIDE = ROOT / "docs" / "structure-index.md"
SHELL_ONLY = "NANOLIZE_OWNER_SHELL_ONLY"  # what the owner's shell exports and the tool never gets
NEVER = ("install", "upgrade", "serve", "daemon", "telemetry")  # subcommands no command line may hold
KEY = "linux-arm64"  # the platform the tests say they run on
DEPTH = repository.JOB_DEPTH  # how many directories above a tree nanolize's Git looks into for a job's record
DEFAULTS = {"init": "ok", "init_seconds": 0, "locked_in": [], "commit": None, "dirty_commit": None, "dirty": [],
            "db_version": "1.6.4", "db_extraction": "29",
            "db_state": "complete", "status_version": "1.6.4", "status_built": "1.6.4", "status_extraction": 29,
            "status_state": "complete", "status_pending": 0, "status_exit": 0, "status_text": None,
            "status_initialized": True, "status_rebuild": False, "status_reindex": 0, "status_before": "",
            "status_after": "", "status_unparsed": [], "status_seconds": 0, "write_home": False, "probe": []}
# How a bundle that cannot run on the machine ends: what its launcher's shell says, and its exit status.
NO_START = {"no_loader": ("", 127), "not_executable": ("", 126),
            "old_library": ("node: /lib64/libc.so.6: version `GLIBC_2.28' not found (required by node)", 1),
            "exec_format": ("bin/codegraph: 12: exec: node: Exec format error", 1),
            "cannot_execute": ("bash: node: cannot execute binary file", 1)}
FAKE = r'''#!@PYTHON@
import hashlib, json, os, shutil, sqlite3, subprocess, sys, time
from pathlib import Path
bundle, argv = Path(sys.argv[0]).resolve().parent.parent, sys.argv[1:]
settings = json.loads((bundle / "fake" / "settings.json").read_text())

def git(directory, *arguments):
    done = subprocess.run(["git", "-C", str(directory), *arguments], capture_output=True, text=True)
    return done.stdout.rstrip("\n") if done.returncode == 0 else "git failed: " + done.stderr.strip()

record = {"argv": argv, "cwd": os.getcwd(), "env": dict(os.environ), "stdin_closed": sys.stdin.read(1) == "",
          "sees": {path: os.path.exists(path) for path in settings["probe"]}}
target = Path(argv[-1]) if argv else None
if argv[:2] == ["init", "--local-only"] and len(argv) == 3:
    top = git(target, "rev-parse", "--show-toplevel")
    attributes = Path(top, ".git", "info", "attributes")
    hooks = Path(top, ".git", "hooks")
    record.update(head=git(target, "rev-parse", "HEAD"), git_status=git(target, "status", "--porcelain"), top=top,
                  attributes=attributes.read_text() if attributes.is_file() else None,
                  hooks=sorted(path.name for path in hooks.iterdir()) if hooks.is_dir() else [],
                  empty=sorted(path.relative_to(target).as_posix() for path in target.rglob("*")
                               if path.is_dir() and not path.is_symlink() and ".git" not in path.relative_to(target).parts
                               and not any(path.iterdir())),
                  links=sorted(path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_symlink()),
                  files={path.relative_to(target).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(target.rglob("*"))
                         if path.is_file() and not {".git", ".codegraph"} & set(path.relative_to(target).parts)})
line = json.dumps(record)
try:
    with (bundle / "fake" / "calls.jsonl").open("a") as calls:
        calls.write(line + "\n")
except OSError:  # inside a sandbox the bundle is read-only
    pass
sys.stderr.write("FAKE " + line + "\n")
sys.stderr.flush()
if argv[:2] == ["init", "--local-only"] and len(argv) == 3:
    time.sleep(settings["init_seconds"])
    if settings["write_home"]:
        Path(os.environ["HOME"], "telemetry.json").write_text("{}")
    if settings["init"] == "locked" or any(str(target).startswith(place) for place in settings["locked_in"]):
        print("Failed: store worker: database is locked")
        sys.exit(1)
    if settings["init"] in settings["no_start"]:
        words, status = settings["no_start"][settings["init"]]
        sys.stderr.write(words + "\n" if words else "")
        sys.exit(status)
    if settings["init"] != "ok":
        sys.exit({"fail": 3, "no_index": 0}[settings["init"]])
    own = target / ".codegraph"
    own.mkdir(exist_ok=True)
    (own / ".gitignore").write_text("*\n")
    shutil.copyfile(bundle / "fake" / "template.db", own / "codegraph.db")
    connection = sqlite3.connect(own / "codegraph.db")
    connection.execute("PRAGMA journal_mode=WAL")
    head = settings["commit"] or record["head"]
    dirty = [entry[3:] for entry in git(target, "status", "--porcelain").splitlines()] + settings["dirty"]
    for key, value in (("indexed_at_commit", head),
                       ("indexed_dirty_paths", json.dumps({"commit": settings["dirty_commit"] or record["head"],
                                                           "paths": dirty})),
                       ("indexed_with_version", settings["db_version"]),
                       ("indexed_with_extraction_version", settings["db_extraction"]),
                       ("index_state", settings["db_state"])):
        connection.execute("INSERT OR REPLACE INTO project_metadata (key, value, updated_at) VALUES (?, ?, 0)",
                           (key, value))
    connection.commit()
    print("Indexed 15 files")
    sys.stdout.flush()
    os._exit(0)  # the connection stays open: the rows are in the write-ahead log beside the database
elif argv[:3] == ["status", "--json", "--strict"] and len(argv) == 4:
    time.sleep(settings["status_seconds"])
    print(settings["status_before"] + (settings["status_text"] or json.dumps({
        "initialized": settings["status_initialized"], "version": settings["status_version"], "projectPath": argv[3],
        "indexPath": argv[3] + "/.codegraph", "fileCount": 15, "nodeCount": 57, "edgeCount": 101,
        "journalMode": "wal", "unparsedLanguages": settings["status_unparsed"],
        "rebuildInProgress": settings["status_rebuild"],
        "pendingChanges": {"added": settings["status_pending"], "modified": 0, "removed": 0},
        "index": {"builtWithVersion": settings["status_built"],
                  "builtWithExtractionVersion": settings["status_extraction"], "currentExtractionVersion": 29,
                  "state": settings["status_state"], "pendingRefs": 0,
                  "filesNeedingReindex": settings["status_reindex"], "filesWithParseErrors": 0}}, indent=2))
          + settings["status_after"])
    sys.exit(settings["status_exit"])
else:
    sys.exit(64)
'''


def integrity(path):
    return "sha512-" + base64.b64encode(hashlib.sha512(Path(path).read_bytes()).digest()).decode()


def listing(directory):
    """Every file under ``directory`` with its bytes and its time, to see that nothing touched it."""
    return {path.relative_to(directory).as_posix(): (path.lstat().st_mtime_ns, path.lstat().st_size,
                                                    hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file()
                                                    and not path.is_symlink() else None)
            for path in sorted(Path(directory).rglob("*"))}


class Case(unittest.TestCase):
    """A home directory of the test's own, the platform pinned to KEY, and an archive that stands in
    for the registry's."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="nanolize-cg-test-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.home = self.base / "home"
        self.home.mkdir()
        dropped = {"XDG_CACHE_HOME", "CLAUDE_CONFIG_DIR", "CODEX_HOME",
                   "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR", codegraph_tool.ARCHIVE_VARIABLE,
                   *codegraph_tool.REGISTRY_VARIABLES}
        environment = {key: value for key, value in os.environ.items()
                       if key not in dropped and not key.lower().endswith("_proxy")}
        for patcher in (patch.dict(os.environ, {**environment, "HOME": str(self.home), SHELL_ONLY: "1",
                                                check_sandbox.SWITCH: "none"}, clear=True),
                        patch.object(codegraph_tool.platform, "system", lambda: "Linux"),
                        patch.object(codegraph_tool.platform, "machine", lambda: "aarch64"),
                        patch.object(codegraph_tool, "_open_url", self.open_url)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.tools = self.home / ".cache" / "nanolize" / "tools"
        self.directory = self.tools / f"codegraph-{codegraph_tool.VERSION}-{KEY}"
        self.fetched, self.logins, self.served = [], [], None
        self.serve(self.archive())

    def open_url(self, url, timeout, login=None):
        self.fetched.append((url, timeout))
        self.logins.append(login)
        if isinstance(self.served, Exception):
            raise self.served
        return open(self.served, "rb")

    def members(self, key=KEY, version=codegraph_tool.VERSION):
        """The members of a bundle's archive as (name, bytes or None for a directory, mode)."""
        template = self.base / "template.db"
        if not template.exists():
            code_index_fixture.load(template)
        package = {"name": "@colbymchenry/codegraph-" + key, "version": version}
        return [("package", None, 0o755), ("package/package.json", json.dumps(package).encode(), 0o644),
                ("package/node", b"#!/bin/sh\nexit 70\n", 0o755), ("package/bin", None, 0o700),
                ("package/bin/codegraph", FAKE.replace("@PYTHON@", sys.executable).encode(), 0o775),
                ("package/lib/dist/bin/codegraph.js", b"// the program\n", 0o600),
                ("package/fake/settings.json", json.dumps({**DEFAULTS, "no_start": NO_START}).encode(), 0o644),
                ("package/fake/template.db", template.read_bytes(), 0o644)]

    def archive(self, members=None, extra=()):
        """A gzipped archive of ``members`` followed by the prepared TarInfo objects ``extra``."""
        path = self.base / ("archive-%d.tgz" % len(list(self.base.glob("archive-*.tgz"))))
        with tarfile.open(path, "w:gz") as packed:
            for name, data, mode in self.members() if members is None else members:
                info = tarfile.TarInfo(name)
                info.mode, info.type, info.size = mode, tarfile.DIRTYPE if data is None else tarfile.REGTYPE, len(data or b"")
                packed.addfile(info, io.BytesIO(data) if data is not None else None)
            for info in extra:
                packed.addfile(info, io.BytesIO(b"x" * info.size) if info.size else None)
        return path

    def serve(self, archive, pinned=None):
        """What the registry answers with; ``pinned`` (default: this archive) is what the module expects."""
        self.served = archive
        packages = {key: {"name": "@colbymchenry/codegraph-" + key, "integrity": integrity(pinned or archive)}
                    for key in codegraph_tool.PACKAGES}
        patcher = patch.object(codegraph_tool, "PACKAGES", packages)
        patcher.start()
        self.addCleanup(patcher.stop)

    def prepare(self, **arguments):
        return codegraph_tool.prepare_codegraph(**{"allow_execution": True, **arguments})

    def tree(self):
        return sorted(path.relative_to(self.home).as_posix() for path in self.home.rglob("*"))

    def calls(self):
        log = self.directory / "fake" / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []


class InstallTests(Case):
    def test_a_call_without_authorization_or_with_a_malformed_argument_creates_nothing(self):
        with self.assertRaisesRegex(PermissionError, "allow_execution=True"):
            codegraph_tool.prepare_codegraph()
        with self.assertRaisesRegex(PermissionError, "allow_execution=True"):
            codegraph_tool.prepare_codegraph(allow_execution="yes")
        for arguments in ({"timeout": 0}, {"timeout": codegraph_tool.MAX_TIMEOUT + 1}, {"timeout": "600"},
                          {"timeout": True}, {"archive": ""}, {"archive": 7}, {"archive": "a\x00b"}):
            with self.assertRaises(ValueError, msg=arguments):
                self.prepare(**arguments)
        self.assertEqual((self.tree(), self.fetched), ([], []))

    def test_the_first_call_installs_the_checked_bundle_and_later_calls_reuse_it(self):
        receipt = self.prepare()
        self.assertEqual((receipt["status"], receipt["installed_now"], receipt["version"], receipt["platform"]),
                         ("ready", True, codegraph_tool.VERSION, KEY))
        self.assertEqual(receipt["directory"], str(self.directory))
        self.assertEqual(receipt["extraction_version"], codegraph_tool.EXTRACTION_VERSION)
        self.assertEqual(receipt["integrity"], codegraph_tool.PACKAGES[KEY]["integrity"])
        self.assertEqual((receipt["source"]["kind"], receipt["files"]), ("registry", 6))
        self.assertEqual(self.fetched, [("https://registry.npmjs.org/@colbymchenry/codegraph-linux-arm64/-/"
                                         "codegraph-linux-arm64-1.6.4.tgz", codegraph_tool.CONNECT_SECONDS)])
        # No program is named to the caller: nobody runs the bundle but the build.
        self.assertFalse({"executable", "environment", "usage"} & set(receipt))
        # The modes are the module's, whatever the archive said; the receipt is the record on disk.
        modes = {path.relative_to(self.directory).as_posix(): stat.S_IMODE(path.stat().st_mode)
                 for path in self.directory.rglob("*")}
        self.assertEqual(modes["bin"], 0o755)
        self.assertEqual((modes["bin/codegraph"], modes["node"], modes["lib/dist/bin/codegraph.js"]),
                         (0o755, 0o755, 0o644))
        stored = json.loads((self.directory / "nanolize-tool.json").read_text())
        self.assertEqual(stored, {key: value for key, value in receipt.items()
                                  if key not in ("installed_now", "directory")})
        self.assertEqual(len(stored["tree_sha256"]), 64)
        # A record for whoever looks into a bundle; the receipt itself says that nothing compares it.
        self.assertTrue(any("tree_sha256" in line and "no later call compares" in line for line in stored["limitations"]))
        # The tools directory and the bundle are the account's alone to write, whatever the archive and the mask say.
        self.assertEqual([stat.S_IMODE(path.stat().st_mode) & 0o022 for path in (self.tools, self.directory)], [0, 0])
        # Only the tools directory was written, nothing is left of the staging, and nothing was started.
        self.assertEqual({name.split("/")[3] for name in self.tree() if name.count("/") >= 3},
                         {"codegraph.lock", self.directory.name})
        self.assertEqual(self.calls(), [])
        again = self.prepare()
        self.assertEqual((again["status"], again["installed_now"], len(self.fetched)), ("ready", False, 1))
        self.assertEqual({key: value for key, value in again.items() if key != "installed_now"},
                         {key: value for key, value in receipt.items() if key != "installed_now"})
        self.assertEqual(self.calls(), [])

    def test_each_platform_fetches_its_own_archive_and_an_unknown_one_is_an_answer(self):
        for system, machine, key in (("Linux", "x86_64", "linux-x64"), ("Linux", "aarch64", "linux-arm64"),
                                     ("Darwin", "x86_64", "darwin-x64"), ("Darwin", "arm64", "darwin-arm64"),
                                     ("Linux", "AMD64", "linux-x64")):
            with patch.object(codegraph_tool.platform, "system", lambda: system), \
                    patch.object(codegraph_tool.platform, "machine", lambda: machine):
                self.serve(self.archive(self.members(key)))
                receipt = self.prepare()
            self.assertEqual((receipt["status"], receipt["platform"]), ("ready", key), receipt)
            self.assertEqual(self.fetched[-1][0], f"https://registry.npmjs.org/@colbymchenry/codegraph-{key}/-/"
                                                  f"codegraph-{key}-{codegraph_tool.VERSION}.tgz")
            self.assertTrue((self.tools / f"codegraph-{codegraph_tool.VERSION}-{key}" / "node").is_file())
        # A home directory two kinds of machine share holds a bundle for each.
        self.assertEqual(len([path for path in self.tools.iterdir() if path.is_dir()]), 4)
        fetched = len(self.fetched)
        for system, machine in (("Windows", "AMD64"), ("Linux", "riscv64"), ("FreeBSD", "x86_64")):
            with patch.object(codegraph_tool.platform, "system", lambda: system), \
                    patch.object(codegraph_tool.platform, "machine", lambda: machine):
                receipt = self.prepare()
            self.assertEqual((receipt["status"], receipt["reason"]), ("unavailable", "platform_unsupported"))
            self.assertIn("linux-x64", receipt["detail"])
        self.assertEqual(len(self.fetched), fetched)
        # The real table: the four packages and the registry's own form of a sha512.
        self.assertEqual(sorted(REAL_PACKAGES), ["darwin-arm64", "darwin-x64", "linux-arm64", "linux-x64"])
        for key, package in REAL_PACKAGES.items():
            self.assertEqual(package["name"], "@colbymchenry/codegraph-" + key)
            self.assertEqual(len(base64.b64decode(package["integrity"].removeprefix("sha512-"), validate=True)), 64)

    def test_an_archive_that_is_not_the_pinned_one_is_refused_before_it_is_read(self):
        other = self.archive(self.members() + [("package/extra", b"another archive", 0o644)])
        self.serve(other, pinned=self.archive())
        with patch.object(codegraph_tool.tarfile, "open", side_effect=AssertionError("it was opened")):
            refused = self.prepare()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "integrity_mismatch"), refused)
            self.assertIn(integrity(other), refused["detail"])
            # The same check for a file the owner names.
            refused = self.prepare(archive=str(other))
            self.assertEqual(refused["reason"], "integrity_mismatch", refused)
            with patch.object(codegraph_tool, "MAX_ARCHIVE_BYTES", 100):
                self.assertEqual(self.prepare()["reason"], "integrity_mismatch")
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])
        self.assertEqual(refused["next_step"], codegraph_tool.PREPARE_NEXT_STEP)

    def test_a_member_that_is_no_plain_file_below_package_is_refused_and_nothing_is_written_elsewhere(self):
        def special(name, kind, link="", size=0):
            info = tarfile.TarInfo(name)
            info.type, info.linkname, info.size = kind, link, size
            return info

        outside = self.base / "outside"
        cases = {
            "parent": special("package/../../../../outside", tarfile.REGTYPE, size=3),
            "absolute": special(str(outside), tarfile.REGTYPE, size=3),
            "not below package": special("elsewhere/file", tarfile.REGTYPE, size=3),
            "package itself as a file": special("package", tarfile.REGTYPE, size=3),
            "dot": special("package/./node2", tarfile.REGTYPE, size=3),
            "empty part": special("package//node2", tarfile.REGTYPE, size=3),
            "symbolic link": special("package/link", tarfile.SYMTYPE, link=str(outside)),
            "hard link": special("package/hard", tarfile.LNKTYPE, link="package/node"),
            "device": special("package/device", tarfile.CHRTYPE),
            "pipe": special("package/pipe", tarfile.FIFOTYPE),
            "twice": special("package/node", tarfile.REGTYPE, size=3),
            "a file where a directory is": special("package/bin", tarfile.REGTYPE, size=3),
            "below a file": special("package/node/inside", tarfile.REGTYPE, size=3),
        }
        for name, member in cases.items():
            with self.subTest(name):
                self.serve(self.archive(extra=[member]))
                refused = self.prepare()
                self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "archive_unsafe"), refused)
                self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])
                self.assertFalse(outside.exists())
        self.assertEqual(sorted(path.name for path in self.base.iterdir() if not path.name.startswith("archive-")),
                         ["home", "template.db"])
        # Something that is no archive at all, though it is the pinned bytes.
        garbage = self.base / "archive-garbage.tgz"
        garbage.write_bytes(b"not gzip")
        self.serve(garbage)
        self.assertEqual(self.prepare()["reason"], "archive_unsafe")

    def test_an_archive_with_too_many_files_or_bytes_is_refused(self):
        with patch.object(codegraph_tool, "MAX_FILES", 5):
            self.assertEqual(self.prepare()["reason"], "archive_unsafe")
        with patch.object(codegraph_tool, "MAX_UNPACKED_BYTES", 1000):
            refused = self.prepare()
        self.assertEqual(refused["reason"], "archive_unsafe")
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])
        self.assertEqual(self.prepare()["status"], "ready")  # the same archive within the limits

    def test_a_bundle_of_another_version_or_without_its_programs_is_refused(self):
        cases = {
            "version_mismatch": self.members(version="1.6.5"),
            "bundle_incomplete": [member for member in self.members() if member[0] != "package/node"],
        }
        cases["another package"] = self.members("linux-x64")
        cases["no program"] = [member for member in self.members() if member[0] != "package/lib/dist/bin/codegraph.js"]
        cases["not executable"] = [(name, data, 0o644 if name == "package/bin/codegraph" else mode)
                                   for name, data, mode in self.members()]
        cases["no package.json"] = [member for member in self.members() if member[0] != "package/package.json"]
        for name, members in cases.items():
            with self.subTest(name):
                self.serve(self.archive(members))
                refused = self.prepare()
                self.assertEqual((refused["status"], refused["reason"]),
                                 ("unavailable", name if name in codegraph_tool.REASONS else "bundle_incomplete"), refused)
                self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])

    def test_what_a_killed_call_left_is_removed_and_a_bundle_that_lost_a_file_is_replaced(self):
        staging, working = self.tools / ".codegraph-staging-0123", self.tools / ".codegraph-staging-4567"
        for directory in (staging, working):
            (directory / "package" / "bin").mkdir(parents=True)
            (directory / "archive.tgz").write_bytes(b"half")
        long_ago = time.time() - codegraph_tool.MAX_TIMEOUT - 60
        os.utime(staging, (long_ago, long_ago))
        self.directory.mkdir()  # an attempt at the final name without a receipt
        (self.directory / "node").write_text("old")
        self.assertEqual(self.prepare()["installed_now"], True)
        # What no call can still be working in goes; what may be another machine's call on a shared cache stays.
        self.assertEqual((staging.exists(), working.exists()), (False, True))
        shutil.rmtree(working)
        self.assertNotEqual((self.directory / "node").read_text(), "old")
        for damage in (lambda: (self.directory / "node").unlink(),
                       lambda: (self.directory / "bin" / "codegraph").chmod(0o644),
                       lambda: (self.directory / "package.json").write_text('{"name": "x", "version": "1.6.4"}'),
                       lambda: (self.directory / "nanolize-tool.json").write_text("{}"),
                       lambda: (self.directory / "nanolize-tool.json").write_text(json.dumps(
                           {**json.loads((self.directory / "nanolize-tool.json").read_text()), "integrity": "sha512-old"}))):
            damage()
            again = self.prepare()
            self.assertEqual((again["status"], again["installed_now"]), ("ready", True))
            self.assertTrue(os.access(self.directory / "bin" / "codegraph", os.X_OK))
        self.assertEqual(self.prepare()["installed_now"], False)

    def test_two_calls_at_once_install_once_and_the_second_waits_for_the_first(self):
        release, opened = threading.Event(), threading.Event()
        archive = self.served

        def slow(url, timeout, login=None):
            self.fetched.append((url, timeout))
            if len(self.fetched) == 1:  # the first call's alone: one that did not wait for it would go through
                opened.set()
                release.wait(30)
            return open(archive, "rb")

        with patch.object(codegraph_tool, "_open_url", slow), ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.prepare)
            self.assertTrue(opened.wait(30))
            second = pool.submit(self.prepare)  # as a client that gave up on the first call and calls again
            time.sleep(0.5)
            self.assertEqual((second.done(), len(self.fetched)), (False, 1))
            release.set()
            results = [first.result(60), second.result(60)]
        self.assertEqual([result["status"] for result in results], ["ready", "ready"])
        self.assertEqual(sorted(result["installed_now"] for result in results), [False, True])
        self.assertEqual(len(self.fetched), 1)

    def test_a_tools_directory_in_a_checkout_or_in_an_agents_directory_is_refused(self):
        checkout = self.base / "checkout"
        (checkout / ".git").mkdir(parents=True)
        (checkout / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(checkout / "cache")}):
            refused = self.prepare()
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "tools_directory_in_repository"))
        self.assertEqual(sorted(path.name for path in checkout.iterdir()), [".git"])
        for name, variable in ((".claude", None), (".codex", None), ("other-claude", "CLAUDE_CONFIG_DIR"),
                               ("other-codex", "CODEX_HOME"), (".ssh", None)):
            agent = self.home / name
            agent.mkdir()
            changed = {"XDG_CACHE_HOME": str(agent / "cache"), **({variable: str(agent)} if variable else {})}
            with self.subTest(name), patch.dict(os.environ, changed):
                refused = self.prepare()
                self.assertEqual((refused["status"], refused["reason"]),
                                 ("unavailable", "tools_directory_in_agent_directory"), refused)
                self.assertEqual(list(agent.iterdir()), [])
        # A relative cache home would name a place under the caller's directory: not followed.
        with patch.dict(os.environ, {"XDG_CACHE_HOME": "relative/cache"}):
            self.assertEqual(self.prepare()["directory"], str(self.directory))
        self.assertEqual(len(self.fetched), 1)

    def test_a_local_archive_needs_no_registry_and_a_mirror_changes_the_address_and_not_the_check(self):
        archive, self.served = self.served, AssertionError("the registry was asked")
        receipt = self.prepare(archive=str(archive))
        self.assertEqual((receipt["status"], receipt["source"]["kind"], receipt["source"]["from"]),
                         ("ready", "archive", str(archive)))
        shutil.rmtree(self.directory)
        with patch.dict(os.environ, {codegraph_tool.ARCHIVE_VARIABLE: str(archive)}):
            self.assertEqual(self.prepare()["source"]["kind"], "archive")  # the owner's setting, for a tool call too
        shutil.rmtree(self.directory)
        missing = self.prepare(archive=str(self.base / "no-such.tgz"))
        self.assertEqual((missing["status"], missing["reason"]), ("unavailable", "download_failed"))
        self.assertEqual(self.fetched, [])
        self.served = archive
        with patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "https://user:secret@mirror.example:8443/npm/"}):
            receipt = self.prepare()
        # The login is no part of the address that is fetched or recorded: it is handed over beside it.
        clean = "https://mirror.example:8443/npm/@colbymchenry/codegraph-linux-arm64/-/codegraph-linux-arm64-1.6.4.tgz"
        self.assertEqual((self.fetched[-1][0], self.logins[-1]), (clean, ("user", "secret")))
        self.assertEqual(receipt["source"]["from"], clean)
        self.assertNotIn("secret", json.dumps(receipt))
        self.served = urllib.error.URLError("no route to user:secret@mirror.example")  # whatever an error says
        shutil.rmtree(self.directory)
        with patch.dict(os.environ, {"npm_config_registry": "https://user:s%40cret@mirror.example/"}):
            failed = self.prepare()
        self.assertEqual((failed["reason"], self.logins[-1]), ("download_failed", ("user", "s@cret")))
        self.assertTrue(failed["detail"].startswith("https://mirror.example/@colbymchenry/"), failed["detail"])
        self.served = archive
        self.prepare()
        shutil.rmtree(self.directory)
        self.serve(self.archive(self.members() + [("package/extra", b"x", 0o644)]), pinned=archive)
        with patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "https://mirror.example/"}):
            self.assertEqual(self.prepare()["reason"], "integrity_mismatch")  # a mirror is not trusted either
        fetched = len(self.fetched)
        for registry in ("file:///etc", "mirror.example", "ftp://mirror.example/", "http://mirror.example:port/",
                         "http://[::1/", "http://user:secret@/npm", "https://mirror.example:99999/"):
            with patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": registry}):
                refused = self.prepare()
            self.assertEqual((refused["status"], refused["reason"], "NPM_CONFIG_REGISTRY" in refused["detail"]),
                             ("unavailable", "download_failed", True), registry)
            self.assertNotIn("secret", json.dumps(refused))
        self.assertEqual(len(self.fetched), fetched)

    def test_a_mirror_that_asks_for_a_login_is_given_it_and_no_address_holds_it(self):
        import http.server
        archive, seen = Path(self.served).read_bytes(), []

        class Mirror(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization"), self.headers.get("User-Agent")))
                allowed = self.headers.get("Authorization") == "Basic " + base64.b64encode(b"user:p:w d").decode()
                self.send_response(200 if allowed else 401)
                self.send_header("Content-Length", str(len(archive) if allowed else 0))
                self.end_headers()
                if allowed:
                    self.wfile.write(archive)

            def log_message(self, *arguments):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mirror)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        address = "127.0.0.1:%d/npm" % server.server_address[1]
        with patch.object(codegraph_tool, "_open_url", REAL_OPEN_URL):  # the module's own fetch, on this machine
            with patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://" + address}):
                refused = self.prepare()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "download_failed"), refused)
            self.assertIn("401", refused["detail"])
            with patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://user:p%3Aw%20d@" + address + "/"}):
                receipt = self.prepare()
        self.assertEqual((receipt["status"], receipt["source"]["bytes"]), ("ready", len(archive)), receipt)
        path = "/npm/@colbymchenry/codegraph-linux-arm64/-/codegraph-linux-arm64-1.6.4.tgz"
        self.assertEqual(receipt["source"]["from"], "http://" + address + path[len("/npm"):])
        self.assertEqual([(item[0], item[2]) for item in seen], [(path, "nanolize")] * 2)
        self.assertEqual(seen[0][1], None)
        self.assertNotIn("p:w", json.dumps(receipt))

    def test_a_machine_without_network_gets_its_answer_in_seconds(self):
        for error, reason in ((urllib.error.URLError(OSError(101, "Network is unreachable")), "download_failed"),
                              (urllib.error.HTTPError("u", 404, "Not Found", {}, None), "download_failed"),
                              (urllib.error.URLError(TimeoutError("timed out")), "download_timed_out"),
                              (TimeoutError("The read operation timed out"), "download_timed_out"),
                              (ConnectionResetError(104, "reset"), "download_failed")):
            self.served = error
            refused = self.prepare()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", reason), refused)
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])
        # The real fetch, against an address of this machine where nothing listens.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        started = time.monotonic()
        with patch.object(codegraph_tool, "_open_url", REAL_OPEN_URL), \
                patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://127.0.0.1:%d" % port}):
            refused = self.prepare()
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "download_failed"), refused)
        self.assertLess(time.monotonic() - started, codegraph_tool.CONNECT_SECONDS)
        self.assertLessEqual(codegraph_tool.CONNECT_SECONDS, 30)

    def test_a_download_that_outlasts_the_time_limit_is_stopped(self):
        class Slow(io.BytesIO):
            def read(self, size=-1):
                raise AssertionError("a read that waits for a full block does not look at the time limit")

            def read1(self, size=-1):
                time.sleep(0.4)
                return super().read1(10)

        data = Path(self.served).read_bytes()
        with patch.object(codegraph_tool, "_open_url", lambda url, timeout, login=None: Slow(data)):
            refused = self.prepare(timeout=1)
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "download_timed_out"), refused)
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])

    def test_a_login_of_a_mirror_is_not_sent_to_the_host_the_mirror_redirects_to(self):
        import http.server
        archive, seen = Path(self.served).read_bytes(), []

        class Elsewhere(http.server.BaseHTTPRequestHandler):  # where the mirror keeps its files
            def do_GET(self):
                seen.append(("elsewhere", self.headers.get("Authorization"), self.headers.get("User-Agent")))
                self.send_response(200)
                self.send_header("Content-Length", str(len(archive)))
                self.end_headers()
                self.wfile.write(archive)

            def log_message(self, *arguments):
                pass

        class Mirror(Elsewhere):
            def do_GET(self):
                seen.append(("mirror", self.headers.get("Authorization"), self.headers.get("User-Agent")))
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:%d/files/archive.tgz" % servers[0].server_address[1])
                self.send_header("Content-Length", "0")
                self.end_headers()

        servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) for handler in (Elsewhere, Mirror)]
        for server in servers:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 10)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        with patch.object(codegraph_tool, "_open_url", REAL_OPEN_URL), \
                patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://user:secret@127.0.0.1:%d/"
                                                               % servers[1].server_address[1]}):
            receipt = self.prepare()
        self.assertEqual((receipt["status"], receipt["source"]["bytes"]), ("ready", len(archive)), receipt)
        token = "Basic " + base64.b64encode(b"user:secret").decode()
        self.assertEqual(seen, [("mirror", token, "nanolize"), ("elsewhere", None, "nanolize")])

    def test_a_download_that_ends_before_its_announced_length_is_called_that(self):
        import http.server
        archive = Path(self.served).read_bytes()

        class Cut(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(archive)))
                self.end_headers()
                self.wfile.write(archive[:len(archive) // 2])
                self.wfile.flush()
                self.connection.close()

            def log_message(self, *arguments):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Cut)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with patch.object(codegraph_tool, "_open_url", REAL_OPEN_URL), \
                patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://127.0.0.1:%d/" % server.server_address[1]}):
            refused = self.prepare(timeout=30)
        # Not "another archive", which an owner would take for a release that was replaced.
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "download_failed"), refused)
        self.assertIn("%d bytes arrived, the answer announced %d" % (len(archive) // 2, len(archive)), refused["detail"])
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])

    def test_the_sha512_alone_says_whether_a_download_is_the_archive_whatever_length_was_announced(self):
        import http.server
        archive, lengths = Path(self.served).read_bytes(), []

        class Proxy(http.server.BaseHTTPRequestHandler):
            """Sends the whole archive on in chunks and leaves a length in the answer that is not the body's."""
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Content-Length", str(lengths[-1]))
                self.send_header("Connection", "close")
                self.end_headers()
                for start in range(0, len(archive), 4096):
                    piece = archive[start:start + 4096]
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.write(b"0\r\n\r\n")

            def log_message(self, *arguments):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Proxy)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with patch.object(codegraph_tool, "_open_url", REAL_OPEN_URL), \
                patch.dict(os.environ, {"NPM_CONFIG_REGISTRY": "http://127.0.0.1:%d/" % server.server_address[1]}):
            for announced in (len(archive) + 7, len(archive) - 7):
                lengths.append(announced)
                receipt = self.prepare(timeout=30)
                self.assertEqual((receipt["status"], receipt["source"]["bytes"]), ("ready", len(archive)), receipt)
                shutil.rmtree(self.directory)
            # And an archive that is not the pinned one is that, whatever a length beside the chunks says.
            self.serve(Path(self.served), pinned=self.archive(self.members() + [("package/extra", b"x", 0o644)]))
            lengths.append(len(archive) + 7)
            self.assertEqual(self.prepare(timeout=30)["reason"], "integrity_mismatch")

    def test_an_unpacking_that_outlasts_the_time_limit_is_stopped(self):
        real = tarfile.open

        class Slow:
            """An archive every member of which takes its time."""

            def __init__(self, packed):
                self.packed = packed

            def __enter__(self):
                self.packed.__enter__()
                return self

            def __exit__(self, *raised):
                return self.packed.__exit__(*raised)

            def __iter__(self):
                for member in self.packed:
                    time.sleep(0.8)
                    yield member

            def extractfile(self, member):
                return self.packed.extractfile(member)

        with patch.object(codegraph_tool.tarfile, "open", lambda *arguments, **options: Slow(real(*arguments, **options))):
            refused = self.prepare(timeout=3)  # room for the lock and the reading of the file on a busy machine
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "download_timed_out"), refused)
        self.assertIn("unpacked", refused["detail"])  # eight members of 0.8 s each would have been waited for
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), ["codegraph.lock"])

    def test_a_tools_directory_or_a_bundle_that_others_can_write_or_own_is_refused_and_nothing_of_it_is_looked_at(self):
        def refused(result, word):
            self.assertEqual((result["status"], result["reason"]), ("unavailable", "tools_directory_not_private"), result)
            for said in ("chmod go-w", "XDG_CACHE_HOME"):  # what to do comes first: a detail is cut where it is long
                self.assertIn(said, result["detail"][:len(codegraph_tool.NOT_PRIVATE)])
            self.assertTrue(result["detail"].endswith(word) or len(result["detail"]) == 500, result["detail"])
            self.assertEqual(result["next_step"], codegraph_tool.PREPARE_NEXT_STEP)

        # A cache that a group shares: another account can put a bundle with a receipt there first.
        self.tools.mkdir(parents=True)
        for mode in (0o775, 0o757, 0o777):
            self.tools.chmod(mode)
            refused(self.prepare(), f"{self.tools} can be written by its group or by others (mode {mode:o})")
        self.assertEqual((list(self.tools.iterdir()), self.fetched), ([], []))  # not even the lock's file was made there
        self.tools.chmod(0o755)
        self.assertEqual(self.prepare()["installed_now"], True)
        # The same for the bundle's own directory, whose program a build would start: a whole bundle with a
        # ready receipt is not reused there, whoever put it there.
        for mode in (0o775, 0o757):
            self.directory.chmod(mode)
            refused(self.prepare(), f"{self.directory} can be written by its group or by others (mode {mode:o})")
        self.directory.chmod(0o755)
        self.assertEqual((self.prepare()["installed_now"], len(self.fetched)), (False, 1))  # closed again: the same bundle
        # A link in the tools directory is the account's own doing: what it leads to is looked at.
        moved = self.base / "moved-bundle"
        self.directory.rename(moved)
        self.directory.symlink_to(moved)
        self.assertEqual((self.prepare()["installed_now"], len(self.fetched)), (False, 1))
        moved.chmod(0o775)
        refused(self.prepare(), f"{self.directory} can be written by its group or by others (mode 775)")
        moved.chmod(0o755)
        self.directory.unlink()
        moved.rename(self.directory)
        # Nor is one there replaced, as a bundle that lost a file is elsewhere: it is not looked into at all.
        (self.directory / "node").unlink()
        before = listing(self.directory)
        self.directory.chmod(0o775)
        refused(self.prepare(), f"{self.directory} can be written by its group or by others (mode 775)")
        self.assertEqual((listing(self.directory), len(self.fetched)), (before, 1))
        self.directory.chmod(0o755)
        self.assertEqual(self.prepare()["installed_now"], True)  # the account's alone again: what lost its node is replaced
        # A directory of another account, which this account could not even close.
        with patch.object(codegraph_tool.os, "getuid", lambda: os.geteuid() + 1):
            refused(self.prepare(), f"{self.tools} belongs to another account")
        self.assertEqual(len(self.fetched), 2)
        # An account whose mask leaves new directories open to its group still gets directories of its own.
        shutil.rmtree(self.home / ".cache")
        mask = os.umask(0o002)
        try:
            self.assertEqual(self.prepare()["installed_now"], True)
            self.assertEqual(self.prepare()["installed_now"], False)
        finally:
            os.umask(mask)
        self.assertEqual([stat.S_IMODE(path.stat().st_mode) & 0o022 for path in (self.tools, self.directory)], [0, 0])

    def test_a_bundle_another_machine_installed_meanwhile_stays(self):
        # A cache two machines share may hold its lock on each machine alone: both install.
        self.assertEqual(self.prepare()["installed_now"], True)
        others = self.base / "the-other-machines"
        self.directory.rename(others)
        (others / "fake" / "marker").write_text("the bundle the other machine installed, and may be running")
        real = codegraph_tool._unpack

        def unpack(archive, destination, deadline):
            unpacked = real(archive, destination, deadline)
            shutil.copytree(others, self.directory)  # the other machine finishes while this one unpacks
            return unpacked

        with patch.object(codegraph_tool, "_unpack", unpack):
            receipt = self.prepare()
        self.assertEqual((receipt["status"], receipt["installed_now"], receipt["directory"]),
                         ("ready", False, str(self.directory)))
        self.assertTrue((self.directory / "fake" / "marker").is_file())
        self.assertEqual(sorted(path.name for path in self.tools.iterdir()), [self.directory.name, "codegraph.lock"])
        self.assertEqual(len(self.fetched), 2)

    def test_versions_and_graphify_environments_nobody_used_for_long_are_removed(self):
        long_ago = time.time() - codegraph_tool.KEEP_SECONDS - 3600
        for name, receipt, age in (("graphify-0.9.111", True, long_ago), ("graphify-0.9.105", True, time.time()),
                                   ("codegraph-1.6.3-linux-arm64", True, long_ago),
                                   ("codegraph-1.6.4-linux-x64", True, time.time()),
                                   ("codegraph-0.1.0-linux-arm64", False, long_ago), ("another-tool-1.0", True, long_ago)):
            (self.tools / name).mkdir(parents=True)
            if receipt:
                (self.tools / name / "nanolize-tool.json").write_text("{}\n")
            os.utime(self.tools / name, (long_ago if age == long_ago else age,) * 2)
        self.assertEqual(self.prepare()["status"], "ready")
        os.utime(self.directory, (long_ago, long_ago))
        self.assertEqual(self.prepare()["installed_now"], False)  # a use: the directory is the newest again
        self.assertLess(time.time() - self.directory.stat().st_mtime, 3600)
        self.assertEqual({path.name for path in self.tools.iterdir() if path.is_dir()},
                         {"another-tool-1.0", "codegraph-0.1.0-linux-arm64", "codegraph-1.6.4-linux-x64",
                          "graphify-0.9.105", self.directory.name})

    def test_the_lock_of_the_earlier_releases_is_taken_only_to_remove_one_of_their_environments(self):
        # A release of nanolize that still uses Graphify may run beside this one. It takes graphify.lock for
        # every use of an environment; this module's own lock is another file.
        self.assertEqual((codegraph_tool.LOCK, codegraph_tool.EARLIER_LOCK), ("codegraph.lock", "graphify.lock"))
        taken, real = [], codegraph_tool.file_lock

        def lock(path, **options):
            taken.append((Path(path).name, options))
            return real(path, **options)

        long_ago = time.time() - codegraph_tool.KEEP_SECONDS - 3600
        used, unused = self.tools / "graphify-0.9.111", self.tools / "graphify-0.9.105"
        used.mkdir(parents=True)
        (used / "nanolize-tool.json").write_text("{}\n")
        with patch.object(codegraph_tool, "file_lock", lock):
            self.assertEqual(self.prepare()["status"], "ready")
            self.assertEqual(self.prepare()["installed_now"], False)
            # An environment that was used lately is there, and nothing is to be removed: the installation and
            # a later use of it take this module's lock alone, and no file of the other name is made.
            self.assertEqual([name for name, _ in taken], ["codegraph.lock", "codegraph.lock"])
            self.assertFalse((self.tools / "graphify.lock").exists())
            # One that nobody used for long: the other lock is taken for its removal, without waiting.
            unused.mkdir()
            (unused / "nanolize-tool.json").write_text("{}\n")
            os.utime(unused, (long_ago, long_ago))
            del taken[:]
            with real(self.tools / "graphify.lock"):  # the earlier release is at work: its environments stay
                self.assertEqual(self.prepare()["status"], "ready")
                self.assertEqual(taken, [("codegraph.lock", {"timeout": 600}), ("graphify.lock", {"timeout": 0})])
                self.assertTrue((unused / "nanolize-tool.json").is_file())
            # Used again by that release before this one holds the lock: it is looked at again, and stays.
            seen = codegraph_tool._unused

            def used_meanwhile(old, keep):
                due = seen(old, keep)
                if old == unused and due:
                    os.utime(unused)
                return due

            with patch.object(codegraph_tool, "_unused", used_meanwhile):
                self.assertEqual(self.prepare()["status"], "ready")
            self.assertTrue((unused / "nanolize-tool.json").is_file())
            os.utime(unused, (long_ago, long_ago))
            self.assertEqual(self.prepare()["status"], "ready")
        self.assertEqual({path.name for path in self.tools.iterdir()},
                         {"codegraph.lock", self.directory.name, "graphify-0.9.111", "graphify.lock"})
        # The guide says why a file of that name can lie there.
        guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
        self.assertIn("`graphify.lock` is the lock of the earlier releases that installed Graphify there", guide)
        self.assertIn("at the moment it removes one of those environments and at no other time", guide)

    def test_a_lock_that_cannot_be_taken_and_a_cache_that_cannot_be_written_are_answers(self):
        for error, reason in ((FileLocksUnsupported(38, "no locks"), "lock_unavailable"),
                              (TimeoutError("held"), "lock_unavailable"),
                              (ImportError("No module named 'fcntl'"), "lock_unavailable"),
                              (PermissionError(13, "read-only"), "tools_directory_unwritable")):
            with patch.object(codegraph_tool, "file_lock", side_effect=error):
                refused = self.prepare()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", reason))
        shutil.rmtree(self.home / ".cache")
        (self.home / ".cache").write_text("a file where the cache would be")
        self.assertEqual(self.prepare()["reason"], "tools_directory_unwritable")

    def run_cli(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([*argv, "--json"])
        return status, json.loads(output.getvalue())

    def test_the_command_exits_0_when_ready_1_when_unavailable_and_2_when_refused(self):
        status, refused = self.run_cli("codegraph-prepare")
        self.assertEqual((status, refused["error"]), (2, "PermissionError"))
        status, refused = self.run_cli("codegraph-prepare", "--allow-execution", "--timeout", "0")
        self.assertEqual((status, refused["error"]), (2, "ValueError"))
        self.assertEqual(self.tree(), [])
        archive, self.served = self.served, AssertionError("the registry was asked")
        status, receipt = self.run_cli("codegraph-prepare", "--allow-execution", "--archive", str(archive))
        self.assertEqual((status, receipt["status"], receipt["source"]["kind"]), (0, "ready", "archive"))
        shutil.rmtree(self.directory)
        self.served = urllib.error.URLError("offline")
        status, failed = self.run_cli("codegraph-prepare", "--allow-execution", "--timeout", "60")
        self.assertEqual((status, failed["status"], failed["reason"]), (1, "unavailable", "download_failed"))
        # No option names another version, another package or an address.
        with redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit):
            main(["codegraph-prepare", "--help"])
        self.assertEqual(set(re.findall(r"--[a-z-]+", text.getvalue())),
                         {"--help", "--archive", "--timeout", "--allow-execution", "--json"})

    def test_the_operations_declare_what_they_do(self):
        policy = OPERATIONS["prepare_codegraph"]
        self.assertEqual(policy["effects"], ["write_state", "install_packages"])
        self.assertEqual(policy["target_content"], "none")
        self.assertEqual(policy["annotations"], {"readOnlyHint": False, "destructiveHint": False,
                                                 "idempotentHint": True, "openWorldHint": True})
        policy = OPERATIONS["build_code_index"]
        self.assertEqual(policy["effects"], ["read_target", "write_evidence", "run_indexer", "optional_install_packages"])
        self.assertEqual(policy["target_content"], "untrusted")
        self.assertEqual(policy["annotations"], {"readOnlyHint": False, "destructiveHint": False,
                                                 "idempotentHint": True, "openWorldHint": True})
        self.assertFalse({"prepare_graphify", "graphify"} & set(OPERATIONS))

    def test_only_two_command_lines_can_be_built(self):
        bundle, copy = Path("/tools/codegraph-1.6.4-linux-x64"), Path("/scratch/tree")
        self.assertEqual(codegraph_tool._argv(bundle, "init", copy),
                         [str(bundle / "bin" / "codegraph"), "init", "--local-only", "/scratch/tree"])
        self.assertEqual(codegraph_tool._argv(bundle, "status", copy),
                         [str(bundle / "bin" / "codegraph"), "status", "--json", "--strict", "/scratch/tree"])
        self.assertEqual(sorted(codegraph_tool.ARGV), ["init", "status"])
        for word in (*NEVER, "index", "sync", "--yes"):
            with self.assertRaises(KeyError):
                codegraph_tool._argv(bundle, word, copy)
            self.assertFalse(any(word in line for line in codegraph_tool.ARGV.values()), word)
        # No function that starts the tool takes words of its caller: the names are this module's own.
        source = (ROOT / "src" / "nanolize" / "codegraph_tool.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"_argv\(([^)]*)\)", source), ["bundle, name, target", "bundle, name, target"])
        self.assertEqual(sorted(re.findall(r'_run\(bundle, "(\w+)"', source)), ["init", "status"])
        for word in NEVER:  # nor is one of them a word of the module at all, outside its prose
            self.assertNotRegex(source, r'"%s"' % word)
        # The tool is never looked for on the PATH.
        self.assertNotRegex(source, r'which\("codegraph"\)')


class BuildCase(Case):
    """The bundle installed, a repository of the sample project, a state directory outside it and
    one directory that plays the local disk."""

    def setUp(self):
        super().setUp()
        self.assertEqual(self.prepare()["status"], "ready")
        self.repository, self.state, self.local = self.base / "repository", self.base / "state", self.base / "local"
        self.head = code_index_fixture.project(self.repository)
        self.local.mkdir()
        self.own = self.local / ("nanolize-code-index-%d" % os.getuid())  # the account's directory for scratch directories
        patcher = patch.object(codegraph_tool, "_base_candidates", lambda: [str(self.local)])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = self.state / "code-index"

    def settings(self, **changed):
        (self.directory / "fake" / "settings.json").write_text(json.dumps({**DEFAULTS, "no_start": NO_START, **changed}))

    def git(self, *arguments, cwd=None):
        return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                               "-c", "commit.gpgsign=false", *arguments], cwd=cwd or self.repository, check=True,
                              capture_output=True, text=True).stdout.strip()

    def build(self, **arguments):
        return codegraph_tool.build_code_index(**{"path": str(self.repository), "state_root": str(self.state),
                                                  "allow_execution": True, **arguments})

    def entries(self):
        return sorted(path.name for path in self.store.iterdir() if path.is_dir()) if self.store.is_dir() else []

    def starts(self, log):
        """The stand-in's records in a build's log."""
        return [json.loads(line[len("FAKE "):]) for line in Path(log).read_text().splitlines() if line.startswith("FAKE ")]

    def base_of(self, call):
        """The base directory in which a start of the stand-in ran: its scratch directory lies DEPTH below it."""
        return Path(call["cwd"]).parents[DEPTH]

    def left(self, base=None):
        """What lies in a base directory beside the account's own directory there, and in that one: after a
        call, nothing (every scratch directory went)."""
        base = base or self.local
        own = base / self.own.name
        return sorted(str(path.relative_to(base)) for path in (*base.iterdir(), *(own.iterdir() if own.is_dir() else ()))
                      if path != own)

    def assert_nothing_kept(self, result, reason):
        self.assertEqual((result["status"], result["reason"]), ("unavailable", reason), result)
        self.assertEqual(result["next_step"], codegraph_tool.BUILD_NEXT_STEP)
        self.assertEqual(self.entries(), [])
        self.assertEqual(list(self.store.rglob("*.db*")) if self.store.is_dir() else [], [])
        self.assertEqual(self.left(), [])  # the scratch directory is gone


class BuildTests(BuildCase):
    def test_one_call_builds_the_index_from_a_copy_of_the_commit_with_an_environment_of_its_own(self):
        # A test file may differ from the commit; the index is the commit's all the same.
        (self.repository / "tests" / "test_shapes.py").write_text("import unittest  # changed and not committed\n")
        before = listing(self.repository)
        result = self.build()
        self.assertEqual((result["status"], result["reused"], result["installed_now"]), ("ready", False, False), result)
        tree = self.git("rev-parse", "HEAD^{tree}")
        entry = self.store / tree
        self.assertEqual(self.entries(), [tree])
        self.assertEqual((result["db_path"], result["receipt_path"], result["status_path"]),
                         (str(entry / "codegraph.db"), str(entry / "receipt.json"), str(entry / "status.json")))
        self.assertEqual(result["source"]["git_head"], self.head)

        init, status = self.calls()
        scratch = Path(init["cwd"])
        # In a directory of the account's own that nobody else can list or write, and so deep in it that every
        # directory nanolize's Git looks into for the scratch and for the copy is the account's alone.
        self.assertEqual((scratch.parents[DEPTH - 1], scratch.parents[DEPTH]), (self.own, self.local))
        self.assertEqual((stat.S_IMODE(self.own.stat().st_mode), self.own.stat().st_uid), (0o700, os.getuid()))
        self.assertEqual(self.own.name, codegraph_tool.SCRATCH + str(os.getuid()))
        for place in (scratch, scratch / "tree"):
            self.assertTrue(all(above.is_relative_to(self.own) for above in list(place.parents)[:DEPTH]), place)
            self.assertTrue(repository.repository_beside(place).is_relative_to(self.own))
        # A record another account put into the base directory is therefore never read for them.
        (self.local / "config.json").write_text(json.dumps({"job_dir": str(self.local), "root": str(self.repository)}))
        self.assertIsNotNone(repository._job_repository(self.own / "made-in-the-base" / "tree"))  # one level: it would be
        self.assertIsNone(repository._job_repository(scratch))
        self.assertIsNone(repository._job_repository(scratch / "tree"))
        (self.local / "config.json").unlink()
        self.assertEqual(init["argv"], ["init", "--local-only", str(scratch / "tree")])
        self.assertEqual(status["argv"], ["status", "--json", "--strict", str(scratch / "tree")])
        self.assertEqual(status["cwd"], init["cwd"])
        for call in (init, status):
            self.assertTrue(call["stdin_closed"])
            # Nothing of the caller's but the locale; what the process runner adds is its fixed hash seed.
            locale = {name: os.environ[name] for name in codegraph_tool.LOCALE if name in os.environ}
            git = os.path.dirname(shutil.which("git"))
            self.assertEqual(call["env"], {
                "PATH": "/usr/bin:/bin" + ("" if git in ("/usr/bin", "/bin") else ":" + git), "HOME": str(scratch / "home"), "TMPDIR": str(scratch / "tmp"),
                "DO_NOT_TRACK": "1", "CODEGRAPH_TELEMETRY": "0", "CODEGRAPH_NO_DOWNLOAD": "1",
                "CODEGRAPH_NO_DAEMON": "1", "CODEGRAPH_NO_UPDATE_CHECK": "1", "NO_COLOR": "1",
                "GIT_CONFIG_NOSYSTEM": "1", "PYTHONHASHSEED": verification.HASH_SEED, **locale})
            self.assertNotIn(SHELL_ONLY, call["env"])
        # The copy: a Git checkout at the commit whose files are the commit's bytes.
        self.assertEqual((init["head"], init["git_status"], init["top"]), (self.head, "", str(scratch / "tree")))
        committed = {name: hashlib.sha256(subprocess.run(["git", "show", "HEAD:" + name], cwd=self.repository,
                                                         check=True, capture_output=True).stdout).hexdigest()
                     for name in self.git("ls-files").splitlines()}
        self.assertEqual(init["files"], committed)
        self.assertNotEqual(init["files"]["tests/test_shapes.py"],
                            hashlib.sha256(b"import unittest  # changed and not committed\n").hexdigest())
        # The repository was read and nothing else: no file, no index entry and no time changed.
        self.assertEqual(listing(self.repository), before)
        self.assertFalse((self.repository / ".codegraph").exists())
        self.assertEqual(self.git("rev-parse", "HEAD"), self.head)
        # The scratch directory went, with the copy, the tool's home and its index.
        self.assertEqual(self.left(), [])
        # Nothing of the account's home was written but the bundle's own record of the two starts.
        self.assertEqual([name for name in self.tree() if "codegraph-" not in name],
                         [".cache", ".cache/nanolize", ".cache/nanolize/tools", ".cache/nanolize/tools/codegraph.lock"])

        # The stored index: one complete file out of write-ahead mode, named by its digest in the receipt.
        self.assertEqual(sorted(path.name for path in entry.iterdir()),
                         ["codegraph.db", "codegraph.log", "receipt.json", "status.json"])
        database = (entry / "codegraph.db").read_bytes()
        self.assertEqual(database[18:20], b"\x01\x01")  # the header's write and read versions: 2 is write-ahead
        receipt = json.loads((entry / "receipt.json").read_text())
        self.assertEqual(receipt["db_sha256"], hashlib.sha256(database).hexdigest())
        self.assertEqual(result["db_sha256"], receipt["db_sha256"])
        self.assertEqual(code_index_fixture.dump(entry / "codegraph.db"), code_index_fixture.INDEX.read_text().splitlines())
        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o700)
        self.assertEqual(json.loads((entry / "status.json").read_text())["index"]["state"], "complete")
        self.assertEqual(len(self.starts(entry / "codegraph.log")), 2)

        from nanolize import understanding
        from nanolize.repository import collect_snapshot
        snapshot = collect_snapshot(self.repository)
        binding = understanding._binding(snapshot, understanding._clean_source(self.repository, snapshot))
        self.assertEqual(receipt["source"], {"git_head": self.head, "tree": tree, "files": binding["files"],
                                             "content_sha256": binding["content_sha256"]})
        self.assertNotIn("tests/test_shapes.py", receipt["source"]["files"])
        self.assertEqual({key: receipt[key] for key in ("schema_version", "status", "tool", "version",
                                                         "extraction_version", "integrity", "platform", "confinement",
                                                         "base_directory", "locked_bases", "home_written", "quick_check",
                                                         "not_copied", "unparsed_languages")},
                         {"schema_version": 2, "status": "ready", "tool": "codegraph", "version": "1.6.4",
                          "extraction_version": "29", "integrity": codegraph_tool.PACKAGES[KEY]["integrity"],
                          "platform": KEY, "confinement": "environment", "base_directory": str(self.local),
                          "locked_bases": [], "home_written": [], "quick_check": "ok", "not_copied": [],
                          "unparsed_languages": []})
        # The copy's own attributes come before the commit's: no rule of the project converts a byte there.
        self.assertEqual(init["attributes"], "* -text -filter -ident -working-tree-encoding\n")
        self.assertIn("base_filesystem", receipt)
        self.assertRegex(receipt["created_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertGreater(receipt["seconds"], 0)
        self.assertEqual(receipt["counts"], {"files": 15, "nodes": 57, "edges": 101, "unresolved_refs": 14})
        # What the checkout holds and the index has no symbol for, and what runs when a module is imported.
        self.assertEqual(receipt["not_indexed"], ["README.md", "scripts/build.sh", "shapes/config/default.yaml"])
        self.assertEqual(receipt["registrations"], [
            {"file": "shapes/plugins/builtin.py", "line": 6, "call": "register", "text": 'register("circle", Circle)'},
            {"file": "shapes/plugins/builtin.py", "line": 7, "call": "register", "text": 'register("square", Square)'}])
        self.assertEqual((result["registrations"], result["registration_count"]), (receipt["registrations"], 2))
        self.assertEqual((result["not_indexed"], result["not_indexed_count"]), (receipt["not_indexed"], 3))
        self.assertEqual(result["counts"], receipt["counts"])
        self.assertNotIn("warnings", result)
        self.assertNotIn("files", result["source"])  # an answer does not repeat every file's digest

    def test_an_unresolved_call_of_a_module_counts_as_a_registration_and_a_call_inside_a_function_does_not(self):
        template = self.directory / "fake" / "template.db"
        connection = sqlite3.connect(template)
        for node, name, line in (("file:shapes/circle.py", "SHAPE_REGISTRY.register", 3),
                                 ("file:shapes/circle.py", "Plugins.Register_All", 5),
                                 ("file:shapes/circle.py", "registry.lookup", 6),
                                 ("file:shapes/circle.py", "math.sqrt", 7)):
            connection.execute("INSERT INTO unresolved_refs (from_node_id, reference_name, reference_kind, line, col) "
                               "VALUES (?, ?, 'calls', ?, 0)", (node, name, line))
        connection.execute("INSERT INTO unresolved_refs (from_node_id, reference_name, reference_kind, line, col) "
                           "VALUES ('file:shapes/circle.py', 'register_hooks', 'imports', 2, 0)")
        connection.commit()
        connection.close()
        receipt = json.loads(Path(self.build()["receipt_path"]).read_text())
        self.assertEqual([(item["file"], item["line"], item["call"]) for item in receipt["registrations"]],
                         [("shapes/circle.py", 3, "SHAPE_REGISTRY.register"), ("shapes/circle.py", 5, "Plugins.Register_All"),
                          ("shapes/plugins/builtin.py", 6, "register"), ("shapes/plugins/builtin.py", 7, "register")])
        # ``REGISTRY[name](...)`` inside create() is in the index too, and is no call of the module's.
        self.assertNotIn("shapes/registry.py", {item["file"] for item in receipt["registrations"]})

    def test_a_second_call_starts_nothing_and_a_commit_of_tests_alone_keeps_the_index_current(self):
        from nanolize import understanding
        from nanolize.repository import collect_snapshot

        def binding():
            snapshot = collect_snapshot(self.repository)
            return understanding._binding(snapshot, understanding._clean_source(self.repository, snapshot))

        first = self.build()
        again = self.build()
        self.assertEqual((again["status"], again["reused"], len(self.calls())), ("ready", True, 2))
        self.assertEqual({key: value for key, value in again.items() if key not in ("reused", "installed_now")},
                         {key: value for key, value in first.items() if key not in ("reused", "installed_now")})
        old_tree = self.git("rev-parse", "HEAD^{tree}")
        found = codegraph_tool.stored_index(self.state, binding(), tree=old_tree)
        self.assertEqual(found["db_path"], first["db_path"])
        # The conversion commits recovered tests: the commit moves, the files that are no tests do not.
        (self.repository / "tests" / "test_nanolize_recovered_shapes.py").write_text("def test_it():\n    assert True\n")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "Add recovered tests")
        new_tree = self.git("rev-parse", "HEAD^{tree}")
        self.assertNotEqual(new_tree, old_tree)
        found = codegraph_tool.stored_index(self.state, binding(), tree=new_tree)
        self.assertEqual(found["db_path"], first["db_path"])  # the digest rule: still the index of this source
        self.assertTrue(codegraph_tool.index_current(found["receipt"], binding()))
        self.assertEqual(len(self.calls()), 2)
        # An index of the new tree, with its tests, is one request away.
        third = self.build()
        self.assertEqual((third["status"], third["reused"], len(self.calls())), ("ready", False, 4))
        self.assertEqual(self.entries(), sorted([old_tree, new_tree]))
        self.assertEqual(codegraph_tool.stored_index(self.state, binding(), tree=new_tree)["db_path"], third["db_path"])
        # A change to a file that is no test: no stored index describes that source.
        (self.repository / "shapes" / "units.py").write_text("FACTOR = 2\n")
        self.git("commit", "--quiet", "--all", "--message", "Change a unit")
        self.assertIsNone(codegraph_tool.stored_index(self.state, binding(), tree=old_tree))
        self.assertFalse(codegraph_tool.index_current(found["receipt"], binding()))
        self.assertEqual(self.build()["reused"], False)
        self.assertEqual(len(self.entries()), 3)
        # An index of another version of the tool is none, and one that lost its file or grew a log is built again.
        with patch.object(codegraph_tool, "VERSION", "1.6.5"):
            self.assertIsNone(codegraph_tool.stored_index(self.state, binding()))
        current = Path(codegraph_tool.stored_index(self.state, binding())["db_path"])
        Path(str(current) + "-wal").write_bytes(b"")
        self.assertIsNone(codegraph_tool.stored_index(self.state, binding()))
        rebuilt = self.build()
        self.assertEqual((rebuilt["reused"], Path(str(current) + "-wal").exists()), (False, False))
        current.write_bytes(b"damaged")
        self.assertEqual(self.build()["reused"], False)
        self.assertEqual(code_index_fixture.dump(current), code_index_fixture.INDEX.read_text().splitlines())

    def test_a_second_call_waits_for_the_first_and_the_index_is_built_once(self):
        self.settings(init_seconds=1.5)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.build)
            deadline = time.monotonic() + 30
            while not self.calls() and time.monotonic() < deadline:
                time.sleep(0.05)
            second = pool.submit(self.build)  # a client that gave up on the first call and calls again
            results = [first.result(120), second.result(120)]
        self.assertEqual([result["status"] for result in results], ["ready", "ready"])
        self.assertEqual([result["reused"] for result in results], [False, True])
        self.assertEqual([call["argv"][0] for call in self.calls()], ["init", "status"])
        self.assertEqual(results[0]["db_sha256"], results[1]["db_sha256"])
        # A lock that is still held when the time is up is an answer.
        with codegraph_tool.file_lock(self.store / (".build-" + self.git("rev-parse", "HEAD^{tree}") + ".lock")):
            shutil.rmtree(self.store / self.entries()[0])
            waited = self.build(timeout=6)
        self.assertEqual((waited["status"], waited["reason"]), ("unavailable", "lock_unavailable"), waited)

    def test_the_index_is_built_on_the_first_directory_of_this_machines_own_disk(self):
        network, small, local = self.base / "network", self.base / "small", self.base / "disk"
        for path in (network, small, local):
            path.mkdir()
        mounts = self.base / "mounts"
        mounts.write_text(f"overlay / overlay rw 0 0\nserver:/export {network} nfs4 rw 0 0\n"
                          f"tmpfs {small} tmpfs rw 0 0\n/dev/sda1 {local} ext4 rw 0 0\n")
        candidates = [str(self.base / "missing"), str(network), str(small), str(local)]
        free = {str(small): 1024, str(local): 10 ** 12}
        with patch.object(codegraph_tool, "MOUNTS", str(mounts)), \
                patch.object(codegraph_tool, "_base_candidates", lambda: candidates), \
                patch.object(codegraph_tool.shutil, "disk_usage", lambda path: type("Usage", (), {"free": free[path]})):
            result = self.build()
            self.assertEqual(result["status"], "ready", result)
            self.assertEqual(self.base_of(self.calls()[0]), local)
            receipt = json.loads(Path(result["receipt_path"]).read_text())
            self.assertEqual((receipt["base_directory"], receipt["base_filesystem"]), (str(local), "ext4"))
            shutil.rmtree(self.store)
            candidates[:] = candidates[:3]
            refused = self.build()
        self.assert_nothing_kept(refused, "no_local_disk")
        for word in (str(network), "nfs4", str(small), "MB free", "missing", "TMPDIR"):
            self.assertIn(word, refused["detail"])
        self.assertEqual(len(self.calls()), 2)
        # A machine that does not say what its filesystems are (macOS): the directory counts as usable.
        with patch.object(codegraph_tool, "MOUNTS", str(self.base / "no-such-file")):
            result = self.build()
        self.assertEqual((result["status"], json.loads(Path(result["receipt_path"]).read_text())["base_filesystem"]),
                         ("ready", None))
        # The candidates when nobody names them: a job's own directory, then the temporary directories.
        with patch.object(codegraph_tool.confinement, "scratch", lambda: "/job/scratch"), \
                patch.object(codegraph_tool.tempfile, "gettempdir", lambda: "/var/tmp"):
            self.assertEqual(REAL_CANDIDATES(), ["/job/scratch", "/var/tmp", "/tmp"])

    def test_a_git_outside_the_systems_directories_is_put_last_on_the_tools_path(self):
        elsewhere = self.base / "opt" / "bin"
        elsewhere.mkdir(parents=True)
        (elsewhere / "git").symlink_to(shutil.which("git"))
        with patch.dict(os.environ, {"PATH": str(elsewhere) + os.pathsep + os.environ["PATH"]}):
            result = self.build()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual({call["env"]["PATH"] for call in self.calls()}, {"/usr/bin:/bin:" + str(elsewhere)})
        self.assertEqual(self.calls()[0]["head"], self.head)  # and the tool's own Git finds the commit
        with patch.object(codegraph_tool.shutil, "which", lambda name: None):
            self.assertEqual(codegraph_tool._environment(Path("/scratch"))["PATH"], "/usr/bin:/bin")
        with patch.object(codegraph_tool.shutil, "which", lambda name: "/bin/git"):
            self.assertEqual(codegraph_tool._environment(Path("/scratch"))["PATH"], "/usr/bin:/bin")

    def test_without_a_git_copy_nothing_is_indexed(self):
        real = codegraph_tool.run_git
        for failing in ("clone", "update-ref", "reset"):
            def run(root, *arguments, **options):
                if failing in arguments:
                    return subprocess.CompletedProcess(arguments, 128, b"", b"fatal: it cannot be done")
                return real(root, *arguments, **options)
            with self.subTest(failing), patch.object(codegraph_tool, "run_git", run):
                refused = self.build()
                self.assert_nothing_kept(refused, "copy_failed")
                self.assertIn("it cannot be done", refused["detail"])
        with patch.object(codegraph_tool, "write_commit_tree", side_effect=RuntimeError("Git operation failed")):
            self.assert_nothing_kept(self.build(), "copy_failed")
        # A machine without git at all, an error of the file system, a Git command that does not answer or
        # fails, a commit that moves while the checkout is read: answers, not errors, and none of them says
        # that the checkout is not clean. Nothing was found out about its files.
        (self.base / "empty").mkdir()
        with patch.dict(os.environ, {"PATH": str(self.base / "empty")}):
            refused = self.build()
        self.assert_nothing_kept(refused, "source_unreadable")
        self.assertIn("git", refused["detail"])
        real_git = codegraph_tool.run_git

        def moved(root, *arguments, **options):  # another commit by the time the build asks again
            done = real_git(root, *arguments, **options)
            if arguments[:2] == ("rev-parse", "--verify"):
                return subprocess.CompletedProcess(arguments, 0, b"0" * 40 + b"\n", b"")
            return done

        for stand_in, said in (
                (patch.object(codegraph_tool, "collect_snapshot", side_effect=PermissionError(13, "Permission denied")),
                 "Permission denied"),
                (patch.object(codegraph_tool, "collect_snapshot",
                              side_effect=subprocess.TimeoutExpired(["git", "ls-files"], 20)), "timed out"),
                (patch.object(codegraph_tool, "collect_snapshot",
                              side_effect=ValueError("Cannot enumerate Git working tree")), "Cannot enumerate"),
                (patch("nanolize.understanding.run_git",
                       return_value=subprocess.CompletedProcess([], 128, b"", b"fatal: bad object")), "Git objects"),
                (patch.object(codegraph_tool, "run_git", moved), "moved to another commit")):
            with stand_in:
                refused = self.build()
            self.assert_nothing_kept(refused, "source_unreadable")
            self.assertIn(said, refused["detail"])
            self.assertNotIn("source_reason", refused)
        self.assertEqual(self.calls(), [])  # the tool was never given a tree without its repository

    def test_a_commit_with_a_path_that_names_a_git_directory_is_not_copied(self):
        for name, expected in ((".git", True), (".GIT", True), (".Git", True), (".g\u200cit", True), ("git~1", True),
                               ("GIT~1", True), (".git.", True), (".git ", True), (".gitignore", False),
                               (".github", False), ("git", False), (".gitattributes", False), ("x.git", False)):
            self.assertEqual(codegraph_tool._names_git(name), expected, name)
        # Git refuses to add such a path, so the commit is made of its parts: tests/.GIT/config.
        blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=self.repository, input=b"[core]\n",
                              check=True, capture_output=True).stdout.decode().strip()

        def tree(entries):
            return subprocess.run(["git", "mktree"], cwd=self.repository, input="".join(entries).encode(), check=True,
                                  capture_output=True).stdout.decode().strip()

        inner = tree(["100644 blob %s\tconfig\n" % blob])
        tests = tree([line + "\n" for line in self.git("ls-tree", "HEAD:tests").splitlines()]
                     + ["040000 tree %s\t.GIT\n" % inner])
        top = tree([("040000 tree %s\ttests\n" % tests) if line.endswith("\ttests") else line + "\n"
                    for line in self.git("ls-tree", "HEAD").splitlines()])
        commit = self.git("commit-tree", top, "-p", "HEAD", "-m", "A path that names a Git directory")
        self.git("update-ref", "HEAD", commit)  # the index cannot hold the path; it is a test's, which is not bound
        (self.repository / "tests" / ".GIT").mkdir()
        (self.repository / "tests" / ".GIT" / "config").write_text("[core]\n")
        refused = self.build()
        self.assert_nothing_kept(refused, "copy_failed")
        self.assertIn("tests/.GIT/config", refused["detail"])
        self.assertEqual(self.calls(), [])

    def test_each_way_the_tool_can_fail_has_its_reason_and_leaves_nothing_in_the_store(self):
        cases = (
            ({"init": "locked"}, "index_failed", "database is locked"),
            ({"init": "fail"}, "index_failed", ""),
            ({"init": "no_index"}, "index_failed", "no index"),
            ({"init": "no_loader"}, "bundle_does_not_start", ""),
            ({"init": "not_executable"}, "bundle_does_not_start", ""),
            ({"init": "old_library"}, "bundle_does_not_start", "GLIBC_2.28"),
            ({"init": "exec_format"}, "bundle_does_not_start", "Exec format error"),
            ({"init": "cannot_execute"}, "bundle_does_not_start", "cannot execute"),
            ({"status_state": "building"}, "index_not_current", "building"),
            ({"status_exit": 1}, "index_not_current", "exit status 1"),
            ({"status_pending": 2}, "index_not_current", "'added': 2"),
            ({"status_initialized": False}, "index_not_current", "not initialized"),
            ({"status_rebuild": True}, "index_not_current", "a rebuild in progress"),
            ({"status_reindex": 3}, "index_not_current", "files to index again 3"),
            ({"status_text": "Error: no index here"}, "index_not_current", "not JSON"),
            ({"status_version": "1.6.5"}, "index_version_mismatch", "1.6.5"),
            ({"status_built": "1.6.3"}, "index_version_mismatch", "1.6.3"),
            ({"status_extraction": 30}, "index_version_mismatch", "30"),
            ({"db_version": "1.6.3"}, "index_version_mismatch", "1.6.3"),
            ({"db_extraction": "28"}, "index_version_mismatch", "28"),
            ({"db_state": "partial"}, "index_not_current", "partial"),
            ({"commit": "0" * 40}, "index_not_current", "commit '" + "0" * 40),  # each of the two commits it
            ({"dirty_commit": "1" * 40}, "index_not_current", "as of commit '" + "1" * 40),  # records, by itself
            ({"dirty": ["shapes/base.py"]}, "index_not_current", "shapes/base.py"),
        )
        for changed, reason, detail in cases:
            with self.subTest(changed):
                self.settings(**changed)
                refused = self.build()
                self.assert_nothing_kept(refused, reason)
                self.assertIn(detail, refused.get("detail", ""))
                log = Path(refused["log_path"])
                self.assertEqual((log.parent, log.name.endswith(".failed.log")), (self.store, True))
                self.assertGreaterEqual(len(self.starts(log)), 1)
        # A notice the tool prints before or after its status takes nothing from the status.
        self.settings(status_before="Notice: a newer release is there\n", status_after="\nUpdate available: 1.6.5\n")
        self.assertEqual(self.build()["status"], "ready")
        self.assertEqual(list(self.store.glob("*.failed.log")), [])  # the log of the attempts went with the success

    def test_a_language_without_a_symbol_is_a_note_and_a_status_that_hangs_is_the_time_limit(self):
        # The strict status ends with 1 for such a language; that says nothing against the index.
        self.settings(status_unparsed=["javascript"], status_exit=1)
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(json.loads(Path(result["receipt_path"]).read_text())["unparsed_languages"], ["javascript"])
        self.assertIn("javascript", result["warnings"][0])
        shutil.rmtree(self.store)
        self.settings(status_unparsed=["javascript"], status_exit=1, status_state="partial")
        self.assert_nothing_kept(self.build(), "index_not_current")  # whatever else it ends with 1 for still counts
        self.settings(status_unparsed=["javascript"], status_exit=2)
        self.assert_nothing_kept(self.build(), "index_not_current")
        self.settings(status_seconds=60)
        with patch.object(codegraph_tool, "STATUS_SECONDS", 2):
            self.assert_nothing_kept(self.build(), "index_timed_out")

    def test_what_a_killed_call_left_behind_is_removed_and_nothing_else(self):
        long_ago = time.time() - codegraph_tool.STALE_SECONDS - 3600
        self.own.mkdir(mode=0o700)
        left = self.own / "killed"  # what a call that was killed made for its scratch directory
        for name in ("home", "tmp", "tree"):
            left.joinpath(*codegraph_tool.NESTED, name).mkdir(parents=True)
        fresh = self.own / "running"  # of a call that is at work now
        for name in ("home", "tmp"):
            fresh.joinpath(*codegraph_tool.NESTED, name).mkdir(parents=True)
        other = self.own / "notes"  # something there that is no scratch directory
        other.mkdir()
        (other / "kept.txt").write_text("somebody's notes")
        beside = self.local / "nanolize-code-index-notes"  # and something of such a name in the base directory itself
        (beside / "home").mkdir(parents=True)
        (beside / "tmp").mkdir()
        for path in (left, other, beside):
            os.utime(path, (long_ago, long_ago))
        tree = self.git("rev-parse", "HEAD^{tree}")
        half = self.store / (".building-" + tree + "-0123")  # and a half-stored index of this tree
        half.mkdir(parents=True)
        (half / "codegraph.db").write_bytes(b"half")
        self.assertEqual(self.build()["status"], "ready")
        self.assertEqual(self.left(), sorted(["nanolize-code-index-notes", self.own.name + "/notes",
                                              self.own.name + "/running"]))
        self.assertEqual(sorted(path.name for path in self.store.iterdir()), [".build-" + tree + ".lock", tree])

    def test_a_tool_that_does_not_finish_is_stopped_at_the_time_limit(self):
        self.settings(init_seconds=120)
        started = time.monotonic()
        refused = self.build(timeout=10)  # room for the reading of the source and the copy on a busy machine
        self.assertLess(time.monotonic() - started, 60)
        self.assert_nothing_kept(refused, "index_timed_out")

    def test_a_bundle_that_cannot_be_executed_is_an_answer(self):
        (self.directory / "bin" / "codegraph").write_bytes(b"\x7fELF not a program of this machine")
        self.assert_nothing_kept(self.build(), "bundle_does_not_start")

    def test_a_bundle_in_a_directory_others_can_write_is_not_started(self):
        marker = self.base / "another-program-ran"
        (self.directory / "bin" / "codegraph").write_text("#!/bin/sh\ntouch %s\nexit 3\n" % marker)
        self.directory.chmod(0o777)  # where anybody could have put that program
        refused = self.build()
        self.assert_nothing_kept(refused, "tools_directory_not_private")
        self.assertFalse(marker.exists())
        self.directory.chmod(0o755)  # in a directory of the account's alone it is the account's own doing
        self.assertEqual((self.build()["reason"], marker.exists()), ("index_failed", True))

    def test_a_tool_that_writes_into_its_home_directory_is_reported(self):
        self.settings(write_home=True)
        result = self.build()
        self.assertEqual(result["status"], "ready")
        self.assertEqual(json.loads(Path(result["receipt_path"]).read_text())["home_written"], ["telemetry.json"])
        self.assertIn("telemetry.json", result["warnings"][0])
        self.assertEqual(self.left(), [])
        self.assertFalse((self.home / "telemetry.json").exists())  # its home was the scratch directory's
        shutil.rmtree(self.store)
        self.settings(write_home=True, init="fail")
        refused = self.build()
        self.assertEqual((refused["reason"], refused["home_written"]), ("index_failed", ["telemetry.json"]))

    def test_the_stored_index_is_read_from_a_directory_that_cannot_be_written(self):
        result = self.build()
        entry = Path(result["db_path"]).parent
        for path in (*entry.iterdir(), entry):
            path.chmod(0o500 if path.is_dir() else 0o400)
        self.addCleanup(entry.chmod, 0o700)
        before = listing(entry)
        connection = codegraph_tool.open_index(result["db_path"])
        try:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM nodes").fetchone(), (57,))
            self.assertEqual(connection.execute("SELECT value FROM project_metadata WHERE key = 'indexed_at_commit'")
                             .fetchone(), (self.head,))
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM nodes")
        finally:
            connection.close()
        self.assertEqual(listing(entry), before)
        # A path with characters a URI reserves is opened all the same.
        odd = self.base / "a dir?#%41"
        odd.mkdir()
        shutil.copyfile(result["db_path"], odd / "index.db")
        connection = codegraph_tool.open_index(odd / "index.db")
        self.assertEqual(connection.execute("SELECT COUNT(*) FROM files").fetchone(), (15,))
        connection.close()
        self.assertEqual(sorted(path.name for path in odd.iterdir()), ["index.db"])

    def test_a_checkout_that_cannot_be_bound_is_an_answer_and_a_malformed_call_is_refused(self):
        with self.assertRaisesRegex(PermissionError, "allow_execution=True"):
            self.build(allow_execution=False)
        for arguments in ({"timeout": 0}, {"timeout": 3601}, {"state_root": str(self.repository / "state")},
                          {"state_root": str(self.repository)}, {"path": str(self.repository / "README.md")}):
            with self.assertRaises(ValueError, msg=arguments):
                self.build(**arguments)
        with self.assertRaisesRegex(ValueError, "no-such-directory"):  # a path that is not there is a malformed argument
            self.build(path=str(self.base / "no-such-directory"))
        (self.base / "loop").symlink_to(self.base / "loop")
        for arguments in ({"state_root": "~nobody-of-this-name/state"}, {"path": str(self.base / "loop")}):
            with self.assertRaises(ValueError, msg=arguments):  # paths that cannot be resolved: an account nobody has, a loop
                self.build(**arguments)
        self.assertFalse(self.state.exists())
        # A checkout that is not what its commit holds: the reason the source check of a bind gives is kept,
        # the file is named, and the next step is the one after which a second call can succeed.
        (self.repository / ".coverage").write_text("left by a run of the tests\n")
        refused = self.build()
        self.assertEqual((refused["status"], refused["reason"], refused["source_reason"]),
                         ("unavailable", "source_not_clean", "source_untracked"))
        self.assertIn(".coverage", refused["detail"])
        self.assertEqual(refused["next_step"], codegraph_tool.SOURCE_NEXT_STEP)
        for said in ("a file your own run left behind (a cache, a report of a test run), remove it and call again",
                     "Any other file is the user's: neither remove nor commit it",
                     codegraph_tool.BUILD_NEXT_STEP):
            self.assertIn(said, refused["next_step"])
        (self.repository / ".coverage").unlink()
        self.assertEqual(self.build()["status"], "ready")  # the second call the next step speaks of
        shutil.rmtree(self.store)
        calls = len(self.calls())
        (self.repository / "shapes" / "base.py").write_text("changed and not committed\n")
        refused = self.build()
        self.assertEqual((refused["status"], refused["reason"], refused["source_reason"]),
                         ("unavailable", "source_not_clean", "source_modified"))
        self.assertIn("shapes/base.py", refused["detail"])
        self.git("checkout", "--", "shapes/base.py")
        # A link that leads nowhere is a file that is in no commit, named like any other.
        (self.repository / "shapes" / "elsewhere.py").symlink_to(self.base / "outside.py")
        refused = self.build()
        self.assertEqual((refused["reason"], refused["source_reason"]), ("source_not_clean", "source_untracked"))
        self.assertIn("shapes/elsewhere.py", refused["detail"])
        # A snapshot that could not take every file says which, as a bind's answer does: here a link that
        # leaves the repository.
        (self.base / "outside.py").write_text("VALUE = 1\n")
        refused = self.build()
        self.assertEqual((refused["reason"], refused["source_reason"]), ("source_not_clean", "source_incomplete"))
        self.assertIn("shapes/elsewhere.py", refused["detail"])
        # What stops the index here refuses a review of the same checkout too, so this is the one answer of
        # the source check whose next step does not say to go on without the index. Before: it did, and the
        # run then failed where the review was started.
        self.assertEqual(refused["next_step"], codegraph_tool.INCOMPLETE_NEXT_STEP)
        self.assertNotIn("Go on without the structure index", refused["next_step"])
        for said in ("A review of this checkout is refused for the same reason, so the run does not go on without "
                     "the structure index", "tell the user what the detail names, and call again once it is cleared",
                     "Do not run codegraph yourself"):
            self.assertIn(said, refused["next_step"])
        (self.repository / "shapes" / "elsewhere.py").unlink()
        plain = self.base / "plain"
        shutil.copytree(code_index_fixture.PROJECT, plain)
        refused = self.build(path=str(plain))
        self.assertEqual((refused["status"], refused["reason"], refused["source_reason"]),
                         ("unavailable", "source_not_clean", "source_not_committed"))
        # No review starts on a folder without a commit either: nothing to go on from without the index.
        self.assertEqual(refused["next_step"], codegraph_tool.INCOMPLETE_NEXT_STEP)
        # Every reason the source check has is one a bind explains.
        from nanolize import understanding
        self.assertIn(refused["source_reason"], understanding.NEXT_STEPS)
        self.assertEqual((len(self.calls()), self.entries(), self.left()), (calls, [], []))

    def test_the_next_step_of_a_refused_source_check_is_chosen_by_whether_a_review_can_start(self):
        # Review A-6: the step was chosen by the name of the reason, and only source_incomplete did not offer
        # to go on without the index. A submodule that is checked out and a committed link that leads
        # nowhere have reasons of their own: the host was told to go on, and the review was then refused.
        # (A submodule that is not fetched is no reason any more: tests/test_submodule_intake.py.)
        def commit(message):
            self.git("add", "--all")
            self.git("commit", "--quiet", "--message", message)

        self.git("update-index", "--add", "--cacheinfo", "160000," + self.head + ",vendor_lib")
        self.git("commit", "--quiet", "--message", "A submodule")
        (self.repository / "vendor_lib").mkdir()
        (self.repository / "vendor_lib" / "lib.py").write_text("VALUE = 1\n")  # as a clone has it that fetched it
        refused = self.build()
        self.assertEqual((refused["reason"], refused["source_reason"]), ("source_not_clean", "source_submodule"))
        self.assertEqual(refused["next_step"], codegraph_tool.INCOMPLETE_NEXT_STEP)
        self.assertRegex(refused["detail"], r"holds a Git submodule that is checked out, whose files are none of "
                                            r"this repository's: vendor_lib: Git submodule that is checked out "
                                            r"here, .*: vendor_lib$")
        (self.repository / "vendor_lib" / "lib.py").unlink()
        (self.repository / "vendor_lib").rmdir()
        self.git("rm", "--quiet", "--cached", "vendor_lib")
        # A link that leads nowhere and may be production source by its name: every selection uses it.
        (self.repository / "shapes" / "alias.py").symlink_to("gone.py")
        commit("A source link that leads nowhere")
        refused = self.build()
        self.assertEqual((refused["reason"], refused["source_reason"]), ("source_not_clean", "source_symlink"))
        self.assertEqual(refused["next_step"], codegraph_tool.INCOMPLETE_NEXT_STEP)
        self.assertRegex(refused["detail"], r"cannot follow symbolic links: shapes/alias\.py: Cannot resolve "
                                            r"shapes/alias\.py: FileNotFoundError$")
        (self.repository / "shapes" / "alias.py").unlink()
        # The same among the documents is a file no selection uses: a review starts, and the run goes on
        # without the index, as the step of the reason says.
        (self.repository / "docs").mkdir()
        (self.repository / "docs" / "latest").symlink_to("../build/html")
        commit("A document link that leads nowhere")
        refused = self.build()
        self.assertEqual((refused["reason"], refused["source_reason"]), ("source_not_clean", "source_symlink"))
        self.assertEqual(refused["next_step"], codegraph_tool.SOURCE_NEXT_STEP)
        self.assertRegex(refused["detail"], r"cannot follow symbolic links: docs/latest$")
        (self.repository / "docs" / "latest").unlink()
        self.assertEqual(self.entries(), [])
        # Among the tests it stops no build, because the source check holds no test. A review is refused for
        # it with every selection, and the ready answer says so at once (review A-21). Before: the host
        # learned of it when the review was started, after the conversion and the bind.
        (self.repository / "tests" / "data").mkdir()
        (self.repository / "tests" / "data" / "latest").symlink_to("gone")
        commit("A link among the tests that leads nowhere")
        built = self.build()
        self.assertEqual(built["status"], "ready", built)
        said = codegraph_tool.REVIEW_REFUSED % "Cannot resolve tests/data/latest: FileNotFoundError"
        self.assertEqual(built["warnings"][-1], said)
        self.assertIn("A review of this checkout is refused whatever is selected", said)
        again = self.build()
        self.assertEqual((again["reused"], again["warnings"][-1]), (True, said))
        (self.repository / "tests" / "data" / "latest").unlink()
        commit("No link")
        self.assertNotIn(said, self.build().get("warnings", []))

    def test_a_source_file_that_does_not_parse_stops_no_build(self):
        # mypy: a stub written not to parse made every build answer source_not_clean (source_incomplete). The
        # index is built from the files' bytes, which were read; whether the file's missing analysis matters is
        # asked of a selection, where a review is started.
        (self.repository / "shapes" / "broken.py").write_text("def broken(\n")
        self.git("add", "shapes/broken.py")
        self.git("commit", "-qm", "A file that does not parse")
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(len(self.entries()), 1)

    def test_a_bundle_that_cannot_be_installed_is_the_builds_answer(self):
        shutil.rmtree(self.directory)
        self.served = urllib.error.URLError("offline")
        refused = self.build()
        self.assert_nothing_kept(refused, "download_failed")
        self.served = self.archive()
        self.serve(self.served)
        built = self.build()  # the build installs the bundle it lacks
        self.assertEqual((built["status"], built["installed_now"], built["reused"]), ("ready", True, False))

    def test_a_directory_of_a_repository_is_indexed_as_itself(self):
        whole = self.base / "whole"
        (whole / "docs").mkdir(parents=True)
        (whole / "docs" / "index.md").write_text("# Notes\n")
        shutil.copytree(code_index_fixture.PROJECT, whole / "packages" / "shapes-project")
        self.git("init", "--quiet", "--initial-branch=main", cwd=whole)
        self.git("add", "--all", cwd=whole)
        self.git("commit", "--quiet", "--message", "Two directories", cwd=whole)
        target = whole / "packages" / "shapes-project"
        result = self.build(path=str(target))
        self.assertEqual(result["status"], "ready", result)
        init = self.calls()[0]
        self.assertEqual(init["argv"][-1], init["cwd"] + "/tree/packages/shapes-project")
        self.assertEqual(init["top"], init["cwd"] + "/tree")
        self.assertIn("shapes/base.py", init["files"])
        self.assertNotIn("docs/index.md", init["files"])
        self.assertEqual(self.entries(), [self.git("rev-parse", "HEAD:packages/shapes-project", cwd=whole)])
        self.assertEqual(json.loads(Path(result["receipt_path"]).read_text())["not_indexed"],
                         ["README.md", "scripts/build.sh", "shapes/config/default.yaml"])

    def test_what_the_commit_holds_of_the_tools_own_and_links_that_lead_out_are_left_out_of_the_copy(self):
        (self.repository / ".codegraph").mkdir()
        (self.repository / ".codegraph" / "codegraph.db").write_bytes(b"the project's own index, of some version")
        (self.repository / ".codegraph" / ".gitignore").write_text("!*\n")
        (self.repository / "codegraph.json").write_text('{"exclude": ["shapes/**"]}\n')  # would hide the package
        (self.repository / "shapes" / "codegraph.json").write_text("{}\n")  # a file of that name elsewhere stays
        outside = self.base / "outside.txt"
        outside.write_text("not the project's\n")
        # A snapshot takes no link that leads out of the checkout, but for the directories it does not look into.
        (self.repository / "node_modules").mkdir()
        (self.repository / "node_modules" / "outside").symlink_to(outside)
        (self.repository / "node_modules" / "upward").symlink_to("../../outside.txt")
        (self.repository / "node_modules" / "settings").symlink_to("../.git/config")  # into the copy's own Git directory
        (self.repository / "node_modules" / "gitdir").symlink_to("../.git")  # and to that directory itself
        (self.repository / "tests" / "inside").symlink_to("test_shapes.py")
        (self.repository / "notes.txt").write_bytes(b"committed with\r\nthese line ends\r\n")
        self.git("add", "--all", "--force")
        self.git("commit", "--quiet", "--message", "Commit an index, a configuration and links")
        # Attributes that came after the file: to a Git that compares the bytes, as it does in a fresh copy,
        # the committed line ends of notes.txt are now a change to convert away, and the filter of the YAML
        # file is nowhere.
        (self.repository / ".gitattributes").write_text("*.txt text\n*.yaml filter=missing\n")
        self.git("add", ".gitattributes")
        self.git("commit", "--quiet", "--message", "Add attributes")
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        init = self.calls()[0]
        # The copy reads as unchanged all the same: Git was told not to expect what was left out, and the
        # commit's attributes (line endings to convert, a filter that is not there) change nothing in it.
        self.assertEqual(init["git_status"], "")
        self.assertEqual(init["links"], ["tests/inside"])
        self.assertFalse({".codegraph/codegraph.db", "codegraph.json", "node_modules/outside", "node_modules/upward"}
                         & set(init["files"]))
        self.assertIn("shapes/codegraph.json", init["files"])
        receipt = json.loads(Path(result["receipt_path"]).read_text())
        self.assertEqual(receipt["not_copied"], [".codegraph/.gitignore", ".codegraph/codegraph.db", "codegraph.json",
                                                 "node_modules/gitdir", "node_modules/outside", "node_modules/settings",
                                                 "node_modules/upward"])
        self.assertIn("codegraph.json", result["warnings"][0])
        self.assertEqual(code_index_fixture.dump(result["db_path"]), code_index_fixture.INDEX.read_text().splitlines())
        self.assertNotIn(".codegraph/codegraph.db", receipt["source"]["files"])

    def test_a_commit_that_would_write_through_a_link_where_case_is_ignored_is_refused_before_anything_is_written(self):
        link, plain = ("120000", "blob"), ("100644", "blob")
        for entries, expected in (
                ([(link, "A"), (plain, "a/key")], ("A", "a/key")),
                ([(plain, "docs/x"), (link, "lib/Vendor"), (plain, "lib/vendor/deep/key")], ("lib/Vendor", "lib/vendor/deep/key")),
                ([(link, "README"), (plain, "readme")], ("README", "readme")),
                ([(plain, "Makefile"), (link, "makefile")], ("makefile", "Makefile")),
                ([(link, "Link"), (link, "link")], ("link", "Link")),
                ([(link, "caf\u00e9"), (plain, "CAFE\u0301/menu")], ("caf\u00e9", "CAFE\u0301/menu")),  # one name, composed or not
                ([(link, "a\u200cb"), (plain, "AB/key")], ("a\u200cb", "AB/key")),  # a character such a file system drops
                ([(link, "a"), (plain, "ab/key"), (plain, "b/a/key")], None),  # a part of a name is no leading part
                ([(plain, "readme"), (plain, "README")], None),  # two files: one overwrites the other, inside the copy
                ([(plain, "A"), (plain, "a/key")], None),
                ([(link, "a"), (plain, "b")], None)):
            listed = [(mode, name, 1) for (mode, _), name in entries]
            self.assertEqual(codegraph_tool._through_a_link(listed), expected, entries)
        (self.base / "Case").mkdir()
        if (self.base / "case").exists():
            return  # this file system ignores case itself: a working tree cannot hold the pair the commit is made of
        # A snapshot takes no link that leads out of the checkout, but for the directories it does not look into.
        outside = self.base / "outside"
        outside.mkdir()
        (self.repository / "node_modules" / "vendor").mkdir(parents=True)
        (self.repository / "node_modules" / "Vendor").symlink_to(outside)
        (self.repository / "node_modules" / "vendor" / "key").write_text("a setting\n")
        self.git("add", "--all", "--force")
        self.git("commit", "--quiet", "--message", "A link and a directory that differ in case")
        with patch.object(codegraph_tool, "write_commit_tree", side_effect=AssertionError("the files were written")), \
                patch.object(codegraph_tool, "run_git", wraps=codegraph_tool.run_git) as ran:
            refused = self.build()
        self.assert_nothing_kept(refused, "copy_failed")
        for word in ("node_modules/Vendor", "node_modules/vendor/key", "ignores case"):
            self.assertIn(word, refused["detail"])
        self.assertFalse(any("clone" in call.args for call in ran.call_args_list))  # no copy was begun
        self.assertEqual((self.calls(), list(outside.iterdir())), ([], []))

    def test_a_submodule_of_the_tests_is_the_empty_directory_it_is_in_a_checkout(self):
        self.git("update-index", "--add", "--cacheinfo", "160000," + self.head + ",tests/vendor/lib")
        self.git("commit", "--quiet", "--message", "Test data kept as a submodule")
        (self.repository / "tests" / "vendor" / "lib").mkdir(parents=True)  # as a clone has it that did not fetch it
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        init = self.calls()[0]
        self.assertEqual((init["git_status"], init["empty"]), ("", ["tests/vendor/lib"]))

    def test_the_tools_own_names_in_another_spelling_are_left_out_of_the_copy(self):
        (self.repository / "CodeGraph.json").write_text('{"exclude": ["shapes/**"]}\n')
        (self.repository / ".CODEGRAPH" / "cache").mkdir(parents=True)
        (self.repository / ".CODEGRAPH" / "cache" / "codegraph.db").write_bytes(b"an index of some version")
        (self.repository / "shapes" / "CodeGraph.json").write_text("{}\n")  # elsewhere it is a file like any other
        self.git("add", "--all", "--force")
        self.git("commit", "--quiet", "--message", "The tool's own names, spelled otherwise")
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        init = self.calls()[0]
        self.assertEqual(init["git_status"], "")
        self.assertEqual(sorted(name for name in init["files"] if "codegraph" in name.lower()), ["shapes/CodeGraph.json"])
        self.assertEqual(init["empty"], [])  # nor a directory of that name
        self.assertEqual(json.loads(Path(result["receipt_path"]).read_text())["not_copied"],
                         [".CODEGRAPH/cache/codegraph.db", "CodeGraph.json"])

    def test_a_scratch_directory_is_made_only_in_a_closed_directory_of_the_accounts_own(self):
        second = self.base / "second"
        second.mkdir()
        candidates = [str(self.local), str(second)]
        with patch.object(codegraph_tool, "_base_candidates", lambda: candidates):
            # What another account may have put there first: a directory it can enter, or a link (here to a closed
            # directory of the account's own: the name itself is looked at, not what it leads to). And the account's
            # own directory when it cannot be written.
            (self.base / "elsewhere").mkdir(mode=0o700)

            def directory(mode):
                self.own.mkdir()
                self.own.chmod(mode)  # whatever the mask of whoever runs the tests

            for put in (lambda: directory(0o755), lambda: directory(0o701), lambda: directory(0o500),
                        lambda: self.own.symlink_to(self.base / "elsewhere")):
                put()
                result = self.build()
                self.assertEqual(result["status"], "ready", result)
                self.assertEqual(self.base_of(self.calls()[-1]), second)  # the next candidate served
                self.assertEqual(os.listdir(self.base / "elsewhere"), [])
                self.assertEqual(self.left(), [])  # and nothing was made in what is not the account's own
                self.own.unlink() if self.own.is_symlink() else self.own.rmdir()
                shutil.rmtree(self.store)
            directory(0o755)
            candidates[:] = [str(self.local)]
            refused = self.build()
        self.assert_nothing_kept(refused, "no_local_disk")
        for word in ("TMPDIR", str(self.local), "nanolize-code-index-", "not this account's own", "remove it if it is yours"):
            self.assertIn(word, refused["detail"])
        other = self.base / "elsewhere" / ("nanolize-code-index-%d" % (os.geteuid() + 1))
        other.mkdir(mode=0o700)
        with patch.object(codegraph_tool.os, "getuid", lambda: os.geteuid() + 1):  # closed, and another account's
            self.assertIsNone(codegraph_tool._scratch_home(str(self.base / "elsewhere")))
        self.assertEqual(codegraph_tool._scratch_home(str(self.base / "elsewhere")),
                         self.base / "elsewhere" / self.own.name)

    def test_a_tool_that_cannot_lock_its_database_is_started_once_more_on_the_next_directory(self):
        first, second, third = (self.base / name for name in ("first", "second", "third"))
        for path in (first, second, third):
            path.mkdir()
        mounts = self.base / "mounts"
        mounts.write_text(f"share {first} 9p rw 0 0\n/dev/sda1 {second} ext4 rw 0 0\n/dev/sdb1 {third} xfs rw 0 0\n")
        candidates = [str(first), str(second), str(third)]
        with patch.object(codegraph_tool, "_base_candidates", lambda: candidates), \
                patch.object(codegraph_tool, "MOUNTS", str(mounts)):
            # A file system the machine does not call a network's, on which the tool fails as it does on one.
            self.settings(locked_in=[str(first)])
            result = self.build()
            self.assertEqual(result["status"], "ready", result)
            self.assertEqual([(call["argv"][0], self.base_of(call)) for call in self.calls()],
                             [("init", first), ("init", second), ("status", second)])
            receipt = json.loads(Path(result["receipt_path"]).read_text())
            self.assertEqual((receipt["base_directory"], receipt["base_filesystem"], receipt["locked_bases"]),
                             (str(second), "ext4", [f"{first} (9p)"]))
            self.assertTrue(any(str(first) in warning and "TMPDIR" in warning for warning in result["warnings"]))
            self.assertEqual(len(self.starts(Path(result["db_path"]).parent / "codegraph.log")), 3)  # the log has both
            self.assertEqual([self.left(path) for path in (first, second, third)], [[], [], []])
            # Once more and no more: the third directory is not tried, and the answer names the two.
            shutil.rmtree(self.store)
            self.settings(locked_in=[str(first), str(second)])
            refused = self.build()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "index_failed"), refused)
            for word in (f"{first} (9p)", f"{second} (ext4)", "database is locked"):  # the two before the tool's words
                self.assertIn(word, refused["detail"])
            self.assertEqual(refused["locked_bases"], [f"{first} (9p)", f"{second} (ext4)"])
            self.assertEqual(len(self.calls()), 5)
            self.assertFalse((third / self.own.name).exists())
            # A second start that fails for a reason of its own keeps that reason and its own words, which come
            # first; what came before it is a field of the answer, whole, and in the detail as far as that has room.
            self.settings(locked_in=[str(first)], status_state="building")
            refused = self.build()
            self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "index_not_current"), refused)
            self.assertTrue(refused["detail"].startswith("The tool does not call its index complete"), refused["detail"])
            self.assertIn("building", refused["detail"])
            self.assertEqual(refused["locked_bases"], [f"{first} (9p)"])
            said = f" (in {second} (ext4), after the tool could not lock its database in {first} (9p))"
            self.assertTrue(refused["detail"].endswith(said) or len(refused["detail"]) == 500, refused["detail"])
            # No other directory to build in: the failure it is, with the words of the tool.
            candidates[:] = [str(self.base / "missing"), str(first)]
            self.settings(locked_in=[str(first)])
            refused = self.build()
        self.assertEqual((refused["status"], refused["reason"]), ("unavailable", "index_failed"), refused)
        for word in (f"{first} (9p)", "no other directory", "database is locked"):
            self.assertIn(word, refused["detail"])
        self.assertTrue("Passed over: %s (no writable directory)" % (self.base / "missing") in refused["detail"]
                        or len(refused["detail"]) == 500, refused["detail"])
        self.assertEqual((refused["locked_bases"], self.entries()), ([f"{first} (9p)"], []))
        # An answer that knew of no such start has no such field.
        self.settings(init="fail")
        self.assertNotIn("locked_bases", self.build())

    def test_a_start_the_runner_could_not_make_is_the_bundles_only_when_the_error_names_its_command(self):
        command = str(self.directory / "bin" / "codegraph")

        def failing(error):
            return patch.object(verification, "_run_process", return_value={
                "name": "codegraph-init", "exit_code": None, "status": "execution_failed", "error": error})

        for error, reason in (
                ("OSError: bwrap: setting up uid map: Permission denied", "index_failed"),
                ("FileNotFoundError: [Errno 2] No such file or directory: '/usr/bin/bwrap'", "index_failed"),
                ("OSError: [Errno 28] No space left on device: %r" % command, "index_failed"),
                ("FileNotFoundError: [Errno 2] No such file or directory: %r" % command, "bundle_does_not_start"),
                ("PermissionError: [Errno 13] Permission denied: %r" % command, "bundle_does_not_start"),
                ("OSError: [Errno 8] Exec format error: %r" % command, "bundle_does_not_start")):
            with self.subTest(error), failing(error):
                refused = self.build()
            self.assert_nothing_kept(refused, reason)
            self.assertIn(error[-150:], refused["detail"])  # whichever it is, with the error's words
        # These are the runner's words as written here; what it really says of a bundle that is no program is
        # held by test_a_bundle_that_cannot_be_executed_is_an_answer, which starts one.

    def test_a_commit_too_large_to_copy_is_refused_and_the_room_asked_for_is_the_commits(self):
        # What a snapshot does not hold: a directory it skips. The copy holds the whole commit all the same.
        (self.repository / "node_modules").mkdir()
        (self.repository / "node_modules" / "bundled.bin").write_bytes(os.urandom(3_000_000))
        self.git("add", "--all", "--force")
        self.git("commit", "--quiet", "--message", "Commit a directory a snapshot skips")
        size = sum(int(line.split()[3]) for line in self.git("ls-tree", "-r", "-l", "HEAD").splitlines())
        self.assertGreater(size, 3_000_000)
        asked = []

        def usage(free):
            def disk_usage(path):
                asked.append(path)
                return type("Usage", (), {"free": free})
            return patch.object(codegraph_tool.shutil, "disk_usage", disk_usage)

        with patch.object(codegraph_tool, "FREE_BYTES", 0):
            with usage(2 * size - 1):
                refused = self.build()
            self.assert_nothing_kept(refused, "no_local_disk")
            self.assertIn("MB needed", refused["detail"])
            with usage(2 * size):
                self.assertEqual(self.build()["status"], "ready")
        self.assertEqual(asked, [str(self.local)] * 2)
        shutil.rmtree(self.store)
        calls = len(self.calls())
        with patch.object(codegraph_tool, "MAX_COMMIT_BYTES", size - 1), \
                patch.object(codegraph_tool, "_local_bases", side_effect=AssertionError("a directory was looked for")):
            refused = self.build()
        self.assert_nothing_kept(refused, "copy_failed")
        self.assertIn(f"{size:,} bytes", refused["detail"])
        with patch.object(codegraph_tool, "MAX_COMMIT_BYTES", size):
            self.assertEqual(self.build()["status"], "ready")
        shutil.rmtree(self.store)
        # Memory that runs out while the commit is read is an answer too.
        with patch.object(codegraph_tool, "write_commit_tree", side_effect=MemoryError()):
            refused = self.build()
        self.assert_nothing_kept(refused, "copy_failed")
        self.assertIn("MemoryError", refused["detail"])
        self.assertEqual(len(self.calls()), calls + 2)
        self.assertEqual(codegraph_tool.MAX_COMMIT_BYTES, 2 * 1024 ** 3)

    def test_a_copy_that_is_not_at_the_commit_and_a_stored_file_that_is_not_the_index_are_refused(self):
        (self.repository / "shapes" / "units.py").write_text("FACTOR = 3\n")
        self.git("commit", "--quiet", "--all", "--message", "A second commit")
        real = codegraph_tool.run_git

        def run(root, *arguments, **options):
            if "update-ref" in arguments:  # the copy's head is set to the commit before
                arguments = (*arguments[:-1], self.head)
            return real(root, *arguments, **options)

        with patch.object(codegraph_tool, "run_git", run):
            refused = self.build()
        self.assert_nothing_kept(refused, "copy_failed")
        self.assertIn("not at the commit", refused["detail"])
        self.assertEqual(self.calls(), [])
        copyfile = shutil.copyfile

        def cut(source, target, **options):
            done = copyfile(source, target, **options)
            if Path(target).name == "codegraph.db" and Path(target).parent.name.startswith(".building-"):
                os.truncate(target, 4096)  # a disk that filled up, a copy that ended early
            return done

        with patch.object(codegraph_tool.shutil, "copyfile", cut):
            refused = self.build()
        self.assert_nothing_kept(refused, "index_failed")
        self.assertIn("could not be stored", refused["detail"])
        self.assertEqual([path.name for path in self.store.iterdir() if path.name.startswith(".building-")], [])

    def test_no_template_of_the_account_reaches_the_copy(self):
        template = self.home / "git-template"
        (template / "hooks").mkdir(parents=True)
        (template / "hooks" / "post-checkout").write_text("#!/bin/sh\ntouch %s\n" % (self.base / "hook-ran"))
        (template / "hooks" / "post-checkout").chmod(0o755)
        (self.home / ".gitconfig").write_text("[init]\n\ttemplateDir = %s\n" % template)
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        self.assertEqual(self.calls()[0]["hooks"], [])
        self.assertFalse((self.base / "hook-ran").exists())

    def test_a_stored_database_that_is_a_link_is_no_entry(self):
        from nanolize import understanding
        from nanolize.repository import collect_snapshot
        first = self.build()
        snapshot = collect_snapshot(self.repository)
        binding = understanding._binding(snapshot, understanding._clean_source(self.repository, snapshot))
        self.assertEqual(codegraph_tool.stored_index(self.state, binding)["db_path"], first["db_path"])
        database, elsewhere = Path(first["db_path"]), self.base / "elsewhere.db"
        database.rename(elsewhere)
        database.symlink_to(elsewhere)  # the same bytes, which the receipt names: read through a link all the same
        self.assertIsNone(codegraph_tool.stored_index(self.state, binding))
        self.assertEqual(codegraph_tool.stored_entries(self.state), [])
        again = self.build()
        self.assertEqual((again["status"], again["reused"], database.is_symlink()), ("ready", False, False))

    def test_an_index_whose_rows_hold_what_is_no_text_is_an_answer(self):
        template = self.directory / "fake" / "template.db"
        connection = sqlite3.connect(template)
        connection.execute("INSERT INTO nodes (id, kind, name, qualified_name, file_path, language, start_line, end_line, "
                           "start_column, end_column, updated_at) VALUES ('file:odd', 'file', 'odd', 'odd', X'00FF', "
                           "'python', 1, 1, 0, 0, 0)")
        connection.execute("INSERT INTO unresolved_refs (from_node_id, reference_name, reference_kind, line, col) "
                           "VALUES ('file:odd', 'register_all', 'calls', 1, 0)")
        connection.commit()
        connection.close()
        refused = self.build()
        self.assert_nothing_kept(refused, "index_failed")
        self.assertIn("cannot be read", refused["detail"])

    def test_the_stored_index_holds_no_index_that_calls_a_json_function(self):
        from nanolize import understanding
        if sqlite3.sqlite_version_info < (3, 31):
            self.skipTest("this SQLite always trusts a file's schema")
        # The tool's database as its schema defines it: the index of the edges' metadata, which calls JSON
        # functions, beside indexes that do not (a plain one, one of an expression, a partial one, and one
        # whose own name and whose table's name only begin like such a function's).
        kept = {"idx_edges_kind": "CREATE INDEX idx_edges_kind ON edges(kind)",
                "idx_nodes_lower_name": "CREATE INDEX idx_nodes_lower_name ON nodes(lower(name))",
                "idx_files_generated": "CREATE INDEX idx_files_generated ON files(path) WHERE generated = 1",
                "json_notes_text": "CREATE INDEX json_notes_text ON json_notes(text)"}
        template = self.directory / "fake" / "template.db"
        connection = sqlite3.connect(template)
        for statement in ("CREATE TABLE json_notes (text TEXT)", code_index_fixture.SYNTHESIS_SITE, *kept.values()):
            connection.execute(statement)
        connection.commit()
        connection.close()

        def indexes(database):
            connection = codegraph_tool.open_index(database)
            try:
                return {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'index' "
                                                               "AND sql IS NOT NULL")}
            finally:
                connection.close()

        self.assertEqual(indexes(template), {"idx_edges_synthesis_site", *kept})
        built = self.build()
        self.assertEqual(built["status"], "ready", built)
        stored = Path(built["db_path"])
        self.assertEqual(indexes(stored), set(kept))
        # The drop is in the one file that the receipt names by its digest, and no row went with it.
        self.assertEqual(json.loads(Path(built["receipt_path"]).read_text())["db_sha256"],
                         hashlib.sha256(stored.read_bytes()).hexdigest())
        self.assertEqual(code_index_fixture.dump(stored), code_index_fixture.INDEX.read_text().splitlines())
        # A bind's reader does not trust the schema. On an SQLite to which the JSON functions are not harmless
        # it is refused the database as the tool wrote it, whatever it asks, and reads the stored one.
        plain = understanding._read_index(template)
        with code_index_fixture.json_unsafe():
            with self.assertRaises(understanding._IndexRefusal) as refused:
                understanding._read_index(template)
            self.assertEqual(refused.exception.code, "index_unreadable")
            self.assertEqual(understanding._read_index(stored)["nodes"], plain["nodes"])

    def test_an_index_that_no_reader_of_this_machine_reads_is_an_answer_of_the_build(self):
        from nanolize import scope_check, understanding
        from nanolize.repository import collect_snapshot
        if sqlite3.sqlite_version_info < (3, 31):
            self.skipTest("this SQLite always trusts a file's schema")
        template, pristine = self.directory / "fake" / "template.db", self.base / "pristine.db"
        shutil.copyfile(template, pristine)

        def changed(statement):
            shutil.copyfile(pristine, template)
            connection = sqlite3.connect(template)
            connection.execute(statement)
            connection.commit()
            connection.close()

        # A schema of the tool with an index of a function that the build does not drop and that the SQLite
        # of this machine does not count as harmless (here lower(), made a function of the application). The
        # build reads its rows, and a bind, which does not trust the schema, would be refused the whole file:
        # the build says so itself and stores nothing.
        changed("CREATE INDEX idx_nodes_lower_name ON nodes(lower(name))")
        with code_index_fixture.unsafe_functions(("lower", 1)):
            refused = self.build()
        self.assert_nothing_kept(refused, "index_unreadable")
        for said in ("a bind on this machine could not read it", "SQLite %s of this Python" % sqlite3.sqlite_version,
                     "is not trusted", "DatabaseError"):
            self.assertIn(said, refused["detail"])
        for name in ("idx_nodes_lower_name", "lower"):  # SQLite's own words name what it stopped at: a name of the file's
            self.assertNotIn(name, refused["detail"])
        self.assertEqual(len(self.starts(refused["log_path"])), 2)
        # Where SQLite counts the function as harmless, the same database is an index, with that index in it.
        built = self.build()
        self.assertEqual((built["status"], built["reused"]), ("ready", False), built)
        self.assertFalse(Path(refused["log_path"]).exists())
        shutil.rmtree(self.store)
        # A row in the list of files that no reader takes (the question whether the index can be bound, which
        # the scope check asks first, reads that list): no index either.
        changed("UPDATE files SET content_hash = X'00FF' WHERE path = 'shapes/draw.py'")
        with self.assertRaises(understanding._IndexRefusal):
            understanding._read_index(template, whole=False)
        refused = self.build()
        self.assert_nothing_kept(refused, "index_unreadable")
        self.assertIn("a row of another shape", refused["detail"])
        # A row among the edges that a bind does not read is the bind's to refuse, and nobody else's: the build
        # stores the index with its receipt's registrations, the question still says it can be bound, and
        # the scope check reads it, as the guide says of the class bind_missing.
        changed("UPDATE edges SET col = 'seven' WHERE kind = 'imports'")
        built = self.build()
        self.assertEqual(built["status"], "ready", built)
        self.assertEqual((built["reused"], built["registration_count"]), (False, 2))
        with self.assertRaises(understanding._IndexRefusal) as bind:
            understanding._read_index(built["db_path"])
        self.assertEqual(bind.exception.code, "index_unreadable")
        snapshot = collect_snapshot(self.repository)
        self.assertIsNone(understanding.index_refusal(built["db_path"], snapshot))
        self.assertEqual(scope_check.index_state(built["db_path"], snapshot)[0], "read")

    def test_the_entry_of_an_earlier_release_is_built_again_and_never_taken(self):
        from nanolize import understanding
        from nanolize.repository import collect_snapshot
        if sqlite3.sqlite_version_info < (3, 31):
            self.skipTest("this SQLite always trusts a file's schema")
        template = self.directory / "fake" / "template.db"
        connection = sqlite3.connect(template)
        connection.execute(code_index_fixture.SYNTHESIS_SITE)
        connection.commit()
        connection.close()
        # What the release before this one left in a store: the database with the tool's index that calls
        # JSON functions, and a receipt of the form 1.
        with patch.object(codegraph_tool, "JSON_CALL", re.compile("(?!)")), patch.object(codegraph_tool, "ENTRY_VERSION", 1):
            earlier = self.build()
        self.assertEqual((earlier["status"], earlier["reused"], len(self.calls())), ("ready", False, 2))
        receipt = json.loads(Path(earlier["receipt_path"]).read_text())
        self.assertEqual(receipt["schema_version"], 1)
        with code_index_fixture.json_unsafe(), self.assertRaises(understanding._IndexRefusal):
            understanding._read_index(earlier["db_path"])
        snapshot = collect_snapshot(self.repository)
        binding = understanding._binding(snapshot, understanding._clean_source(self.repository, snapshot))
        # To this release it is the index of no source, and so is an entry that does not name its form: no bind
        # takes it, and the store says what it holds instead. The entry is whole all the same, for a reader
        # that judges an index by its rows.
        self.assertFalse(codegraph_tool.index_current(receipt, binding))
        self.assertFalse(codegraph_tool.index_current({key: value for key, value in receipt.items()
                                                       if key != "schema_version"}, binding))
        self.assertTrue(codegraph_tool.index_current({**receipt, "schema_version": 2}, binding))
        self.assertIsNone(codegraph_tool.stored_index(self.state, binding))
        self.assertEqual(codegraph_tool.stored_instead(self.state, binding), "release")
        self.assertEqual([found["db_path"] for found in codegraph_tool.stored_entries(self.state)], [earlier["db_path"]])
        # A build does not return it: it stores the tree again, in place of that entry, without that index.
        again = self.build()
        self.assertEqual((again["status"], again["reused"], len(self.calls())), ("ready", False, 4))
        self.assertEqual((again["db_path"], len(self.entries())), (earlier["db_path"], 1))
        self.assertNotEqual(again["db_sha256"], earlier["db_sha256"])
        found = codegraph_tool.stored_index(self.state, binding)
        self.assertEqual((found["db_path"], found["receipt"]["schema_version"]), (again["db_path"], 2))
        with code_index_fixture.json_unsafe():
            self.assertEqual(len(understanding._read_index(again["db_path"])["nodes"]), 57)
        self.assertEqual((self.build()["reused"], len(self.calls())), (True, 4))
        # An entry of these files by another version of the tool is said first: that is what a build changes.
        Path(again["receipt_path"]).write_text(json.dumps({**found["receipt"], "schema_version": 1, "version": "1.6.3"}))
        self.assertEqual(codegraph_tool.stored_instead(self.state, binding), "version")

    def test_a_file_name_that_is_no_text_is_spelled_out_in_the_receipt(self):
        name = os.fsdecode(b"tests/data-\xff.txt")
        try:
            (self.repository / name).write_text("bytes that are no UTF-8 in a name\n")
        except OSError:
            self.skipTest("this file system takes no such name")
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "A name that is no text")
        result = self.build()
        self.assertEqual(result["status"], "ready", result)
        receipt = json.loads(Path(result["receipt_path"]).read_text(encoding="utf-8"))
        self.assertIn("tests/data-\\xff.txt", receipt["not_indexed"])

    def run_cli(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([*argv, "--json"])
        return status, json.loads(output.getvalue())

    def test_the_command_builds_the_index_and_says_why_it_could_not(self):
        status, refused = self.run_cli("code-index", str(self.repository), "--state-root", str(self.state))
        self.assertEqual((status, refused["error"]), (2, "PermissionError"))
        status, built = self.run_cli("code-index", str(self.repository), "--state-root", str(self.state),
                                     "--allow-execution")
        self.assertEqual((status, built["status"], built["counts"]["nodes"]), (0, "ready", 57))
        shutil.rmtree(self.store)
        self.settings(init="locked")
        status, failed = self.run_cli("code-index", str(self.repository), "--state-root", str(self.state),
                                      "--allow-execution", "--timeout", "60")
        self.assertEqual((status, failed["status"], failed["reason"]), (1, "unavailable", "index_failed"))

    def test_the_store_is_private_to_job_sessions_and_the_skip_lists_name_the_tools_directory(self):
        self.build()
        (self.state / "jobs").mkdir()
        self.assertIn(str(self.store), codex_boundary.state_paths(self.state / "jobs"))
        self.assertEqual(codegraph_tool.STORE, self.store.name)
        self.assertTrue(is_skipped_dir(".codegraph") and is_skipped_dir("graphify-out"))
        self.assertTrue({".codegraph", "graphify-out"} <= effort.SKIP)
        # A runner that left an index of its own in a job's tree: it is not committed with the candidate.
        (self.repository / ".codegraph").mkdir()
        (self.repository / ".codegraph" / "codegraph.db").write_bytes(b"an index")
        (self.repository / "shapes" / "new.py").write_text("VALUE = 1\n")
        execution._commit(self.repository)
        self.assertEqual([name for name in self.git("show", "--name-only", "--format=").splitlines()], ["shapes/new.py"])
        self.assertIn(".codegraph/", (ROOT / ".gitignore").read_text().splitlines())


@unittest.skipUnless(sys.platform.startswith("linux"), "bubblewrap is Linux's")
class SandboxTests(BuildCase):
    def test_in_a_sandbox_the_tool_has_no_network_and_sees_nothing_of_an_agent(self):
        del os.environ[check_sandbox.SWITCH]
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap on this machine")
        secret = self.home / ".claude" / "credentials.json"
        secret.parent.mkdir()
        secret.write_text("{}")
        self.settings(probe=[str(secret), "/usr/bin"])
        started = []
        real = subprocess.Popen

        def popen(command, **options):
            started.append(list(command))
            return real(command, **options)

        with patch.object(verification.subprocess, "Popen", popen):
            result = self.build()
        self.assertEqual(result["status"], "ready", result)
        receipt = json.loads(Path(result["receipt_path"]).read_text())
        self.assertEqual(receipt["confinement"], "sandbox")
        commands = [command for command in started if str(self.directory / "bin" / "codegraph") in command]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertEqual(Path(command[0]).name, "bwrap")
            self.assertIn("--unshare-net", command)
            self.assertIn(str(secret.parent), [command[at + 1] for at, word in enumerate(command) if word == "--tmpfs"])
            self.assertEqual(command[command.index("--") + 1:][1:3], ["init", "--local-only"]
                             if "init" in command else ["status", "--json"])
        init, status = self.starts(Path(result["db_path"]).parent / "codegraph.log")
        self.assertEqual(init["sees"], {str(secret): False, "/usr/bin": True})
        # The copy still reads its commit there, through the objects it borrows, and the home is the scratch's.
        self.assertEqual((init["head"], init["git_status"]), (self.head, ""))
        self.assertEqual(init["env"]["HOME"], init["cwd"] + "/home")
        self.assertEqual(init["env"]["TMPDIR"], init["cwd"] + "/tmp")
        self.assertEqual(receipt["home_written"], [])
        self.assertEqual(code_index_fixture.dump(result["db_path"]), code_index_fixture.INDEX.read_text().splitlines())

    def test_a_check_of_a_job_runs_with_an_empty_directory_where_the_stored_indexes_are(self):
        del os.environ[check_sandbox.SWITCH]
        if check_sandbox.program() is None:
            self.skipTest("no usable bubblewrap on this machine")
        self.assertEqual(self.build()["status"], "ready")
        job = self.state / "jobs" / "jobs" / ("ab" * 16)  # a job of the review whose state holds the store
        job.mkdir(parents=True)
        (self.state / "jobs" / "registry.lock").write_text("")
        private = codex_boundary.private_paths({"job_dir": str(job), "root": str(self.repository)})
        self.assertIn(str(self.store), private)
        candidate = self.base / "candidate"
        candidate.mkdir()
        check = verification._checks([{"name": "looks", "argv": [
            sys.executable, "-c", "import os, sys; print(sorted(os.listdir(sys.argv[1])))", str(self.store)]}])[0]
        started, real = [], subprocess.Popen

        def popen(command, **options):
            started.append(list(command))
            return real(command, **options)

        with confinement.named(private), patch.object(verification.subprocess, "Popen", popen):
            seen = verification._run_process(candidate, check)
        self.assertEqual((seen["status"], seen["stdout"].strip()), ("passed", "[]"), seen)
        command = next(command for command in started if "looks" not in command and Path(command[0]).name == "bwrap")
        self.assertIn(str(self.store), [command[at + 1] for at, word in enumerate(command) if word == "--tmpfs"])
        self.assertEqual(len(self.entries()), 1)  # outside, the index is where it was


class DocumentTests(unittest.TestCase):
    """The guide's two sections on the tool are held to the module; other sections of the page are other
    tests' subject, but for the rule that no page shows a command line of the tool."""

    def setUp(self):
        self.guide = GUIDE.read_text(encoding="utf-8")
        parts = re.split(r"(?m)^## ", self.guide)
        self.sections = {part.partition("\n")[0]: part for part in parts[1:]}
        self.own = "\n".join(self.sections.get(name, "") for name in ("Prepare the pinned tool", "Build the index"))
        self.flat = " ".join(self.own.split())  # a sentence may be broken anywhere

    def test_the_guide_names_the_pin_the_owner_settings_and_every_reason(self):
        self.assertTrue({"Prepare the pinned tool", "Build the index"} <= set(self.sections), sorted(self.sections))
        for said in ("codegraph " + codegraph_tool.VERSION, "extraction version " + codegraph_tool.EXTRACTION_VERSION,
                     "nanolize codegraph-prepare --allow-execution", "nanolize code-index",
                     "`prepare_codegraph(allow_execution=True)`", "`build_code_index(path, state_root, allow_execution=True)`",
                     "`--archive FILE`", "`" + codegraph_tool.ARCHIVE_VARIABLE + "`", "`NPM_CONFIG_REGISTRY`",
                     "`<state_root>/code-index/<tree id>/`", "tools/codegraph-<version>-<platform>`",
                     "scripts/verify_codegraph_integration.py", "thirty days", "`init --local-only`",
                     "`status --json --strict`", "`" + codegraph_tool.SCRATCH + "<user number>/`",
                     "more than 2 GiB", "a record for diagnosis", "no later call compares", "`chmod go-w`",
                     "twice the commit's files plus 200 MB", "started once more"):
            self.assertTrue(said in self.flat, said)
        self.assertEqual((codegraph_tool.KEEP_SECONDS, codegraph_tool.MAX_COMMIT_BYTES, codegraph_tool.FREE_BYTES),
                         (30 * 86400, 2 * 1024 ** 3, 200 * 1024 ** 2))
        # No page names another release of the tool.
        self.assertEqual(set(re.findall(r"codegraph ([0-9]+\.[0-9]+\.[0-9]+)", " ".join(self.guide.split()))),
                         {codegraph_tool.VERSION})
        for key in codegraph_tool.PACKAGES:
            self.assertTrue("`" + key + "`" in self.own, key)
        for name in (*codegraph_tool.SWITCHES, "PATH", "HOME", "TMPDIR", *codegraph_tool.LOCALE):
            self.assertTrue("`" + name in self.own, name)
        for name, value in codegraph_tool.SWITCHES.items():
            self.assertTrue("`%s=%s`" % (name, value) in self.own, name)
        # Every reason the module can give is explained where an owner looks it up, and no other.
        source = (ROOT / "src" / "nanolize" / "codegraph_tool.py").read_text(encoding="utf-8")
        given = set(re.findall(r'(?:_unavailable\(result, |_Refused\(|_Failed\(|return |else )"([a-z]+(?:_[a-z]+)+)"', source))
        self.assertEqual(given, set(codegraph_tool.REASONS))
        self.assertGreaterEqual(len(given), 21)
        # Each has one row of a table of reasons, whose first cell names reasons and nothing else.
        rows = [re.findall(r"`([^`]+)`", line.split("|")[1]) for line in self.own.splitlines() if line.startswith("| `")]
        explained = [name for names in rows if set(names) <= set(codegraph_tool.REASONS) for name in names]
        self.assertEqual(sorted(explained), sorted(codegraph_tool.REASONS))

    def test_no_page_of_the_guide_shows_a_command_line_of_the_tool(self):
        flat = " ".join(self.guide.split())
        fenced = re.findall(r"```[a-z]*\n(.*?)```", self.guide, re.S)
        self.assertTrue(fenced)
        for block in fenced:
            for line in block.splitlines():
                self.assertIsNone(re.match(r"\s*(\$ )?(npx |npm |[A-Z_]+=\S+ )*codegraph\b", line), line)
        for block in re.findall(r"```[a-z]*\n(.*?)```", self.own, re.S):  # in the two sections: nanolize's commands alone
            for line in block.splitlines():
                self.assertRegex(line.strip(), r"^(nanolize |python |#|$)", line)
        for word in NEVER:
            self.assertFalse("codegraph " + word in flat, word)
        self.assertIsNone(re.search(r"`codegraph (init|status|index|sync)\b", flat))
        # The rule itself is written down.
        self.assertTrue("Nobody types a codegraph command" in self.flat)

if __name__ == "__main__":
    unittest.main()
