#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the real codegraph bundle against what nanolize expects of it.

No recorded index stands in for the tool's output here: the pinned bundle is installed (from the
registry, or from ``--archive FILE`` on a machine that does not reach it) and nanolize builds the
index of the sample project (examples/structure_index/project) with it, exactly as a run does
(nanolize.codegraph_tool.build_code_index). The script then checks that

- the index is the recorded one (examples/structure_index/index.jsonl), row for row;
- a second build gives the same rows, and so does a build with the tool's native parser switched
  off (CODEGRAPH_KERNEL=0, the fallback a platform without that parser uses);
- the project as a directory of a larger repository gives the same rows;
- a commit that holds a configuration and an index of the tool's own, a link that leads out of the
  checkout and attributes that convert line ends still gives the same rows: none of them is obeyed;
- the repository is untouched (every file and the Git directory, byte for byte) and nothing was
  added to the home directory or to the tool's own home;
- a commit that only adds a test keeps the stored index current, and a changed source file makes
  it stale.

Run it by hand before the pin moves, on each platform whose archive is listed, and before the first
use of a platform on which the pinned bundle was not run (docs/structure-index.md says which). It writes into a
new directory (``--output``, else a temporary one) and into nanolize's tools directory, where the
bundle is installed; point XDG_CACHE_HOME elsewhere to keep that out of the account's cache. With
``--require-sandbox`` it refuses to start the tool where the check sandbox is not usable, so that
the tool runs without network. ``--record FILE`` writes the rows of the first build as the
recorded index, after a pin has moved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from nanolize import check_sandbox, codegraph_tool, understanding
from nanolize.repository import collect_snapshot

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "structure_index"


def _git(root, *args):
    return subprocess.run([
        "git", "-C", str(root), "-c", "core.hooksPath=" + os.devnull, "-c", "commit.gpgsign=false",
        "-c", "user.name=Structure index check", "-c", "user.email=structure-index@example.invalid", *args,
    ], check=True, capture_output=True, text=True, timeout=60).stdout.strip()


def _listing(directory):
    """Every file below ``directory`` with its bytes, the Git directory included."""
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(directory).rglob("*")) if path.is_file() and not path.is_symlink()}


def _home():
    """What a tool that wrote into the home directory would have changed: the names in it, and what
    codegraph keeps in a directory of its own there."""
    home = Path.home()
    own = home / ".codegraph"
    return {"names": sorted(os.listdir(home)), "codegraph": _listing(own) if own.is_dir() else None}


def _binding(repository):
    # The source check is given the snapshot's own root, which is the resolved one: a temporary directory can
    # lie behind a link (as on macOS), and the check holds every file to the root it is given.
    snapshot = collect_snapshot(repository)
    return understanding._binding(snapshot, understanding._clean_source(Path(snapshot["root"]), snapshot))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="The platform package's archive as a local file; checked against the "
                        "pinned sha512 like a download")
    parser.add_argument("--output", type=Path, help="New directory for the disposable repository and the stores")
    parser.add_argument("--require-sandbox", action="store_true",
                        help="Refuse to start the tool where the check sandbox is not usable")
    parser.add_argument("--record", type=Path, help="Write the rows of the first build to this file")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    if not SAMPLE.is_dir():
        parser.error("The sample project is not beside this script: " + str(SAMPLE))
    if args.output is None:
        destination = Path(tempfile.mkdtemp(prefix="nanolize-structure-index-check-"))
    else:
        destination = args.output.absolute()
        if destination.exists() or destination.is_symlink():
            parser.error("--output must name a new directory")
        destination.mkdir(parents=True)
    result = {"status": "failed", "version": codegraph_tool.VERSION, "platform": codegraph_tool.platform_key(),
              "output": str(destination), "checks": {}}
    checks, started = result["checks"], time.monotonic()

    def finish(reason=None):
        result["seconds"] = round(time.monotonic() - started, 1)
        if reason is not None:
            result["reason"] = reason
        elif checks and all(checks.values()):
            result["status"] = "passed"
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "passed" else 1

    confined = check_sandbox.kind() is not None
    result["confinement"] = "sandbox" if confined else "environment"
    if args.require_sandbox and not confined:
        return finish("The check sandbox is not usable here, and --require-sandbox was given")
    home_before = _home()
    prepared = codegraph_tool.prepare_codegraph(allow_execution=True, timeout=args.timeout, archive=args.archive)
    result["bundle"] = {key: prepared.get(key) for key in ("status", "reason", "detail", "installed_now", "integrity",
                                                           "files", "bytes", "source")}
    if prepared["status"] != "ready":
        return finish("The bundle is not available: " + prepared["reason"])

    repository = destination / "repository"
    shutil.copytree(SAMPLE / "project", repository)
    _git(repository, "init", "--quiet", "--initial-branch=main")
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "--message", "The sample project")
    head = _git(repository, "rev-parse", "HEAD")
    before = _listing(repository)

    def build(name, path=repository, **switches):
        with patch.object(codegraph_tool, "SWITCHES", {**codegraph_tool.SWITCHES, **switches}):
            built = codegraph_tool.build_code_index(str(path), str(destination / name), allow_execution=True,
                                                    timeout=args.timeout)
        result.setdefault("builds", {})[name] = {key: built.get(key) for key in (
            "status", "reason", "detail", "log_path", "reused", "counts", "confinement", "seconds", "db_sha256")}
        return built

    first = build("state-first")
    if first["status"] != "ready":
        return finish("The index was not built: " + first["reason"])
    receipt = json.loads(Path(first["receipt_path"]).read_text(encoding="utf-8"))
    rows = codegraph_tool.dump_index(first["db_path"])
    if args.record is not None:
        args.record.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    recorded = (SAMPLE / "index.jsonl").read_text(encoding="utf-8").splitlines()
    checks["the index is the recorded one"] = rows == recorded
    if rows != recorded:
        result["differences"] = {"only_built": sorted(set(rows) - set(recorded))[:10],
                                 "only_recorded": sorted(set(recorded) - set(rows))[:10]}
    checks["the gate saw the pinned versions at the commit"] = (
        (receipt["version"], receipt["extraction_version"], receipt["source"]["git_head"])
        == (codegraph_tool.VERSION, codegraph_tool.EXTRACTION_VERSION, head))
    checks["the database is one file"] = sorted(path.name for path in Path(first["db_path"]).parent.iterdir()) == [
        "codegraph.db", "codegraph.log", "receipt.json", "status.json"]
    checks["the tool ran as the receipt says"] = receipt["confinement"] == result["confinement"]
    checks["the tool wrote nothing into its home directory"] = receipt["home_written"] == []
    checks["a module's registrations are listed"] = [
        (item["file"], item["line"], item["call"]) for item in receipt["registrations"]] == [
        ("shapes/plugins/builtin.py", 6, "register"), ("shapes/plugins/builtin.py", 7, "register")]
    checks["a second call finds the stored index"] = build("state-first").get("reused") is True

    second = build("state-second")
    checks["two builds are equal"] = (second["status"] == "ready"
                                      and codegraph_tool.dump_index(second["db_path"]) == rows)
    fallback = build("state-fallback", CODEGRAPH_KERNEL="0")
    checks["the build without the native parser is equal"] = (
        fallback["status"] == "ready" and codegraph_tool.dump_index(fallback["db_path"]) == rows)

    # The same project as one directory of a larger repository.
    larger = destination / "larger"
    (larger / "docs").mkdir(parents=True)
    (larger / "docs" / "index.md").write_text("# Notes\n", encoding="utf-8")
    (larger / "elsewhere.py").write_text("def elsewhere():\n    return 1\n", encoding="utf-8")
    shutil.copytree(SAMPLE / "project", larger / "packages" / "sample")
    _git(larger, "init", "--quiet", "--initial-branch=main")
    _git(larger, "add", "--all")
    _git(larger, "commit", "--quiet", "--message", "A larger repository")
    inner = build("state-directory", path=larger / "packages" / "sample")
    checks["a directory of a larger repository gives the same index"] = (
        inner["status"] == "ready" and codegraph_tool.dump_index(inner["db_path"]) == rows
        and Path(inner["db_path"]).parent.name == _git(larger, "rev-parse", "HEAD:packages/sample"))

    # A commit that tries to decide what is indexed: none of it is obeyed, and the copy still reads as unchanged.
    shaped = destination / "shaped"
    shutil.copytree(SAMPLE / "project", shaped)
    (shaped / "codegraph.json").write_text('{"exclude": ["shapes/**"]}\n', encoding="utf-8")
    (shaped / ".codegraph").mkdir()
    (shaped / ".codegraph" / "codegraph.db").write_bytes(b"an index of some other version")
    (shaped / ".codegraph" / ".gitignore").write_text("!*\n", encoding="utf-8")
    (shaped / "node_modules").mkdir()
    (shaped / "node_modules" / "outside").symlink_to(SAMPLE / "index.jsonl")
    (shaped / "notes.txt").write_bytes(b"committed with\r\nthese line ends\r\n")
    _git(shaped, "init", "--quiet", "--initial-branch=main")
    _git(shaped, "add", "--all", "--force")
    _git(shaped, "commit", "--quiet", "--message", "The sample project with the tool's own files")
    (shaped / ".gitattributes").write_text("*.txt text\n*.yaml filter=missing\n", encoding="utf-8")
    _git(shaped, "add", ".gitattributes")
    _git(shaped, "commit", "--quiet", "--message", "Attributes that came after the files")
    obeyed = build("state-shaped", path=shaped)
    result["builds"]["state-shaped"]["warnings"] = obeyed.get("warnings")
    checks["the commit's own configuration, index, links and attributes are not obeyed"] = (
        obeyed["status"] == "ready" and codegraph_tool.dump_index(obeyed["db_path"]) == rows
        and json.loads(Path(obeyed["receipt_path"]).read_text(encoding="utf-8"))["not_copied"] == [
            ".codegraph/.gitignore", ".codegraph/codegraph.db", "codegraph.json", "node_modules/outside"])

    checks["the repository is untouched"] = (_listing(repository) == before
                                             and not (repository / ".codegraph").exists()
                                             and _git(repository, "status", "--porcelain") == "")
    home_after = _home()
    if "names" in home_before and ".cache" not in home_before["names"]:  # the tools directory may be new
        home_after["names"] = [name for name in home_after["names"] if name != ".cache"]
    checks["the home directory is untouched"] = home_after == home_before

    state = destination / "state-first"
    (repository / "tests" / "test_added.py").write_text("def test_added():\n    assert True\n", encoding="utf-8")
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "--message", "Add a test")
    found = codegraph_tool.stored_index(state, _binding(repository))
    checks["a commit of tests alone keeps the index current"] = (found is not None
                                                                 and found["db_path"] == first["db_path"])
    (repository / "shapes" / "units.py").write_text("def to_metres(value):\n    return value / 1000\n",
                                                    encoding="utf-8")
    _git(repository, "commit", "--quiet", "--all", "--message", "Change a source file")
    checks["a changed source file makes the index stale"] = (
        codegraph_tool.stored_index(state, _binding(repository)) is None
        and not codegraph_tool.index_current(receipt, _binding(repository)))
    rebuilt = build("state-first")
    changed = None
    if rebuilt["status"] == "ready":
        connection = codegraph_tool.open_index(rebuilt["db_path"])
        try:
            changed = connection.execute("SELECT content_hash FROM files WHERE path = 'shapes/units.py'").fetchone()
        finally:
            connection.close()
    checks["the index of the new commit holds the new bytes"] = (
        rebuilt.get("reused") is False
        and changed == (hashlib.sha256((repository / "shapes" / "units.py").read_bytes()).hexdigest(),))
    return finish()


if __name__ == "__main__":
    sys.exit(main())
