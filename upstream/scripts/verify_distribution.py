#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accept an existing wheel and plugin ZIP; never rebuild or publish either."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MAX_PLUGIN_BYTES = 32 * 1024 * 1024


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_plugin(archive_path, destination):
    """Reject traversal, links and ambiguous entries before unpacking a plugin."""
    destination = Path(destination)
    with zipfile.ZipFile(archive_path) as archive:
        names, canonical_names = set(), set()
        if (len(archive.infolist()) > 2000
                or sum(item.file_size for item in archive.infolist()) > MAX_PLUGIN_BYTES):
            raise ValueError("Plugin exceeds the unpacked size limit")
        for item in archive.infolist():
            name = item.filename
            path = PurePosixPath(name)
            canonical = path.as_posix()
            mode = item.external_attr >> 16
            if (not name or canonical in canonical_names or "\\" in name or "\x00" in name
                    or path.is_absolute() or ".." in path.parts
                    or any(":" in part for part in path.parts)
                    or canonical != name.rstrip("/")
                    or stat.S_ISLNK(mode)):
                raise ValueError("Plugin contains an unsafe or duplicate archive path")
            names.add(name)
            canonical_names.add(canonical)
        required = {".antigravity-plugin/plugin.json", "mcp_config.json",
                    "package.json", ".pi/extensions/nanolize.ts",
                    ".codex-plugin/plugin.json", ".codex-plugin/mcp.json",
                    ".claude-plugin/plugin.json", "skills/simplify-code/SKILL.md",
                    "scripts/plugin_mcp_launcher.py", "LICENSE"}
        if not required <= names:
            raise ValueError("Plugin archive is missing required metadata, skills or launcher")
        if archive.testzip() is not None:
            raise ValueError("Plugin archive CRC validation failed")
        archive.extractall(destination)
    return names


def clean_environment(python):
    environment = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONUSERBASE"):
        environment.pop(key, None)
    environment.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                       VIRTUAL_ENV=str(Path(python).parent.parent),
                       PATH=str(Path(python).parent) + os.pathsep + environment.get("PATH", ""))
    return environment


def verify(wheel, plugin, receipt_path):
    wheel, plugin, receipt_path = Path(wheel).resolve(), Path(plugin).resolve(), Path(receipt_path)
    for path in (wheel, plugin):
        if not path.is_file():
            raise ValueError("Both existing artifact files are required")
    artifacts = {"wheel": {"file": wheel.name, "sha256": digest(wheel), "bytes": wheel.stat().st_size},
                 "plugin": {"file": plugin.name, "sha256": digest(plugin), "bytes": plugin.stat().st_size}}
    receipt = {"schema_version": 1, "operation": "distribution_acceptance", "status": "failed",
               "created_at": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts,
               "limitations": ["Synthetic acceptance, not full behavioral equivalence.",
                               "No PyPI publication or repository nano task is performed.",
                               "Dependency installation may require the configured package index."]}
    try:
        with tempfile.TemporaryDirectory(prefix="nanolize-distribution-") as temporary:
            base = Path(temporary)
            unpacked, environment_dir, work = base / "plugin", base / "venv", base / "unrelated-cwd"
            unpacked.mkdir()
            work.mkdir()
            extract_plugin(plugin, unpacked)
            subprocess.run([sys.executable, "-m", "venv", str(environment_dir)], check=True,
                           cwd=work, timeout=180)
            python = environment_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            environment = clean_environment(python)
            subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                            "--no-input", str(wheel)], check=True, cwd=work, env=environment,
                           timeout=600)
            result = subprocess.run(
                [str(python), str(ROOT / "scripts/distribution_probe.py"),
                 "--plugin-root", str(unpacked), "--output", str(base / "probe.json")],
                cwd=work, env=environment, capture_output=True, text=True, timeout=240)
            if result.returncode:
                # Own synthetic fixture only; do not retain pip/host environment output in receipts.
                sys.stderr.write(result.stderr[-12000:])
                raise RuntimeError("Installed artifact protocol/fixture acceptance failed")
            receipt["acceptance"] = json.loads((base / "probe.json").read_text())
        for name, path in (("wheel", wheel), ("plugin", plugin)):
            if digest(path) != artifacts[name]["sha256"]:
                raise ValueError("An artifact changed during acceptance")
        receipt["status"] = "passed"
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt["failure"] = {"type": type(exc).__name__, "message": "Artifact acceptance failed; see command output."}
        raise
    finally:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    try:
        receipt = verify(args.wheel, args.plugin, args.receipt)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.stderr.write(type(exc).__name__ + ": " + str(exc) + "\n")
        return 1
    print(json.dumps({"status": receipt["status"], "artifacts": receipt["artifacts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
