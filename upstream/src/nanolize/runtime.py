# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run each nanolize session from one fixed copy of the package.

Long-lived services (the MCP server, run pages, review services and job workers)
import modules lazily and read page assets and prompts from disk. Run from a live
checkout, a later edit would change a run halfway through. ``pin`` copies the package
once per content digest and re-executes the command from that copy, so a session and
every process it spawns use one version, and runs of different versions never mix.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from . import __version__

PACKAGE = Path(__file__).resolve().parent
PINNED = "NANOLIZE_RUNTIME"
KEEP_SECONDS = 30 * 86400  # unused copies are removed after this long


@lru_cache(maxsize=1)
def identity():
    """The running package's version and content digest; jobs record it to stay on it."""
    digest = hashlib.sha256()
    for path in sorted(item for item in PACKAGE.rglob("*") if item.is_file() and "__pycache__" not in item.parts):
        digest.update(path.relative_to(PACKAGE).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return {"version": __version__, "digest": digest.hexdigest()}


def target():
    """Where ``pin`` keeps the copy of this code."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "nanolize" / "runtime"
    return cache / f"{__version__}-{identity()['digest'][:16]}"


def pin(argv):
    """Re-execute ``python -m nanolize <argv>`` from the copy matching this code, unless already there.

    Already there: the copy the environment names is the one this code runs from. Both are compared
    as resolved paths. PACKAGE is resolved, and the copy is named through the cache directory as it
    is spelled, which may be a symbolic link (a home directory whose ``.cache`` points to another
    filesystem): compared as written the two never matched there, and the command re-executed
    itself without end."""
    pinned = os.environ.get(PINNED)
    if pinned and Path(pinned).resolve() == PACKAGE.parent:
        return
    copy = target()
    cache = copy.parent
    if not (copy / "nanolize").is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        staging = cache / f".staging-{uuid.uuid4().hex}"
        shutil.copytree(PACKAGE, staging / "nanolize", ignore=shutil.ignore_patterns("__pycache__"))
        try:
            os.rename(staging, copy)
        except OSError:  # another session pinned the same code first
            shutil.rmtree(staging, ignore_errors=True)
    os.utime(copy)
    for old in cache.glob("*-*"):
        if old != copy and not old.name.startswith(".") and time.time() - old.stat().st_mtime > KEEP_SECONDS:
            shutil.rmtree(old, ignore_errors=True)
    environment = {**os.environ, PINNED: str(copy),
                   "PYTHONPATH": os.pathsep.join(filter(None, [str(copy), os.environ.get("PYTHONPATH")]))}
    os.execve(sys.executable, [sys.executable, "-m", "nanolize", *argv], environment)
