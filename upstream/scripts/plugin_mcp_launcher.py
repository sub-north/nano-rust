#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start the plugin's matching installed runtime without installing packages."""

from __future__ import annotations

import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

EXPECTED_VERSION = "1.0"
DISTRIBUTION = "nanolize"


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        installed = version(DISTRIBUTION)
    except PackageNotFoundError:
        installed = None
    if installed != EXPECTED_VERSION:
        # The interpreter the client starts ("python3") is often not the environment nanolize was installed
        # in. Its command on PATH then names that environment; the command checks its own version.
        command = shutil.which(DISTRIBUTION)
        if command:
            os.execv(command, [command, "plugin-serve", "--expected-version", EXPECTED_VERSION])
            return 0
        problem = "not installed" if installed is None else f"version {installed} is installed"
        sys.stderr.write(
            f"nanolize plugin requires {DISTRIBUTION}=={EXPECTED_VERSION} in {sys.executable}; "
            f"{problem}, and no `{DISTRIBUTION}` command is on PATH. Install the matching runtime in an "
            f"environment of its own and put its `{DISTRIBUTION}` command on the PATH this client starts "
            f"with, or install it in this Python environment:\n"
            f"  {sys.executable} -m pip install '{root}'\n"
        )
        return 1
    try:
        # Fail locally and clearly if this installation's MCP dependency is absent.
        import mcp.server  # noqa: F401
    except ImportError:
        sys.stderr.write(
            "nanolize's MCP dependency is unavailable. Reinstall the runtime in the same "
            f"environment:\n  {sys.executable} -m pip install '{root}'\n"
        )
        return 1
    os.execv(
        sys.executable,
        [sys.executable, "-m", "nanolize", "plugin-serve", "--expected-version", EXPECTED_VERSION],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
