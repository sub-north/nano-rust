# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command a check runs for designed files of a compiled language (nanolize.compiled.main).

    <python> -I <this file> run --language cpp --kind test --shell <json> --report <path> [options] -- <files>

nanolize.compiled.command gives that argv: this file by its path, with the interpreter's isolated mode. The
package is then found from where this file lies, never from the working directory, which is the tree a
candidate wrote. ``python -m nanolize.compiled`` is the same command for a person at a terminal.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nanolize import compiled  # noqa: E402

if __name__ == "__main__":
    sys.exit(compiled.main(sys.argv[1:]))
