# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit CLI controls for the default verification repair policy."""
from __future__ import annotations

from pathlib import Path

from .records import loads_strict
from .verification import is_argv


def add_repair_arguments(parser):
    parser.add_argument("--no-repair", action="store_true",
                        help="Record evidence only; do not invoke the default repair agent")
    parser.add_argument("--repair-runner", help="Owner-supplied JSON argv list for the repair agent; default: Codex exec")
    parser.add_argument("--repair-state-root", help="Private repair state directory outside the candidate repository")
    parser.add_argument("--max-attempts", type=int, default=None,
                        help="Optional repair attempt cap; default has no count cap")
    parser.add_argument("--job-timeout", type=float, default=7200, help="Total repair deadline in seconds")
    parser.add_argument("--runner-timeout", type=float, default=3600, help="Per-agent repair timeout in seconds")


def read_argv(path, option):
    """An owner's runner argv file, checked before anything runs; None when no file is given.

    The core checks the argv again only when it uses it: repair runs after verification, and
    only after a failure, so an unusable file would otherwise go unnoticed until then.
    """
    if not path:
        return None
    argv = loads_strict(Path(path).read_bytes())
    if not is_argv(argv):
        raise ValueError(option + " must contain one nonempty JSON argv list")
    return argv


def repair_options(args):
    return {"auto_repair": not args.no_repair, "runner_argv": read_argv(args.repair_runner, "--repair-runner"),
            "repair_state_root": args.repair_state_root, "max_attempts": args.max_attempts,
            "job_timeout": args.job_timeout, "runner_timeout": args.runner_timeout}
