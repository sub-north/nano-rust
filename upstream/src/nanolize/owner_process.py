# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What tells a process that an owner started it through one of nanolize's commands.

Some inputs of a job belong to the account that runs it, not to the repository or the job's
settings: the model and the reasoning level of the owner's Codex configuration, which the
built-in runner takes where a job names none (effort_runner.owner_defaults). Code must read such
a file only on the owner's behalf. A process that merely uses nanolize as a library has no owner
to speak for, and above all a test process has none: a test that builds the built-in runner must
build the same command on a machine whose account has a Codex configuration as on one that has
none, without every test having to hide the account's file.

So the owner's commands say it, once, where the process starts: the command line when it is a
process's entry (cli.main without an argv of its caller's) and the MCP server mark their
environment with CODEX_DEFAULTS=account (begin), and a job's worker inherits the mark
(execution.SYSTEM_ENV carries it). Without the mark no model and no reasoning level is taken
from the account's Codex configuration (allowed): effort_runner.owner_defaults is the one place
that reads them, for the built-in runner and for the settings a task-effort study freezes
(effort_schema.study_settings), and it asks here first. An owner who wants Codex's own stock
model for these sessions sets the variable to anything else before starting nanolize; begin
leaves a value that is already there.

The mark is about these two settings and nothing else of that file. Taking out the trust entries
Codex wrote into it for a job's folders (codex_trust) brings nothing of the account into a job,
and is done wherever such folders are deleted.
"""
from __future__ import annotations

import os

CODEX_DEFAULTS = "NANOLIZE_CODEX_DEFAULTS"  # in the environment: "account" where the owner's Codex defaults are read
ACCOUNT = "account"


def begin():
    """Mark this process, and the ones it starts, as an owner's: called where a command of nanolize
    is the entry of its process. A value the owner set beforehand stays."""
    os.environ.setdefault(CODEX_DEFAULTS, ACCOUNT)


def allowed():
    """Whether this process may read the owner's Codex defaults: it carries the mark (begin)."""
    return os.environ.get(CODEX_DEFAULTS) == ACCOUNT
