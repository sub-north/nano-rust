# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private JSON records and canonical digests, shared by every module.

Records are written atomically (a temporary file, fsync, rename), so a reader never sees a
partial file. Untrusted JSON (agent input, browser requests, published views) goes through
``loads_strict``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

MAX_RECORD_BYTES = 32 * 1024 * 1024
# The bound a comparison of a candidate with the original is read with. Such a record holds every check's
# result twice (the original's and the candidate's, each with the output it captured and the cases its report
# named) beside the plan and the scope evidence, and a job reads it from its ledger without a bound: it is
# evidence the job has paid for. The comparisons of real jobs were 4 to 34 MB (98 to 268 checks), and one over
# MAX_RECORD_BYTES was written and could then be read by nothing that shows the job. So what reads a comparison
# (the run page, the status tool, the trajectory, a fixed job's decision) names this bound, eight times the
# general one. It is a bound still, because a reader parses the record whole: 109 MiB took 3 seconds and
# 320 MiB of memory. A job holds a comparison to it where it saves one (verification.keep_comparison_readable),
# and one that is larger all the same is said to be too large (RecordTooLarge) where a job is shown.
MAX_COMPARISON_BYTES = 256 * 1024 * 1024


class RecordTooLarge(ValueError):
    """A record that is larger than the bound it was read with (read_json): ``size`` bytes, where at
    most ``limit`` are read.

    Nothing was read of the file, which may be whole and well formed. A reader that can go on without
    the record (a page that shows a job, a trajectory) says that it is too large to read and keeps
    everything else. A link is never this error: that refusal is for safety, and stays a failure."""

    def __init__(self, message, size, limit):
        super().__init__(message)
        self.size, self.limit = size, limit


def canonical(value) -> str:
    """The one JSON form every digest uses: sorted keys, compact, UTF-8, no NaN."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def redirected(path) -> bool:
    """Whether ``path`` or one of its parents is a symbolic link, apart from root-owned links
    directly under the filesystem root (macOS /var, /tmp and /etc -> /private/...). Only links a
    target repository or user can place redirect reads and writes; system aliases are no threat."""
    path = Path(path)
    return any(part.is_symlink() and not (part.parent == Path(part.anchor) and part.lstat().st_uid == 0)
               for part in [path, *path.parents])


def write_bytes(path, data: bytes, temporary_dir=None) -> None:
    """Atomically replace ``path``; ``temporary_dir`` keeps partial files out of watched trees."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=temporary_dir or path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def write_json(path, value, *, indent: int | None = 2) -> None:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)
    write_bytes(path, (text + "\n").encode("utf-8"))


def loads_strict(data):
    """Parse untrusted JSON: duplicate keys and non-finite numbers are refused, not resolved."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON object key in untrusted input: " + str(key)[:100])
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("Non-finite JSON number in untrusted input: " + value)

    try:
        return json.loads(data, object_pairs_hook=unique, parse_constant=nonfinite)
    except (UnicodeError, RecursionError, json.JSONDecodeError) as error:
        raise ValueError("Invalid untrusted JSON") from error


def read_json(path, *, limit: int = MAX_RECORD_BYTES, error: type[Exception] = ValueError) -> dict:
    """A JSON object from a regular file of at most ``limit`` bytes; anything else raises ``error``.

    A link is refused whatever it leads to, and the message says that it is one. A larger file is
    refused with another message, and as RecordTooLarge where that is an ``error`` (as it is for the
    default, ValueError), so that a reader can tell a record it may do without from one it must not
    trust."""
    path = Path(path)
    if path.is_symlink():
        raise error(path.name + " is a link")
    size = path.stat().st_size
    if size > limit:
        message = path.name + " exceeds its size bound (" + str(size) + " bytes; at most " + str(limit) + " are read)"
        raise RecordTooLarge(message, size, limit) if issubclass(RecordTooLarge, error) else error(message)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise error(path.name + " is not valid JSON") from exc
    if not isinstance(value, dict):
        raise error(path.name + " must hold a JSON object")
    return value


def read_object(path, default):
    """The JSON object in the UTF-8 file at ``path``; ``default`` where it cannot be read, is no JSON or no object."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default
    return value if isinstance(value, dict) else default


def file_sha256(path) -> str:
    """The SHA-256, in hexadecimal, of the file at ``path``, read in pieces; what opening it raises leaves."""
    found = hashlib.sha256()
    with open(path, "rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            found.update(piece)
    return found.hexdigest()
