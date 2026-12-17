# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The account's Antigravity CLI login, for an isolated session of the agy adapters.

Antigravity CLI keeps a user OAuth login in one file under ``~/.gemini/antigravity-cli/``
(LOGIN): a JSON envelope containing a ``token`` object with ``access_token``,
``refresh_token`` and ``expiry``. A runner session must not hold ``refresh_token`` or write
into the account's own ``~/.gemini/`` directory.

Each session therefore runs with its own temporary home directory and receives a copy of the
login file with refresh keys stripped (handed). While the session runs, ``Keeper`` watches the
account's real token file and updates the session copy whenever the real token changes; when
the access token is close to expiry (due), ``renew`` asks the account's own ``agy`` binary
(outside any sandbox, under a lock) to run a minimal call so ``agy`` renews its own token
safely.

The copy is written through directory file descriptors opened with ``O_NOFOLLOW`` (place), so
a session cannot redirect writes via symlinks inside its own home directory.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .. import records

CONFIG_TOP = ".gemini"
CONFIG_SUB = "antigravity-cli"
LOGIN = "antigravity-oauth-token"
GIVEN = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
DUE = 295      # seconds before access token expiry to trigger renewal (strictly inside agy's 300s early-expiry window)
CLIFF = 310    # pre-startup window just above DUE where agy's ~2-3s startup could cross the 300s refresh threshold
LOOK = 10      # seconds between checks while a session runs
PAUSE = 60     # seconds before retrying a failed renewal
ASKED = 3      # renewal attempts per session before giving up
RENEWAL = 120  # seconds to wait for account agy CLI to renew
CALL = [
    "-p", "Reply with the single word: ok",
    "--model", "gemini-4-hydrogen-low",
    "--disable-slash-commands",
    "--output-format", "json",
    "--print-timeout", "60s",
]
_FRACTIONAL = re.compile(r"\.(\d{6})\d+")


def read(path):
    """The account's OAuth envelope at ``path``, or None if missing, invalid, or without access_token."""
    found = records.read_object(path, None)
    if not isinstance(found, dict):
        return None
    token = found.get("token")
    if isinstance(token, dict) and isinstance(token.get("access_token"), str) and token["access_token"]:
        return found
    return None


def handed(envelope):
    """The text of a session's copy: the envelope without refresh token fields."""
    token = envelope.get("token") if isinstance(envelope.get("token"), dict) else {}
    stripped = {name: value for name, value in token.items() if "refresh" not in name.lower()}
    return json.dumps({**envelope, "token": stripped})


def stamp(path):
    """State fingerprint of ``path``; None if absent."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_ino, status.st_mtime_ns, status.st_size


def _open_subdir(parent_fd, name):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for _ in range(3):
        try:
            found = os.open(name, flags, dir_fd=parent_fd)
        except FileNotFoundError:
            with contextlib.suppress(FileExistsError):
                os.mkdir(name, 0o700, dir_fd=parent_fd)
            continue
        except OSError as error:
            if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                raise
            os.unlink(name, dir_fd=parent_fd)
            continue
        os.fchmod(found, 0o700)
        return found
    raise OSError(errno.ELOOP, "A session keeps replacing its Antigravity config directory", name)


def place(home):
    """Open descriptor of ``<home>/.gemini/antigravity-cli`` without following symlinks."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    top = os.open(home, flags)
    try:
        mid = _open_subdir(top, CONFIG_TOP)
        try:
            return _open_subdir(mid, CONFIG_SUB)
        finally:
            os.close(mid)
    finally:
        os.close(top)


def written(home):
    """State fingerprint of the session's token copy (without following symlinks); None if absent."""
    try:
        directory = place(home)
    except OSError:
        return None
    try:
        status = os.stat(LOGIN, dir_fd=directory, follow_symlinks=False)
    except OSError:
        return None
    finally:
        os.close(directory)
    return status.st_ino, status.st_mtime_ns, status.st_size, status.st_mode


def write(home, text):
    """Atomically write ``text`` as the session's token copy through descriptor-safe directories."""
    directory = place(home)
    name = ".login-" + secrets.token_hex(8)
    try:
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(text)
            try:
                os.replace(name, LOGIN, src_dir_fd=directory, dst_dir_fd=directory)
            except (IsADirectoryError, NotADirectoryError, PermissionError):
                shutil.rmtree(LOGIN, ignore_errors=True, dir_fd=directory)
                os.replace(name, LOGIN, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(name, dir_fd=directory)
            raise
    finally:
        os.close(directory)


def _expiry_epoch(token):
    """Parse ``token['expiry']`` (RFC3339 / ISO-8601, including nanoseconds) to epoch seconds."""
    raw = token.get("expiry")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) / 1000.0 if raw > 1e12 else float(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = _FRACTIONAL.sub(r".\1", raw.strip())
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def remaining(envelope, now=None):
    """Seconds until ``envelope``'s access token expires, or None if unavailable."""
    if not isinstance(envelope, dict):
        return None
    token = envelope.get("token")
    if not isinstance(token, dict):
        return None
    ends = _expiry_epoch(token)
    if ends is None:
        return None
    return ends - (time.time() if now is None else now)


def due(envelope, now=None):
    """Whether ``envelope`` has a refresh token and its access token ends within DUE seconds."""
    if not isinstance(envelope, dict):
        return False
    token = envelope.get("token")
    if not isinstance(token, dict):
        return False
    refresh = token.get("refresh_token")
    if not isinstance(refresh, str) or not refresh:
        return False
    left = remaining(envelope, now=now)
    return left is not None and left <= DUE


def renew(account, program, directory, environment, stop=None):
    """Ask the account's own ``agy`` binary to refresh ``account`` outside any sandbox."""
    import fcntl

    stop = threading.Event() if stop is None else stop
    until = time.monotonic() + RENEWAL
    directory = Path(directory)
    directory.mkdir(mode=0o700, exist_ok=True)
    with open(directory / "lock", "ab") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if stop.wait(0.5) or time.monotonic() > until:
                    return not due(read(account))
        if not due(read(account)):
            return True
        try:
            process = subprocess.Popen(
                [program, *CALL], cwd=directory, env=environment,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True,
            )
        except OSError:
            return False
        while process.poll() is None and time.monotonic() <= until and not stop.wait(0.2):
            pass
        return not due(read(account))


class Keeper:
    """Keeps a session's stripped copy of the account's Antigravity OAuth token up to date."""

    def __init__(self, account, home, program, directory, environment):
        self.account, self.home, self.program = Path(account), Path(home), program
        self.copy = self.home / CONFIG_TOP / CONFIG_SUB / LOGIN
        self.directory, self.environment = Path(directory), environment
        self.seen, self.mine, self.asked, self.failed, self.said = None, None, None, 0, False
        self.done, self.thread = threading.Event(), None
        self.renews = not any(environment.get(name) for name in GIVEN)

    def hand(self):
        """Write initial stripped token copy; return False if no account token file exists."""
        envelope = read(self.account)
        if envelope is None:
            return False
        token = envelope.get("token") if isinstance(envelope.get("token"), dict) else {}
        left = remaining(envelope)
        if (self.renews and isinstance(token.get("refresh_token"), str) and token["refresh_token"]
                and left is not None and DUE < left <= CLIFF):
            # Avoid starting a sandboxed session seconds above agy's 300s early-expiry threshold,
            # where CLI startup latency would trigger an interactive OAuth prompt instead of renewing.
            self.done.wait(min(left - DUE + 0.5, CLIFF - DUE + 1.0))
        self._look()
        return True

    def watch(self):
        self.done.clear()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def end(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join(5)
            self.thread = None

    def _watch(self):
        while not self.done.wait(LOOK):
            try:
                self._look()
            except Exception:
                pass

    def _look(self):
        self._copy()
        envelope = read(self.account)
        if (self.renews and self.failed < ASKED and due(envelope)
                and (self.asked is None or time.monotonic() - self.asked >= PAUSE)):
            self.asked = time.monotonic()
            renewed = renew(self.account, self.program, self.directory, self.environment, self.done)
            self._copy()
            self.failed = 0 if renewed else self.failed + 1
            if not renewed and not self.said and not self.done.is_set():
                self.said = True
                sys.stderr.write(
                    "nanolize: the Antigravity CLI login of this account is about to expire and "
                    "could not be renewed; sessions fail once it has expired. Log in again with `agy`.\n"
                )

    def _copy(self):
        now, envelope = stamp(self.account), read(self.account)
        if envelope is not None and (now != self.seen or self.mine is None or written(self.home) != self.mine):
            write(self.home, handed(envelope))
            self.seen, self.mine = now, written(self.home)
