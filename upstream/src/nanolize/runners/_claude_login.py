# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The account's Claude login, for a sandboxed session of the adapters.

Claude Code keeps a subscription login in one file of its own directory (LOGIN): an access token
that the service takes for some hours, and a second token with which the command line gets the
next pair. Every renewal replaces both, so whoever renews must hand the new pair to everyone
else, or the others are left with a token the service no longer takes and the account is logged
out. The account's command lines do that through the file and a lock beside it, in that
directory. A sandboxed session does not see the directory (confinement.kept_back), and one file
of it mounted alone would share neither the lock nor a file that another process replaces.

So a session never holds the second token. It gets a copy of the login with the access token
alone (handed) in its own home directory, the adapter keeps that copy like the account's file
for as long as the session runs (Keeper), and when the access token is about to end the adapter
has the account's own command line renew it, outside the sandbox, the way that command line
does it for itself (renew). Code that a session runs can then read at most a token that ends
within hours, and nothing a session does can leave the account without its login.

The copy lies in the session's home directory, which the session writes. So the adapter writes
it only through the real directory there (place), never through a name: a link that a session
put in place of its ``.claude`` would lead the adapter's write to wherever it points, the
account's own Claude Code directory for one, and the copy would replace the account's login.

An account that pays by API key has it in the environment, which a session gets, or, after a
Console login, in the file KEYS (key).
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
import time

from .. import records

LOGIN = ".credentials.json"  # in Claude Code's own directory: the account's login, where it is kept in a file
CONFIG = ".claude"           # in a session's home directory: Claude Code's own directory of the session
SECTION = "claudeAiOauth"    # in that file: the subscription login
KEYS = ".claude.json"        # in Claude Code's own directory when one is named, else in the home directory
GIVEN = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN")  # a login in the environment
DUE = 290      # seconds before an access token ends from which the command line renews it (it does from 300)
LOOK = 10      # seconds between two looks at the account's file while a session runs
PAUSE = 60     # seconds before a renewal that did not happen is asked for again
ASKED = 3      # times a renewal is asked for in one call before the adapter leaves it: each is a request
RENEWAL = 120  # seconds an adapter waits for the account's command line to renew the login
# The cheapest call there is: the command line renews a login that is due before it sends anything.
CALL = ["-p", "--model", "haiku", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
        "--no-session-persistence", "--tools", ""]
WORDS = b"Reply with the single word: ok"


def read(path):
    """The account's subscription login in the file ``path``, or None: no such file, not readable
    right now (it is being written), or no access token in it."""
    login = records.read_object(path, {}).get(SECTION)
    return login if isinstance(login, dict) and isinstance(login.get("accessToken"), str) and login["accessToken"] else None


def handed(login):
    """The text of a session's copy: the login without anything to renew it with, and nothing else
    the account's file holds (other services' logins)."""
    return json.dumps({SECTION: {name: value for name, value in login.items() if "refresh" not in name.lower()}})


def stamp(path):
    """What tells one state of the file ``path`` from the next; None without the file."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    return status.st_ino, status.st_mtime_ns, status.st_size


def place(home):
    """An open descriptor of the session's own Claude Code directory in its home directory
    ``home`` (a directory of the adapter's own, which no session can replace): the real directory
    there, the adapter's to write. It is made when it is missing, and what a session put in its
    place (a link, a file) is removed first. The caller closes it."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    top = os.open(home, flags)
    try:
        for _ in range(3):
            try:
                found = os.open(CONFIG, flags, dir_fd=top)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(CONFIG, 0o700, dir_fd=top)
                continue
            except OSError as error:
                if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                    raise
                os.unlink(CONFIG, dir_fd=top)  # the link or the file itself, not what it names
                continue
            os.fchmod(found, 0o700)  # a session that took its own right to write there does not take the adapter's
            return found
        raise OSError(errno.ELOOP, "A session keeps replacing its Claude Code directory", str(Path(home) / CONFIG))
    finally:
        os.close(top)


def written(home):
    """What tells one state of a session's copy from the next (the copy itself, not what a link in
    its place names); None without it."""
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
    """``text`` as the session's copy of the login in the home directory ``home``, whole or not at
    all (a session reads the file while it runs), and private. Written through the directory
    itself (place), so whatever a session left at the copy's name is replaced, never followed."""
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
                shutil.rmtree(LOGIN, ignore_errors=True, dir_fd=directory)  # a directory where the file belongs
                os.replace(name, LOGIN, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(name, dir_fd=directory)
            raise
    finally:
        os.close(directory)


def due(login, now=None):
    """Whether the command line would renew ``login`` now: it can (the second token is there) and
    the access token ends within DUE seconds, or has ended."""
    if not login or not isinstance(login.get("refreshToken"), str) or not login["refreshToken"]:
        return False
    ends = login.get("expiresAt")
    if isinstance(ends, bool) or not isinstance(ends, (int, float)):
        return False
    return ends / 1000 - (time.time() if now is None else now) <= DUE


def key(environment=None):
    """The API key a Console login left in the account's file KEYS, or None."""
    environment = os.environ if environment is None else environment
    named = environment.get("CLAUDE_CONFIG_DIR")
    value = records.read_object(Path(named) / KEYS if named else Path.home() / KEYS, {}).get("primaryApiKey")
    return value if isinstance(value, str) and value else None


def renew(account, program, directory, environment, stop=None):
    """Have the account's own command line ``program`` renew the login in the file ``account``, and
    say whether the login is no longer due.

    The command line is started outside every sandbox, as the account, in the empty ``directory``
    and with no setting source, and asked one word of the smallest model: before it sends that, it
    renews a login that is due, under its own lock and into its own file, as it does in every
    session of the account. One adapter of the account asks at a time (a lock file in
    ``directory``), and not when another got the login renewed meanwhile. The command line is
    never ended from here: one that is ended between getting the new pair and writing it would
    lose it. ``stop`` (an event) ends the waiting, not the command line."""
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
            process = subprocess.Popen([program, *CALL], cwd=directory, env=environment, stdin=subprocess.PIPE,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            return False
        with contextlib.suppress(OSError):
            process.stdin.write(WORDS)
        with contextlib.suppress(OSError):
            process.stdin.close()
        while process.poll() is None and time.monotonic() <= until and not stop.wait(0.2):
            pass
        return not due(read(account))


class Keeper:
    """Keeps a session's copy of the account's login for as long as the session runs.

    ``account`` is the account's file, ``home`` the session's home directory on disk (the copy is
    ``.claude/.credentials.json`` in it), ``program`` the command line, ``directory`` where a
    renewal is asked for (renew) and ``environment`` the adapter's own, for the account's
    command line."""

    def __init__(self, account, home, program, directory, environment):
        self.account, self.home, self.program = Path(account), Path(home), program
        self.copy = self.home / CONFIG / LOGIN  # for a reader; the adapter writes it through its directory (write)
        self.directory, self.environment = Path(directory), environment
        self.seen, self.mine, self.asked, self.failed, self.said = None, None, None, 0, False
        self.done, self.thread = threading.Event(), None
        # An account that also has a login in its environment: the command line uses that one, in a session
        # as outside, and would renew nothing however often it is asked.
        self.renews = not any(environment.get(name) for name in GIVEN)

    def hand(self):
        """Before a session starts: its copy of the login, renewed first when it is due. False for
        an account that keeps no login in a file (a session then has what the environment holds)."""
        if read(self.account) is None:
            return False
        self._look()
        return True

    def watch(self):
        """While a session runs: look at the account's file every LOOK seconds."""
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
            except Exception:  # the file system said no this time; the next look tries again
                pass

    def _look(self):
        self._copy()
        login = read(self.account)
        if (self.renews and self.failed < ASKED and due(login)
                and (self.asked is None or time.monotonic() - self.asked >= PAUSE)):
            self.asked = time.monotonic()
            renewed = renew(self.account, self.program, self.directory, self.environment, self.done)
            self._copy()
            self.failed = 0 if renewed else self.failed + 1
            if not renewed and not self.said and not self.done.is_set():
                self.said = True
                sys.stderr.write("nanolize: the Claude login of this account is about to end and its command line did "
                                 "not renew it; sessions fail once it has ended. Log in again (claude, then /login).\n")

    def _copy(self):
        now, login = stamp(self.account), read(self.account)
        # Again when the account's file changed, and when the copy is no longer the file the adapter wrote
        # (a session removed it, or put something else there).
        if login is not None and (now != self.seen or self.mine is None or written(self.home) != self.mine):
            write(self.home, handed(login))
            self.seen, self.mine = now, written(self.home)
