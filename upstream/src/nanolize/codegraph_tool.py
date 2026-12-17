# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the pinned codegraph into nanolize's own tools directory and build a repository's
structure index with it.

codegraph is a separate program that nanolize neither ships nor imports. It reads source without
running it and writes one SQLite file: the files, the symbols with their lines, and who imports,
calls, instantiates, extends and decorates what. nanolize reads that file (open_index) and never
anything else of the tool. Two operations, and nobody types a codegraph command: not the host
agent, not the user, and no document shows one.

``prepare_codegraph`` (nanolize codegraph-prepare) makes the bundle available.

What: exactly one archive, the platform package of VERSION (PACKAGES: the npm package name and the
registry's sha512 ``integrity`` for each platform nanolize knows). The package is self-contained:
its ``bin/codegraph`` starts its own ``node``. The npm launcher package, npm and a Node.js of the
machine play no part, and a ``codegraph`` on the ``PATH`` is never used: an index differs from one
tool version to the next, and an installation of the account's own may have a daemon, hooks and
telemetry configured.

How: fetched with urllib (the proxy variables are honoured), with a short timeout on the
connection and on each read, so that a machine without a route answers in seconds (a name lookup
that hangs is the resolver's to end); sha512 is computed while the bytes arrive and compared
BEFORE anything is unpacked, so where the archive came from need not be trusted. That is why its
owner may point at a mirror (NPM_CONFIG_REGISTRY) or at a file somebody copied onto the machine
(ARCHIVE_VARIABLE, ``--archive`` of the command): both are checked against the same value, and
neither is an argument of the tool a host agent calls. The archive is unpacked
member by member: regular files and directories under ``package/`` only, no link, device, absolute
or ``..`` name, at most MAX_FILES files and MAX_UNPACKED_BYTES bytes, modes reduced to 0755 and
0644. No installer runs, and the bundle is never started here, not even for its version: what it
is is read from its ``package.json``.

Where: ``<tools>/codegraph-<VERSION>-<platform key>/`` (tools_directory), the platform in the name
so that a home directory two architectures share holds both. Under one file lock, in a staging
directory beside it, the receipt (RECEIPT) written last and the directory renamed into place: a
directory at the final name without a ready receipt is an attempt that did not finish and is
replaced, and a staging directory a killed call left is removed by the next one. A call whose
client gave up goes on in the server; the next call waits for the lock and finds the result. A
tools directory inside a Git checkout or inside a directory every sandbox hides (an agent's
configuration directory, confinement.kept_back) is refused, and so is a tools directory or a
bundle directory that is not the account's own or that its group or others can write: what is
started later is whatever lies there (a reused bundle is known by its receipt and four files; the
receipt's ``tree_sha256`` is a record for diagnosis that nothing compares). Each use touches the
directory; other versions, and the Graphify environments of earlier releases, that nobody used
for KEEP_SECONDS are removed. The lock is this module's own (LOCK). The one of the earlier
releases (EARLIER_LOCK) is taken for nothing but the removal of one of their environments, so
that a release that still uses Graphify can run beside this one.

``build_code_index`` (nanolize code-index) builds the index of one checkout in one call.

The checkout is bound as a manifest's source is (understanding._clean_source, _binding): its files
that are no tests are the commit's, byte for byte. The index is built from the COMMIT, in a copy
on local disk (the tool fails on a network filesystem, and it writes beside the files it reads): a
shared clone without checkout, set to the commit, into which the commit's files are written as
blobs, so no filter, hook or template of the account runs and the copy is a Git checkout at the
same commit (a tree without ``.git`` is never indexed: the tool then walks it by rules of its own
and indexes fewer files). The copy lies in a scratch directory inside a directory of the account
that no other account can list. A tool that cannot lock its database there (a file system that is
no local disk's, whatever it is called) is started once more on the next directory. The tool runs
through the verifier's process runner, so the check
sandbox applies where the machine has a usable one (no network, the machine read-only, the
account's logins and agents' directories hidden) and the environment alone protects elsewhere;
the receipt says which. The environment is built here and nothing of the caller's reaches the
tool but the locale: ``PATH`` is /usr/bin:/bin and the directory of the git nanolize itself uses,
``HOME`` and ``TMPDIR`` lie in the scratch directory, SWITCHES turn off telemetry, the daemon and
the update check (and name the switch of the npm launcher's download, though no launcher is
installed and nothing of the bundle reads it). Every command line is one of ARGV with the copy's
path after it.

The result is accepted only when the tool's own ``status --json --strict`` and the database's
metadata agree that the index is complete, built by VERSION with EXTRACTION_VERSION, at the
copy's commit and with no changed path. The tool's indexes that call a JSON function are then
dropped (JSON_CALL says why), the write-ahead log is folded into the database and the journal
mode switched, on local disk, so the database is one complete file. That file is read once as
the question whether it can be bound reads it (_read_as_bound): one that no reader of this machine
reads is no index (``index_unreadable``), and is said where it was built. It goes to
``<state_root>/code-index/<tree id>/`` with ``receipt.json`` and ``status.json``, under a
temporary name that is renamed. That directory holds names, signatures and docstrings of the
whole original, tests included: it is private to the sessions of a job
(codex_boundary.state_paths). The scratch directory is removed whatever happened, after a look
into the tool's home directory there, which must be empty.

A bundle that cannot be installed and an index that cannot be built are results (``status:
unavailable`` with one of REASONS), never exceptions: the run goes on without the index and says
so. Only a missing authorization and a malformed argument raise.
"""

from __future__ import annotations

import base64
import contextlib
import errno
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import stat
import subprocess
import tarfile
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

from . import confinement
from .check_executor import NETWORK_FILESYSTEMS, filesystem
from .execution_backends import FileLocksUnsupported, file_lock
from .records import file_sha256 as _sha256, read_json, write_json
from .repository import JOB_DEPTH, collect_snapshot, run_git, write_commit_tree

VERSION = "1.6.4"  # the release nanolize is verified with (scripts/verify_codegraph_integration.py)
EXTRACTION_VERSION = "29"  # what an index built by VERSION says of itself
REGISTRY = "https://registry.npmjs.org"
# Platform key -> the platform package and the registry's ``integrity`` of its archive for VERSION.
PACKAGES = {
    "linux-x64": {
        "name": "@colbymchenry/codegraph-linux-x64",
        "integrity": "sha512-oY1ycOKNFZlSy23tIuJdMbyhV4KSftQf+5CxDFg+/E7Et7fHICXv1nAhuOncd+1cLSWnwaIGuzJFw10/l41UvA=="},
    "linux-arm64": {
        "name": "@colbymchenry/codegraph-linux-arm64",
        "integrity": "sha512-ltLpoFlaCSXPhBdyWlwA5XtJOvTtIBSjURK5eBoYEcIlYIBPIQVqC0O6XBuE4bCQvZLGFW5/GKoOvZelzXrLsw=="},
    "darwin-x64": {
        "name": "@colbymchenry/codegraph-darwin-x64",
        "integrity": "sha512-EqET7Pvjm+Jcpjt6m2LBXE4PFnUtM0TKtgNiDKhXIZaIrKhn0UyvvhS01jZWrIwI+snedspSAhEdCHFP8hfhoQ=="},
    "darwin-arm64": {
        "name": "@colbymchenry/codegraph-darwin-arm64",
        "integrity": "sha512-kbUVrDpMJyi3KtPZBPHskqAT5e+tOs3JoP9BYk0ZOWVnAl4GhcCZAkiLqLAk12iQf21Qwe0ju/Aflv2JIhBvaw=="},
}
SYSTEMS = {"Linux": "linux", "Darwin": "darwin"}
MACHINES = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
# Owner settings, read from the environment of the process that installs: never a tool argument.
REGISTRY_VARIABLES = ("NPM_CONFIG_REGISTRY", "npm_config_registry")  # a mirror of the registry
ARCHIVE_VARIABLE = "NANOLIZE_CODEGRAPH_ARCHIVE"  # the platform package's archive as a local file

RECEIPT, LOCK, STAGING = "nanolize-tool.json", "codegraph.lock", ".codegraph-staging-"
# The lock of the releases of nanolize that installed Graphify into the same directory (graphify-<version>):
# they take it for every use of those environments, so it is taken here for removing one, and for nothing else.
EARLIER_LOCK = "graphify.lock"
MAX_TIMEOUT = 3600
KEEP_SECONDS = 30 * 86400  # an unused version is removed after this long, as runtime.pin's copies are
CONNECT_SECONDS = 15  # for the connection and for each read of the download: no network answers in seconds
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024  # the archive of a platform is about 66 MB
MAX_FILES = 10000  # a bundle holds 1,641 files ...
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024  # ... of about 310 MB
PREPARE_NEXT_STEP = ("Go on without the structure index and say so, with this reason. Do not install or run "
                     "codegraph another way.")

# The two command lines this module can build: ARGV[name] between the bundle's command and the copy.
ARGV = {"init": ("init", "--local-only"), "status": ("status", "--json", "--strict")}
# What the tool is run with, beside PATH, HOME and TMPDIR: no telemetry, no daemon, no update check,
# plain output (CODEGRAPH_NO_DOWNLOAD is the npm launcher's switch, which the bundle does not read:
# set all the same); and no settings of the machine for the Git commands the tool starts in the copy
# (its filters and line-ending rules would make committed bytes read as changed).
SWITCHES = {"DO_NOT_TRACK": "1", "CODEGRAPH_TELEMETRY": "0", "CODEGRAPH_NO_DOWNLOAD": "1",
            "CODEGRAPH_NO_DAEMON": "1", "CODEGRAPH_NO_UPDATE_CHECK": "1", "NO_COLOR": "1",
            "GIT_CONFIG_NOSYSTEM": "1"}
LOCALE = ("LANG", "LC_ALL", "LC_CTYPE")  # all the tool inherits of its caller's environment
SYSTEM_PATH = ("/usr/bin", "/bin")
MOUNTS = "/proc/mounts"  # where the filesystem types are read; there is none on macOS, and unknown counts as usable
STORE, DATABASE, STORE_RECEIPT, STORE_STATUS = "code-index", "codegraph.db", "receipt.json", "status.json"
# The form of a store's entry, which its receipt names (``schema_version``) and which decides, with the source,
# whether a stored index is taken (index_current). 1: the database with every index the tool made. 2: without
# the tool's indexes that call a JSON function (JSON_CALL). An entry of another form, or one that does not
# name its form, is what another release of nanolize stored: this release takes it for the index of no
# source, so a build stores that tree again and what a machine could not read does not stay in its store.
ENTRY_VERSION = 2
# A call of a function of SQLite's JSON family (json_valid, json_extract and their like) in what an index is
# defined by: its expressions and its WHERE. The pinned tool makes one such index (idx_edges_synthesis_site,
# for queries of its own). A bind's reader tells SQLite not to trust a file's schema (understanding._read_index:
# the index is data), and an SQLite that does not count those functions as harmless then refuses the whole
# file for such an index, whatever is asked of it ("unsafe use of json_extract()"). That was reported from a
# machine whose SQLite is older than 3.41, and SQLite's sources say why (src/sqliteInt.h of 3.38.0, 3.39.4,
# 3.40.0, 3.40.1 and 3.41.0 were read): from 3.38.0, which made the JSON functions built-in ones, to 3.40.1
# their table sets the bit that says "innocuous" of an application's function, and in a built-in's own flags
# the same bit says "unsafe"; 3.41.0 no longer sets it. No such release was at hand to run this on (every
# SQLite here is 3.45 or later), so the reader's test makes the functions unsafe on a connection of its own
# instead. nanolize reads tables with fixed queries that no such index serves and never starts the tool on a
# stored index, so a build drops these indexes on every machine, before the database is named by its digest
# (_one_file): a store that two machines share is then read by both.
JSON_CALL = re.compile(r"\bjson\w*\s*\(", re.IGNORECASE)
# With the account's number: its directory for scratch directories (home/, tmp/, tree/). The name is the one
# a Codex session is denied (confinement.index_builds, codex_boundary.withheld): a scratch directory holds
# a copy of the whole original.
SCRATCH = confinement.INDEX_BUILDS.partition("%")[0]
# Where a scratch directory lies in the directory that is made for it there, under a name of its own: so deep
# that the JOB_DEPTH directories above it, and above the copy in it, are the account's alone (_scratch_home).
NESTED = ("scratch",) * (JOB_DEPTH - 1)
STALE_SECONDS = 86400  # a scratch directory a killed call left is removed after this long
GIT_SECONDS = 120  # one Git command of the copy
STATUS_SECONDS = 60
FREE_BYTES = 200 * 1024 * 1024  # free space a base directory needs beside twice the commit's bytes
# A commit whose files have more bytes than this is not copied: the copy takes that much of a local disk
# and the time to write it, and a snapshot's bounds do not hold what it only hashes, what it skips or
# what lies beside a directory that was asked for.
MAX_COMMIT_BYTES = 2 * 1024 ** 3
LOCKED = "database is locked"  # how the tool ends on a file system that is no local disk's
NO_START = (errno.ENOENT, errno.EACCES, errno.ENOEXEC)  # of the bundle's command: a bundle that does not start
ANSWER_REGISTRATIONS, ANSWER_FILES = 200, 50  # of the receipt's lists, what an answer repeats
REGISTRATION_KINDS = ("calls", "instantiates")
BUILD_NEXT_STEP = ("Go on without the structure index and say so, with this reason (and the log, when there is "
                   "one). Do not run codegraph yourself.")
# For a checkout that is not what its commit holds: the one answer whose cause the caller itself may have left.
SOURCE_NEXT_STEP = ("The detail says what of the checkout is not what its commit holds, by its name where that is a "
                    "file. If it is a file your own run left behind (a cache, a report of a test run), remove it and "
                    "call again. Any other file is the user's: neither remove nor commit it. Where source_reason is "
                    "source_untracked, such a file has to be cleared before the run goes on at all, with or without "
                    "an index: a job does not start with it in the checkout either (it stops when its workspace is "
                    "made), so it is committed, removed or ignored by Git first, and the call made again. For every "
                    "other source_reason, or where no file is named: " + BUILD_NEXT_STEP)
# For a checkout that no review starts on, whatever is selected (understanding.review_refusal, or a folder
# without a commit): what stops the index there stops a review of the same checkout too
# (execution.ExecutionController), so this is the one answer of the source check that does not offer to go on
# without the index. It is chosen by that, and not by the name of the source check's reason: a submodule
# that is checked out and a link that leads nowhere have reasons of their own.
INCOMPLETE_NEXT_STEP = ("The detail says what nanolize could not take of the checkout as it is (a link that leaves "
                        "the repository, leads into production source or leads nowhere, a submodule that is checked out, a file that "
                        "is gone or cannot be read, more files or bytes than a snapshot holds, a folder without "
                        "a commit). A review of this checkout is refused for the "
                        "same reason, so the run does not go on without the structure index: tell the user what "
                        "the detail names, and call again once it is cleared. If it is a file your own run left "
                        "behind, remove it and call again. Any other file is the user's: neither remove nor "
                        "commit it. Do not run codegraph yourself.")
# In a ready answer: the index was built, and a review of the checkout will be refused whatever is selected
# (understanding.review_refusal), for a file the index does not hold: a link among the tests that leads nowhere.
REVIEW_REFUSED = ("A review of this checkout is refused whatever is selected, for what the index does not hold: %s. "
                  "Tell the user now: it has to be repaired or removed in the original, and committed, before a "
                  "review is started (the index is then built again for the new commit).")
# Every reason an answer can give, each explained in docs/structure-index.md.
REASONS = (
    "platform_unsupported", "download_failed", "download_timed_out", "integrity_mismatch", "archive_unsafe",
    "bundle_incomplete", "version_mismatch", "lock_unavailable", "tools_directory_unwritable",
    "tools_directory_in_repository", "tools_directory_in_agent_directory", "tools_directory_not_private",
    "source_not_clean", "source_unreadable", "no_local_disk", "copy_failed", "index_failed", "index_timed_out",
    "index_not_current", "index_version_mismatch", "index_unreadable", "bundle_does_not_start")

# The index as text (dump_index): table -> (the columns kept, the order rows are written in). Left
# out is what differs from one build to the next: timestamps, the row numbers of edges and
# unresolved references, the commit and the paths the build saw.
DUMP_TABLES = {
    "nodes": (("id", "kind", "name", "qualified_name", "file_path", "language", "start_line", "end_line", "start_column",
               "end_column", "docstring", "signature", "visibility", "is_exported", "is_async", "is_static", "is_abstract",
               "decorators", "type_parameters", "return_type"), "id"),
    "edges": (("source", "target", "kind", "metadata", "line", "col", "provenance"), "source, target, kind, line, col, metadata"),
    "files": (("path", "content_hash", "language", "size", "node_count", "errors", "generated"), "path"),
    "unresolved_refs": (("from_node_id", "reference_name", "reference_kind", "line", "col", "candidates", "file_path",
                         "language", "status", "name_tail"), "from_node_id, reference_name, reference_kind, line, col"),
    "project_metadata": (("key", "value"), "key"),
}
# What a build records of itself and every build of one tree records alike.
DUMP_METADATA = ("index_state", "indexed_with_version", "indexed_with_extraction_version", "index_files_discovered",
                 "index_files_accounted")


def tools_directory():
    """Where nanolize keeps the programs it installs for itself, beside runtime.target's copies.
    A relative XDG_CACHE_HOME is not followed, as the base directory specification says: it would
    put the bundle under whatever directory the caller works in, a repository perhaps."""
    cache = os.environ.get("XDG_CACHE_HOME")
    return Path(cache if cache and os.path.isabs(cache) else Path.home() / ".cache") / "nanolize" / "tools"


def platform_key():
    """The key of this machine's platform package, or None where none is pinned (Windows, other
    processors)."""
    key = "%s-%s" % (SYSTEMS.get(platform.system()), MACHINES.get(platform.machine().lower()))
    return key if key in PACKAGES else None


def archive_url(key, registry=REGISTRY):
    """Where a registry keeps the archive of the platform package ``key`` for VERSION."""
    name = PACKAGES[key]["name"]
    return "%s/%s/-/%s-%s.tgz" % (registry.rstrip("/"), name, name.rpartition("/")[2], VERSION)


def _is_text(value):
    """Whether a path can be written into a record: a name of undecodable bytes cannot."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _checkout(path):
    """The Git checkout ``path`` lies in, if any: a directory above it with a ``.git`` file (a
    worktree's) or a ``.git`` directory that holds HEAD. A stray empty directory of that name
    makes no checkout, for Git as for this."""
    return next((parent for parent in (path, *path.parents)
                 if (parent / ".git").is_file() or (parent / ".git" / "HEAD").is_file()), None)


def _shared(path):
    """Why the directory ``path`` is not the account's alone to write, in words, or None: it is the
    account's own and neither its group nor others can write it; or it is not there, or is no
    directory (what is made or replaced there is the account's then); or the system numbers no
    accounts (Windows, for which no bundle is pinned). What the path leads to is looked at: a link
    in a directory that is the account's alone is the account's own doing."""
    if not hasattr(os, "getuid"):
        return None
    try:
        status = os.stat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(status.st_mode):
        return None
    if status.st_uid != os.getuid():
        return f"{path} belongs to another account"
    if status.st_mode & 0o022:
        return f"{path} can be written by its group or by others (mode {stat.S_IMODE(status.st_mode):o})"
    return None


# Before the directory's name: an answer's detail is cut at 500 characters, and a path can be long.
NOT_PRIVATE = ("Nothing is installed into a directory that is not the account's alone to write, and nothing of it is "
               "started: what a build starts is whatever lies there. If the directory is yours, close it to its group "
               "and to others (chmod go-w) or remove it; else point XDG_CACHE_HOME at a directory of your own. ")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _unavailable(result, reason, detail=None, next_step=PREPARE_NEXT_STEP):
    assert reason in REASONS, reason
    result = {**result, "status": "unavailable", "reason": reason, "next_step": next_step}
    if detail is not None:  # an error's words may name a path of undecodable bytes; an answer is text
        result["detail"] = str(detail).encode("utf-8", "replace").decode()[:500]
    return result


def _timeout(timeout):
    if type(timeout) not in {int, float} or not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError(f"timeout must be between 1 and {MAX_TIMEOUT} seconds")


def _remove(path):
    """Take ``path`` away whatever it is, the record of a finished installation or build first: a
    removal that ends in the middle leaves nothing that says ready."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        for record in (RECEIPT, STORE_RECEIPT):
            try:
                (path / record).unlink()
            except OSError:  # there is none, or something else stands in its place, which goes with the rest
                pass
        shutil.rmtree(path)


# ---------------------------------------------------------------------------------------------
# The bundle


class _Refused(Exception):
    """An archive or a bundle that is not what is pinned: (reason, detail)."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _open_url(url, timeout, login=None):
    """The registry's answer for ``url`` as a stream. The proxy variables of the environment hold.
    ``login`` (name, password) of a mirror's address goes to that host as HTTP basic authentication
    and to no host it redirects to."""
    request = urllib.request.Request(url, headers={"User-Agent": "nanolize"})
    if login is not None:
        token = base64.b64encode(":".join(login).encode("utf-8")).decode("ascii")
        request.add_unredirected_header("Authorization", "Basic " + token)
    return urllib.request.urlopen(request, timeout=timeout)


def _source(key, archive):
    """Where the archive comes from, as (kind, the file or the address, the login): a local file, or
    the registry's address for the platform package. A login in a mirror's address is taken out of
    it: the address that is fetched, written to a receipt or named in an answer never holds one."""
    if archive:
        return "archive", os.path.abspath(archive), None
    registry = next((os.environ[name] for name in REGISTRY_VARIABLES if os.environ.get(name)), REGISTRY)
    try:
        parts = urllib.parse.urlsplit(registry)
        host, port, scheme = parts.hostname, parts.port, parts.scheme
    except ValueError:  # brackets that do not close, a port that is no number
        host = port = scheme = None
    if scheme not in {"http", "https"} or not host:
        raise _Refused("download_failed", REGISTRY_VARIABLES[0] + " does not name an http(s) registry")
    place = ("[%s]" % host if ":" in host else host) + (":%d" % port if port else "")
    login = None
    if parts.username is not None:
        login = (urllib.parse.unquote(parts.username), urllib.parse.unquote(parts.password or ""))
    return "registry", archive_url(key, parts._replace(netloc=place, query="", fragment="").geturl()), login


def _announced(stream):
    """The bytes an HTTP answer announced for its body, or None where it named no length, sent the
    body in chunks (a length beside those counts for nothing, as to the HTTP client itself) or the
    stream is a file."""
    try:
        return None if stream.headers.get("Transfer-Encoding") else int(stream.headers.get("Content-Length"))
    except (AttributeError, TypeError, ValueError):
        return None


def _fetch(key, archive, target, deadline):
    """Write the platform archive to ``target`` and return where it came from, as a receipt names
    it. sha512 is computed over the bytes as they are written; an archive that is not the pinned
    one is refused here, before anything reads it as an archive. The sha512 alone says whether the
    archive is the pinned one; of one that is not, a download that ended before the length its
    answer announced is said to be that, not another archive."""
    kind, shown, login = _source(key, archive)
    digest, size, announced = hashlib.sha512(), 0, None
    with open(target, "wb") as out:  # an error of this side is the tools directory's, not the download's
        try:
            stream = open(shown, "rb") if kind == "archive" else _open_url(
                shown, max(1, min(CONNECT_SECONDS, deadline - time.monotonic())), login)
            with stream:
                announced = _announced(stream)
                # What has arrived, not a full block: the time limit is looked at after every answer of the
                # other side, however slowly it sends.
                read = getattr(stream, "read1", stream.read)
                while True:
                    if time.monotonic() >= deadline:
                        raise _Refused("download_timed_out", "The time limit ended while the archive was read")
                    chunk = read(256 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_ARCHIVE_BYTES:
                        raise _Refused("integrity_mismatch", f"{shown} is larger than {MAX_ARCHIVE_BYTES} bytes: "
                                       "not the pinned archive")
                    digest.update(chunk)
                    try:
                        out.write(chunk)
                    except OSError as error:
                        raise _Refused("tools_directory_unwritable", error) from None
        except _Refused:
            raise
        except (OSError, ValueError, urllib.error.URLError) as error:  # URLError is an OSError; HTTPException is not
            if kind == "archive":
                raise _Refused("download_failed", f"The archive {shown} cannot be read: {error}") from None
            timed_out = isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)
            raise _Refused("download_timed_out" if timed_out else "download_failed", f"{shown}: {error}") from None
        except http.client.HTTPException as error:  # a connection that ended in the middle
            raise _Refused("download_failed", f"{shown}: {type(error).__name__}: {error}") from None
    found = "sha512-" + base64.b64encode(digest.digest()).decode("ascii")
    if found != PACKAGES[key]["integrity"]:
        if announced is not None and size < announced:
            raise _Refused("download_failed", f"{shown}: {size} bytes arrived, the answer announced {announced}")
        raise _Refused("integrity_mismatch", f"{shown} has {found}, and codegraph {VERSION} for {key} is "
                       f"{PACKAGES[key]['integrity']}")
    return {"kind": kind, "from": shown, "bytes": size}


def _member_parts(name):
    """The path of an archive member below ``package/``, as its parts; [] for that directory."""
    if not isinstance(name, str) or not name or "\x00" in name or not _is_text(name):
        raise _Refused("archive_unsafe", "A member's name is no text")
    parts = name[:-1].split("/") if name.endswith("/") else name.split("/")
    if parts[0] != "package" or any(part in ("", ".", "..") for part in parts):
        raise _Refused("archive_unsafe", f"The member {name!r} is not a path below package/")
    return parts[1:]


def _unpack(archive, destination, deadline):
    """Unpack the bundle's files into the new directory ``destination`` and return their count, their
    bytes and a digest of the tree (the receipt's ``tree_sha256``: a record of what was unpacked,
    for whoever looks into a bundle that misbehaves; no call compares a bundle with it again).
    Nothing of the archive decides where a byte goes but a name that was checked: links, devices
    and every other kind of member are refused, never followed."""
    destination.mkdir()
    lines, count, total, members = [], 0, 0, 0
    try:
        with tarfile.open(archive, "r|gz") as packed:
            for member in packed:
                if time.monotonic() >= deadline:
                    raise _Refused("download_timed_out", "The time limit ended while the archive was unpacked")
                members += 1
                if members > 2 * MAX_FILES:  # directories count too
                    raise _Refused("archive_unsafe", f"The archive holds more than {2 * MAX_FILES} members")
                parts = _member_parts(member.name)
                target = destination.joinpath(*parts)
                if member.isdir():
                    try:
                        target.mkdir(parents=True, exist_ok=True)
                    except (FileExistsError, NotADirectoryError):
                        raise _Refused("archive_unsafe", f"The member {member.name!r} is there twice") from None
                    continue
                if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or not parts:
                    raise _Refused("archive_unsafe", f"The member {member.name!r} is no plain file")
                count, total = count + 1, total + max(0, member.size)
                if count > MAX_FILES or total > MAX_UNPACKED_BYTES:
                    raise _Refused("archive_unsafe", f"The archive holds more than {MAX_FILES} files or "
                                   f"{MAX_UNPACKED_BYTES} bytes")
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    out = open(target, "xb")  # a name the archive holds twice is refused
                except (FileExistsError, NotADirectoryError, IsADirectoryError):
                    raise _Refused("archive_unsafe", f"The member {member.name!r} is there twice") from None
                digest, written, source = hashlib.sha256(), 0, packed.extractfile(member)
                with out:
                    while written < member.size:
                        chunk = source.read(min(1024 * 1024, member.size - written))
                        if not chunk:
                            raise _Refused("archive_unsafe", f"The member {member.name!r} ends early")
                        written += len(chunk)
                        digest.update(chunk)
                        out.write(chunk)
                executable = bool(member.mode & 0o111)
                os.chmod(target, 0o755 if executable else 0o644)
                lines.append("%s\0%s\0%s\n" % ("/".join(parts), "x" if executable else "-", digest.hexdigest()))
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile) as error:
        raise _Refused("archive_unsafe", f"The archive cannot be read: {error}") from None
    for directory, _, _ in os.walk(destination):
        os.chmod(directory, 0o755)
    return count, total, hashlib.sha256("".join(sorted(lines)).encode("utf-8", "surrogateescape")).hexdigest()


def _command(directory):
    """The bundle's command: a shell script that starts the bundle's own node."""
    return directory / "bin" / "codegraph"


def _bundle_fault(directory, key):
    """Why the directory holds no usable bundle of VERSION for ``key``, as (reason, detail), or None.
    Read from its files: nothing of it is started."""
    try:
        package = read_json(directory / "package.json", limit=1024 * 1024)
    except (OSError, ValueError, RecursionError) as error:
        return "bundle_incomplete", f"package.json cannot be read: {error}"
    if package.get("name") != PACKAGES[key]["name"]:
        return "bundle_incomplete", f"The archive holds {package.get('name')!r}, not {PACKAGES[key]['name']}"
    if package.get("version") != VERSION:
        return "version_mismatch", f"The archive holds codegraph {package.get('version')!r}, not {VERSION}"
    for name in ("bin/codegraph", "node"):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
            return "bundle_incomplete", f"{name} is no executable file of the bundle"
    if not (directory / "lib" / "dist" / "bin" / "codegraph.js").is_file():
        return "bundle_incomplete", "lib/dist/bin/codegraph.js is not in the bundle"
    return None


def _ready(directory, key):
    """The receipt of a finished installation of VERSION for ``key`` at ``directory``, or None: the
    directory is then replaced. Nothing is started for the answer."""
    try:
        receipt = read_json(directory / RECEIPT)
    except (OSError, ValueError, RecursionError):  # RecursionError: a record nested beyond reading
        return None
    if (receipt.get("status"), receipt.get("tool"), receipt.get("version"), receipt.get("platform"),
            receipt.get("integrity")) != ("ready", "codegraph", VERSION, key, PACKAGES[key]["integrity"]):
        return None
    return receipt if _bundle_fault(directory, key) is None else None


def _install(tools, directory, key, archive, deadline, result):
    """Fetch, check and unpack the bundle in a staging directory, write its receipt and move it to
    ``directory``; ``installed_now`` says whether this call's bundle is the one there. The staging
    directory goes whatever happened."""
    for left in tools.glob(STAGING + "*"):
        # Of a call that was killed. Not one that may still be at work: on a cache two machines share, the
        # lock may hold on each machine alone, and no call works longer than MAX_TIMEOUT.
        try:
            if time.time() - left.stat().st_mtime > MAX_TIMEOUT:
                shutil.rmtree(left, ignore_errors=True)
        except OSError:
            pass
    staging = tools / (STAGING + uuid.uuid4().hex)
    staging.mkdir(mode=0o700)
    try:
        try:
            source = _fetch(key, archive, staging / "archive.tgz", deadline)
            files, size, tree = _unpack(staging / "archive.tgz", staging / "package", deadline)
        except _Refused as refused:
            return _unavailable(result, refused.reason, refused.detail)
        fault = _bundle_fault(staging / "package", key)
        if fault is not None:
            return _unavailable(result, *fault)
        receipt = {**result, "status": "ready", "created_at": _now(), "package": PACKAGES[key]["name"],
                   "integrity": PACKAGES[key]["integrity"], "source": source, "files": files, "bytes": size,
                   "tree_sha256": tree,
                   "limitations": [
                       "The archive was checked against the pinned sha512 before it was unpacked; where it came "
                       "from was not trusted.",
                       "No installer ran and the bundle was not started: its version is read from its package.json.",
                       "Nothing was put on the PATH, into a repository or into an assistant's directory.",
                       "tree_sha256 records what was unpacked, for diagnosis: no later call compares the bundle "
                       "with it.",
                   ]}
        stored = {name: value for name, value in receipt.items() if name not in ("installed_now", "directory")}
        write_json(staging / "package" / RECEIPT, stored)  # last: a directory without it is no installation
        # Where the lock holds on each machine alone (a cache two machines share), another machine may have
        # finished meanwhile: its bundle may be at work already, and stays.
        other = _ready(directory, key) if _shared(directory) is None else None
        if other is not None:
            return {**other, "installed_now": False, "directory": str(directory)}
        _remove(directory)  # an attempt that did not finish, or a bundle that lost a file
        os.rename(staging / "package", directory)
        return {**receipt, "installed_now": True}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _unused(old, keep):
    """Whether ``old`` is an installation of nanolize's that nobody used for KEEP_SECONDS."""
    try:
        return (old != keep and old.is_dir() and not old.is_symlink() and (old / RECEIPT).is_file()
                and time.time() - old.stat().st_mtime > KEEP_SECONDS)
    except OSError:
        return False


def _remove_unused(tools, keep):
    """Remove the other installations nobody used for KEEP_SECONDS, the Graphify environments of
    earlier releases among them: only directories that carry a receipt of nanolize's, under the lock
    every use of them takes. For this module's that is the lock the caller holds. For Graphify's it
    is the lock of the release that installed them (EARLIER_LOCK), which may be at work beside this
    one: it is taken only when one of them is to be removed, never waited for (where another process
    holds it they stay, for a later call), and each is looked at again once it is held."""
    for pattern, lock in (("codegraph-*", None), ("graphify-*", EARLIER_LOCK)):
        due = [old for old in tools.glob(pattern) if _unused(old, keep)]
        if not due:
            continue
        with contextlib.ExitStack() as stack:
            if lock is not None:
                try:
                    stack.enter_context(file_lock(tools / lock, timeout=0))
                except (OSError, TimeoutError, ImportError):
                    continue
            for old in due:
                if lock is not None and not _unused(old, keep):  # used while the lock was not held yet
                    continue
                try:  # the record first: what a removal that ends in the middle leaves says nothing
                    (old / RECEIPT).unlink()
                except OSError:
                    continue
                shutil.rmtree(old, ignore_errors=True)


def prepare_codegraph(allow_execution=False, timeout=600, archive=None):
    """Make the pinned codegraph bundle available in nanolize's tools directory.

    Returns ``status: ready`` with ``directory`` and ``installed_now`` (False when an earlier
    installation was reused), or ``status: unavailable`` with a ``reason``. ``archive`` is the
    platform package's archive as a local file, for a machine without the registry: the command
    line's ``--archive``; a tool call has no such argument and takes the owner's ARCHIVE_VARIABLE.
    Raises only for a missing authorization (PermissionError) and a malformed argument (ValueError),
    before anything is created."""
    if allow_execution is not True:
        raise PermissionError("Installing codegraph requires allow_execution=True")
    _timeout(timeout)
    if archive is not None and (not isinstance(archive, str) or not archive or "\x00" in archive
                                or not _is_text(archive)):
        raise ValueError("archive must name a file")
    deadline = time.monotonic() + timeout
    result = {"schema_version": 1, "operation": "codegraph_tool", "tool": "codegraph", "version": VERSION,
              "extraction_version": EXTRACTION_VERSION, "installed_now": False}
    key = platform_key()
    if key is None:
        return _unavailable(result, "platform_unsupported", f"No codegraph bundle is pinned for {platform.system()} "
                            f"on {platform.machine()}; there is one for each of {', '.join(sorted(PACKAGES))}")
    result["platform"] = key
    try:
        tools = tools_directory().resolve()
        directory = tools / f"codegraph-{VERSION}-{key}"
        checkout = _checkout(directory)
        hidden = confinement.under(confinement.real(directory), confinement.kept_back())
    except (OSError, RuntimeError) as error:  # no home directory, a loop of links
        return _unavailable(result, "tools_directory_unwritable", error)
    if not _is_text(str(directory)):  # the receipt names it
        return _unavailable(result, "tools_directory_unwritable", "The cache directory's name is not UTF-8 text")
    result["directory"] = str(directory)
    if checkout is not None:
        return _unavailable(result, "tools_directory_in_repository", f"{tools} lies in the Git checkout {checkout}; "
                            "nothing is installed into a repository. Point XDG_CACHE_HOME outside it")
    if hidden is not None:
        return _unavailable(result, "tools_directory_in_agent_directory", f"{tools} lies in {hidden}, which every "
                            "sandbox hides (an agent's or a login's own directory); nothing is installed there. "
                            "Point XDG_CACHE_HOME outside it")
    try:
        tools.mkdir(mode=0o700, parents=True, exist_ok=True)  # for the account alone, as the lock would make it
        shared = _shared(tools)
        if shared is not None:  # before the lock: its file is made in that directory
            return _unavailable(result, "tools_directory_not_private", NOT_PRIVATE + shared)
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(file_lock(tools / LOCK, timeout=timeout))
            except (FileLocksUnsupported, TimeoutError, ImportError) as error:  # ImportError: no fcntl here
                return _unavailable(result, "lock_unavailable", error)
            shared = _shared(directory)
            if shared is not None:  # never looked into, never replaced: it is not known whose it is
                return _unavailable(result, "tools_directory_not_private", NOT_PRIVATE + shared)
            receipt = _ready(directory, key)
            if receipt is not None:
                receipt = {**receipt, "installed_now": False, "directory": str(directory)}
            else:
                receipt = _install(tools, directory, key, archive or os.environ.get(ARCHIVE_VARIABLE) or None,
                                   deadline, result)
            if receipt["status"] == "ready":
                try:
                    os.utime(directory)
                except OSError:
                    pass
                _remove_unused(tools, directory)
            return receipt
    except OSError as error:  # a full quota, a read-only cache
        return _unavailable(result, "tools_directory_unwritable", error)


# ---------------------------------------------------------------------------------------------
# The index as nanolize reads it


class PendingChanges(sqlite3.OperationalError):
    """An index with changes that are not in its file yet: open_index refuses it."""


def open_index(path):
    """Open an index for reading and nothing else: no lock is taken and no file is written beside
    it, on any filesystem (a plain read-only connection rewrites the side files of a write-ahead
    log). The caller closes the connection.

    Such a connection reads the file alone. Rows that still wait in a write-ahead log beside it
    would be left out without a word, and a journal of a write that did not finish would not be
    rolled back: an index with either is refused (PendingChanges, an sqlite3.Error). A build
    leaves one complete file, and everything that reads a finished index opens it here (the
    build itself looks at the database it just made before the log is folded in)."""
    path = Path(path).resolve()
    for suffix in ("-wal", "-journal"):
        try:
            pending = os.stat(str(path) + suffix).st_size
        except OSError:  # there is none
            pending = 0
        if pending:
            raise PendingChanges("The structure index has changes that are not in its file yet (a write-ahead "
                                 "log or a journal lies beside it).")
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)


def registration_like(name):
    """Whether a called name reads as a registration: it holds "register" in any case, or
    "REGISTRY". One rule for a build's receipt and for the scope check's ``runs_at_import``."""
    return "register" in name.lower() or "REGISTRY" in name


def dump_index(db_path):
    """The rows of an index as lines of text, one JSON object for each row (``{"table": ...,
    column: value}``), in a fixed order and without what differs from build to build
    (DUMP_TABLES): what two builds of one tree must agree on, and the form of the recorded index
    the tests read (examples/structure_index/index.jsonl)."""
    connection = open_index(db_path)
    try:
        lines = []
        for table, (columns, order) in DUMP_TABLES.items():
            for row in connection.execute("SELECT %s FROM %s ORDER BY %s" % (", ".join(columns), table, order)):
                record = dict(zip(columns, row))
                if table == "project_metadata" and record["key"] not in DUMP_METADATA:
                    continue
                lines.append(json.dumps({"table": table, **record}, ensure_ascii=False, sort_keys=True))
        return lines
    finally:
        connection.close()


def _side_files(database):
    return [path for path in (Path(str(database) + "-wal"), Path(str(database) + "-shm"),
                              Path(str(database) + "-journal")) if path.exists()]


def index_current(receipt, binding):
    """Whether a stored index, by its receipt, describes the source ``binding`` (understanding._binding
    of a checkout): built by the pinned version from files that are no tests with exactly these
    bytes, and stored in the form this release stores an index in (ENTRY_VERSION). Never by the
    commit: one that only added test files leaves the index of the commit before it current for
    everything it says of the other files. A build takes a stored index again by this rule and a
    bind takes it by this rule, so the entry of another release is built again and never bound."""
    source = receipt.get("source") if isinstance(receipt, dict) else None
    return (isinstance(source, dict)
            and (receipt.get("schema_version"), receipt.get("status"), receipt.get("tool"), receipt.get("version"),
                 receipt.get("extraction_version")) == (ENTRY_VERSION, "ready", "codegraph", VERSION, EXTRACTION_VERSION)
            and source.get("content_sha256") == binding["content_sha256"] and source.get("files") == binding["files"])


def _entry(directory, binding=None):
    """The stored index in ``directory`` when it is the whole entry a build leaves (the receipt
    of a finished build, the database that receipt names, no side file) and, with ``binding``,
    current for that source: {db_path, receipt_path, status_path, receipt}, else None. An entry
    that cannot be read is none: a store never makes its reader fail."""
    try:
        receipt = read_json(directory / STORE_RECEIPT)
        database = directory / DATABASE
        if (not isinstance(receipt, dict) or (receipt.get("status"), receipt.get("tool")) != ("ready", "codegraph")
                or not isinstance(receipt.get("db_sha256"), str)
                or binding is not None and not index_current(receipt, binding)
                or database.is_symlink() or not database.is_file()
                or _side_files(database) or _sha256(database) != receipt.get("db_sha256")):
            return None
    except (OSError, ValueError, RecursionError):  # also a database this account cannot read, or one that
        return None                                # a build replaces while it is looked at
    return {"db_path": str(database), "receipt_path": str(directory / STORE_RECEIPT),
            "status_path": str(directory / STORE_STATUS), "receipt": receipt}


def _entries(state_root):
    """The directories of the store of ``state_root``, newest first."""
    store = Path(state_root).expanduser().resolve() / STORE
    found = []
    try:
        names = [path for path in store.iterdir() if not path.name.startswith(".")]
    except OSError:
        return []
    for path in names:
        try:  # one that goes while the store is read (a build that replaces it) is no entry now
            if path.is_dir():
                found.append((-path.stat().st_mtime, path.name, path))
        except OSError:
            continue
    return [path for _, _, path in sorted(found)]


def stored_index(state_root, binding, tree=None):
    """The index in the store of ``state_root`` that is current for the source ``binding``
    (index_current), as {db_path, receipt_path, status_path, receipt}, or None. The one built for
    the tree ``tree`` when it is there; else the newest one built from the same files that are no
    tests, which is the index of the commit before the recovered tests were committed."""
    if isinstance(tree, str) and tree:
        found = _entry(Path(state_root).expanduser().resolve() / STORE / tree, binding)
        if found is not None:
            return found
    return next((found for found in (_entry(path, binding) for path in _entries(state_root)) if found is not None),
                None)


def stored_entries(state_root):
    """Every whole entry of the store of ``state_root`` (_entry), newest first, whatever source and
    version its receipt names: for a reader that judges an index by its rows (the scope check,
    for a checkout whose source no receipt names)."""
    return [found for found in (_entry(path) for path in _entries(state_root)) if found is not None]


def store_of(database):
    """The state directory in whose store the index file ``database`` is an entry's
    (``<state_root>/code-index/<tree id>/codegraph.db``), or None for an index file that lies
    elsewhere."""
    path = Path(database)
    return path.parents[2] if path.name == DATABASE and len(path.parents) > 2 and path.parents[1].name == STORE else None


def stored_instead(state_root, binding):
    """What the store of ``state_root`` holds where stored_index finds no index for the source
    ``binding``: "nothing" (no index at all), "version" (one built from exactly these files by
    another version of the tool), "release" (one built from exactly these files by the pinned
    version and stored by another release of nanolize, in another form than ENTRY_VERSION) or
    "source" (what it holds was built from other files, or is not the whole entry a build
    leaves: no receipt, another database than the receipt names, a side file). For whoever has
    to say why there is no index to read."""
    store = Path(state_root).expanduser().resolve() / STORE
    try:
        entries = [path for path in store.iterdir() if not path.name.startswith(".") and path.is_dir()
                   and (path / DATABASE).exists()]
    except OSError:
        entries = []
    if not entries:
        return "nothing"
    found = "source"
    for path in entries:
        try:
            receipt = read_json(path / STORE_RECEIPT)
        except (OSError, ValueError, RecursionError):
            continue
        source = receipt.get("source") if isinstance(receipt, dict) else None
        if (isinstance(source, dict) and source.get("content_sha256") == binding["content_sha256"]
                and source.get("files") == binding["files"]):
            if (receipt.get("version"), receipt.get("extraction_version")) != (VERSION, EXTRACTION_VERSION):
                return "version"
            if receipt.get("schema_version") != ENTRY_VERSION:
                found = "release"
    return found


# ---------------------------------------------------------------------------------------------
# The build


class _Failed(Exception):
    """A build that cannot go on: (reason, detail)."""

    def __init__(self, reason, detail=None):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _argv(bundle, name, target):
    """One of the two command lines: the bundle's command, ARGV[name], the copy. A name that is not
    in ARGV is a KeyError: nothing else of the tool can be started."""
    return [str(_command(bundle)), *ARGV[name], str(target)]


def _environment(scratch):
    """What the tool is started with beside the locale: nothing of the caller's. /usr/bin and /bin
    hold what the bundle's launcher needs; the directory of nanolize's own git comes after them
    where git is elsewhere, because a tool that finds no git indexes a tree by its own rules."""
    path, git = list(SYSTEM_PATH), shutil.which("git")
    if git and os.path.dirname(os.path.abspath(git)) not in path:
        path.append(os.path.dirname(os.path.abspath(git)))
    return {"PATH": os.pathsep.join(path), "HOME": str(scratch / "home"), "TMPDIR": str(scratch / "tmp"), **SWITCHES}


def _base_candidates():
    """Where the scratch directory may lie, in order: a job's own directory for temporary trees, the
    temporary directory of the environment, the machine's."""
    found = [confinement.scratch(), tempfile.gettempdir(), *confinement.TEMPORARY]
    return list(dict.fromkeys(str(path) for path in found if path))


def _scratch_home(base):
    """The account's own directory in ``base`` in which the scratch directories are made, as a job
    keeps its temporary trees (confinement.scratch_of): made for the account alone, so no other
    account can list it or write into it. None where what has that name is not the account's own
    directory or others can enter it: nothing is made in such a directory.

    Why not in ``base`` itself: for every tree it is run on, nanolize's Git looks for a job's
    record (``config.json``) in the JOB_DEPTH directories above the tree and for a repository
    beside it (repository.git_directory). From a scratch directory made in a temporary directory
    every account writes, that reaches a place where another account's record sends the copy's Git
    commands to a repository of its own, or, unreadable, stops them. So a scratch directory lies
    NESTED below a directory made for it here: every directory that lookup reads is then the
    account's alone. Its name is no secret (the process table shows it while a command runs), and
    need not be."""
    numbered = hasattr(os, "getuid")
    path = os.path.join(base, SCRATCH + str(os.getuid() if numbered else 0))
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    status = os.lstat(path)
    closed = not numbered or (status.st_uid == os.getuid() and not status.st_mode & 0o077)
    return Path(path) if stat.S_ISDIR(status.st_mode) and closed else None


def _local_bases(need, looked):
    """The candidates to build in, in order, each as (the directory, its filesystem type or None
    where the machine does not say: usable, the account's directory for scratch directories there):
    a writable directory on a filesystem of this machine with ``need`` bytes free, in which the
    account's own closed directory can be made or is there. What is passed over is added to
    ``looked``, in words."""
    for candidate in _base_candidates():
        kind = filesystem(candidate, MOUNTS)
        if not os.path.isdir(candidate) or not os.access(candidate, os.W_OK | os.X_OK):
            looked.append(candidate + " (no writable directory)")
            continue
        if kind in NETWORK_FILESYSTEMS:
            looked.append(f"{candidate} ({kind}, a network filesystem)")
            continue
        try:
            free = shutil.disk_usage(candidate).free
        except OSError:
            free = need
        if free < need:
            looked.append(f"{candidate} ({free // 2 ** 20} MB free of {need // 2 ** 20} MB needed)")
            continue
        try:
            home = _scratch_home(candidate)
        except OSError as error:
            looked.append(f"{candidate} ({error})")
            continue
        if home is None:
            looked.append(f"{candidate} ({SCRATCH}* there is not this account's own directory, or others can enter "
                          "it: remove it if it is yours)")
            continue
        if not os.access(home, os.W_OK | os.X_OK):
            looked.append(f"{home} (cannot be written)")
            continue
        yield Path(candidate), kind, home


def _remove_stale(home):
    """Scratch directories a killed call left in ``home`` (_scratch_home): the account's own, by what
    they hold, a day old. Nothing else that lies there is touched."""
    try:
        names = os.listdir(home)
    except OSError:
        return
    for name in names:
        path = os.path.join(home, name)
        try:
            status = os.lstat(path)
        except OSError:
            continue
        own = not hasattr(os, "getuid") or status.st_uid == os.getuid()
        made_here = all(os.path.isdir(os.path.join(path, *NESTED, name)) for name in ("home", "tmp"))  # as a build makes one
        if (os.path.isdir(path) and not os.path.islink(path) and own and made_here
                and time.time() - status.st_mtime > STALE_SECONDS):
            shutil.rmtree(path, ignore_errors=True)


def _git(directory, deadline, *argv, data=None):
    """One Git command of the copy, as nanolize runs Git (no hook, no monitor, bounded)."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise _Failed("copy_failed", "The time limit ended before the copy was made")
    try:
        result = run_git(Path(directory), *argv, timeout=min(GIT_SECONDS, left), input=data)
    except (OSError, subprocess.SubprocessError) as error:
        raise _Failed("copy_failed", f"git {argv[0]}: {error}") from None
    if result.returncode:
        raise _Failed("copy_failed", f"git {' '.join(argv[:2])}: "
                      + result.stderr.decode("utf-8", "replace").strip()[-300:])
    return os.fsdecode(result.stdout).rstrip("\n")


# Characters a file system of macOS drops from a name before it compares it.
_IGNORED = dict.fromkeys(map(ord, "\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u206a\u206b\u206c\u206d"
                                  "\u206e\u206f\ufeff"))


def _folded(name):
    """A path as a file system that ignores case compares it (macOS's, by default): without the
    characters it drops, in one case, in one form of its composed characters. Two names that are
    equal so are one file there, whatever the commit says."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", name.translate(_IGNORED)).casefold())


def _names_git(part):
    """Whether a path's part is the Git directory's name to some file system: in another case, with
    characters one of them drops, or as the short name another gives it. The copy holds a ``.git``,
    and a file written through such a name would be a setting of the Git commands run there."""
    return _folded(part).rstrip(". ") in (".git", "git~1")


def _through_a_link(entries):
    """Two paths of the commit of which, on a file system that ignores case, one would be written
    through the other, as (the link, the other path), or None: a link whose path is, compared as
    such a file system compares (_folded), a leading part of another entry's path, or is another
    entry's path. The commit's files are written in the order Git lists them, a link before what
    sorts after it; ``a/key`` would go to wherever the link ``A`` leads, outside the copy. Git's
    own checkout refuses such a pair there; the writer of the copy does not look."""
    links = {_folded(name): name for mode, name, _ in entries if mode == "120000"}
    if not links:
        return None
    seen = {}
    for mode, name, _ in entries:
        key = _folded(name)
        first = seen.setdefault(key, name)
        if first != name and key in links:
            return links[key], name if links[key] != name else first
        parts = key.split("/")
        for count in range(1, len(parts)):
            link = links.get("/".join(parts[:count]))
            if link is not None:
                return link, name
    return None


def _listing(root, head, deadline):
    """What the commit holds, as [(mode, path, bytes)] in Git's order, and the bytes of its files
    together. A commit with more of them than MAX_COMMIT_BYTES is not copied (_Failed)."""
    entries = []
    for entry in _git(root, deadline, "ls-tree", "-r", "-l", "-z", "--full-tree", head).split("\0"):
        if entry:
            try:
                (mode, _, _, size), name = entry.split("\t", 1)[0].split(), entry.split("\t", 1)[1]
            except (ValueError, IndexError):
                raise _Failed("copy_failed", "Git listed the commit in a form that cannot be read") from None
            entries.append((mode, name, int(size) if size.isdigit() else 0))  # a submodule has no size
    total = sum(size for _, _, size in entries)
    if total > MAX_COMMIT_BYTES:
        raise _Failed("copy_failed", f"The commit's files have {total:,} bytes; a copy is made of at most "
                      f"{MAX_COMMIT_BYTES:,}")
    return entries, total


def _copy(root, head, prefix, scratch, deadline, entries):
    """A Git checkout of the commit ``head`` (whose entries are ``entries``, _listing) in the scratch
    directory: (the copy, the directory of it that stands for ``root``, the commit's paths that
    were left out of it).

    The copy borrows the repository's objects and sits at the same commit, so the tool sees the
    revision the checkout has; its files are the commit's blobs, written here, so nothing is checked
    out and no filter, hook or template of the account runs, and its own attributes come first, so
    no attribute of the commit makes Git read a committed byte as changed. A submodule of the
    commit is the empty directory it is in a checkout that did not fetch it. Left out is what would
    let the commit decide what is indexed or where the tool reads: an index and a configuration of
    the tool's own (``.codegraph/``, ``codegraph.json``, in any spelling a file system takes for
    them) and links that lead out of the copy. Git is told not to expect those in the working tree,
    so the copy still reads as unchanged. A commit whose paths would let it decide where the copy's
    own files are written is refused before anything is written: one that names a Git directory,
    one that leads through a link on a file system that ignores case (_through_a_link)."""
    copy = scratch / "tree"

    def shown(name):
        return name.encode("utf-8", "backslashreplace").decode()

    unsafe = next((name for _, name, _ in entries if any(map(_names_git, name.split("/")))), None)
    if unsafe is not None:
        raise _Failed("copy_failed", "The commit holds a path that names a Git directory: " + shown(unsafe))
    pair = _through_a_link(entries)
    if pair is not None:
        raise _Failed("copy_failed", "The commit holds the link %s and the path %s: on a file system that ignores "
                      "case the second would be written through the first" % tuple(map(shown, pair)))
    source = os.path.realpath(os.path.join(root, _git(root, deadline, "rev-parse", "--git-common-dir")))
    _git(scratch, deadline, "-c", "init.defaultRefFormat=files", "clone", "--quiet", "--shared", "--no-checkout",
         "--template=", source, str(copy))
    _git(copy, deadline, "update-ref", "--no-deref", "HEAD", head)
    _git(copy, deadline, "reset", "--quiet")  # the index at the commit; the files are written below
    try:
        information = copy / ".git" / "info"
        information.mkdir(exist_ok=True)
        (information / "attributes").write_text("* -text -filter -ident -working-tree-encoding\n", encoding="utf-8")
        write_commit_tree(root, head, copy, timeout=max(1, min(GIT_SECONDS, deadline - time.monotonic())))
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, MemoryError) as error:
        raise _Failed("copy_failed", "The commit's files could not be written: "
                      + (str(error) or type(error).__name__)) from None
    if _git(copy, deadline, "rev-parse", "--verify", "HEAD") != head:
        raise _Failed("copy_failed", "The copy is not at the commit it was made for")
    target = copy / prefix if prefix else copy
    if not target.is_dir() or target.is_symlink():
        raise _Failed("copy_failed", "The commit does not hold the directory that was asked for")
    inside, whole, left_out, own = (prefix + "/" if prefix else ""), os.path.realpath(copy), [], {".codegraph"}
    for mode, name, _ in entries:
        below = name[len(inside):] if name.startswith(inside) else None
        first = below.split("/")[0] if below is not None else None
        if below is not None and (_folded(below) == "codegraph.json" or _folded(first) == ".codegraph"):
            left_out.append(name)
            if first != below:
                own.add(first)  # the directory, as the commit spells it
        elif mode == "120000":
            led, own_git = os.path.realpath(copy / name), os.path.join(whole, ".git")
            if not led.startswith(whole + os.sep) or led == own_git or led.startswith(own_git + os.sep):
                left_out.append(name)
    try:
        for name in left_out:
            (copy / name).unlink(missing_ok=True)
        for name in sorted(own):
            if (target / name).is_dir() and not (target / name).is_symlink():
                shutil.rmtree(target / name)
        for mode, name, _ in entries:
            if mode == "160000" and name not in left_out:  # as a checkout has a submodule that was not fetched
                (copy / name).mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise _Failed("copy_failed", f"The copy could not be prepared: {error}") from None
    if left_out:
        _git(copy, deadline, "update-index", "--skip-worktree", "-z", "--stdin",
             data=b"".join(os.fsencode(name) + b"\0" for name in left_out))
    return copy, target, sorted(left_out)


def _run(bundle, name, target, scratch, copy, head, seconds):
    """Start one of the two commands in the scratch directory through the verifier's process runner
    (own process group, bounded time and output, the check sandbox where the machine has one)."""
    from . import verification
    from .workflow import _shared_objects
    check = verification._checks([{
        "name": "codegraph-" + name, "argv": _argv(bundle, name, target), "timeout": max(1, min(seconds, MAX_TIMEOUT)),
        "env_allowlist": list(LOCALE), "env": _environment(scratch), "network": False}])[0]
    # The copy borrows the checkout's object store: inside a sandbox the tool's Git reads of it what a
    # check may read of a repository (check_sandbox, git_view), wherever it lies.
    check["_borrowed"] = (str(copy), _shared_objects(copy), head)
    return verification._run_process(scratch, check)


def _output(result):
    return "".join(result.get(name) or "" for name in ("stdout", "stderr")) + (result.get("error") or "")


def _tail(result):
    """The end of what a start of the tool wrote, of each stream: its last words say what went wrong."""
    ends = [(result.get(name) or "").strip()[-220:] for name in ("stdout", "stderr", "error")]
    return "\n".join(end for end in ends if end)


def _does_not_start(result, command):
    """Whether the bundle's program (its ``command``) could not be started at all: no such loader,
    another kind of machine, a C library older than the bundled Node needs. A start the process
    runner could not make is the bundle's only where the system's error names that command: the
    runner reports so whatever could not be started (the sandbox's own program, a place for its
    temporary directory), and that says nothing of the bundle."""
    words = _output(result)
    if result.get("status") == "execution_failed":
        return repr(str(command)) in words and any("[Errno %d]" % code in words for code in NO_START)
    return result.get("status") == "failed" and (result.get("exit_code") in (126, 127) or any(
        sign in words for sign in ("GLIBC_", "Exec format error", "cannot execute", "not found (required by")))


def _status_gate(result):
    """The tool's own word on the index it just built, as (status object, None) or (None, (reason,
    detail))."""
    try:
        text = (result.get("stdout") or "").strip()
        start = 0 if text.startswith("{") else text.index("\n{") + 1  # after a notice
        status, _ = json.JSONDecoder().raw_decode(text, start)  # and whatever a notice says after it
        if not isinstance(status, dict):
            raise ValueError("no object")
    except ValueError:
        return None, ("index_not_current", "The tool's status is not JSON: " + _tail(result))
    index = status.get("index") if isinstance(status.get("index"), dict) else {}
    versions = (status.get("version"), index.get("builtWithVersion"), str(index.get("builtWithExtractionVersion")))
    if versions != (VERSION, VERSION, EXTRACTION_VERSION):
        return None, ("index_version_mismatch", "The tool reports version %r and an index built by %r with extraction "
                      "version %s; pinned are %s and %s" % (*versions, VERSION, EXTRACTION_VERSION))
    pending = status.get("pendingChanges") if isinstance(status.get("pendingChanges"), dict) else {"missing": 1}
    # The strict status also ends with 1 where a language it can parse has files and none of them a symbol
    # (unparsedLanguages): that says something of the project, nothing against the index, and is kept for
    # the receipt. Every other reason it ends with 1 for is one of the fields looked at here.
    accounted = 1 if status.get("unparsedLanguages") else 0
    if (result.get("exit_code") not in (0, accounted) or status.get("initialized") is not True
            or status.get("rebuildInProgress") is True or index.get("state") != "complete"
            or any(pending.values()) or index.get("filesNeedingReindex") != 0):
        notes = ("" if status.get("initialized") is True else "not initialized, ") + (
            "a rebuild in progress, " if status.get("rebuildInProgress") is True else "")
        return None, ("index_not_current", "The tool does not call its index complete and up to date (exit status "
                      f"{result.get('exit_code')}, {notes}state {index.get('state')!r}, pending {pending}, files to "
                      f"index again {index.get('filesNeedingReindex')!r})")
    return status, None


def _metadata_gate(database, head):
    """The database's own record of the build: complete, by the pinned version, at the copy's commit,
    with no changed path but the tool's own directory."""
    try:
        connection = sqlite3.connect(database)
        try:
            found = dict(connection.execute("SELECT key, value FROM project_metadata"))
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise _Failed("index_failed", f"The index cannot be read: {error}") from None
    versions = (found.get("indexed_with_version"), found.get("indexed_with_extraction_version"))
    if versions != (VERSION, EXTRACTION_VERSION):
        raise _Failed("index_version_mismatch", "The index says it was built by %r with extraction version %r; pinned "
                      "are %s and %s" % (*versions, VERSION, EXTRACTION_VERSION))
    try:
        dirty = json.loads(found.get("indexed_dirty_paths") or "null")
        paths = [path for path in dirty["paths"] if ".codegraph" not in path.split("/")]  # the tool's own directory
        dirty_commit = dirty["commit"]
    except (ValueError, TypeError, KeyError, AttributeError):
        paths, dirty_commit = ["(no record of changed paths)"], None
    if (found.get("index_state") != "complete" or found.get("indexed_at_commit") != head or dirty_commit != head
            or paths):
        raise _Failed("index_not_current", "The index is not a complete index of the commit: state "
                      f"{found.get('index_state')!r}, commit {found.get('indexed_at_commit')!r}, changed paths "
                      f"{paths[:5]} as of commit {dirty_commit!r}")


def _one_file(database):
    """Drop the tool's indexes that call a JSON function (JSON_CALL: some releases of SQLite refuse
    the whole file for one to a reader that does not trust the schema), then fold the write-ahead
    log into the database and leave that mode, on the local disk the index was built on: the
    database is then complete by itself, and reading it writes nothing. The drop comes first, so
    that it is in the one file and in the digest a receipt names that file by."""
    try:
        connection = sqlite3.connect(database, isolation_level=None)
        try:
            defined = connection.execute("SELECT name, sql FROM sqlite_master WHERE type = 'index'").fetchall()
            for name, sql in defined:  # what follows the first parenthesis is what the index is of, and its WHERE
                if isinstance(name, str) and isinstance(sql, str) and JSON_CALL.search(sql.partition("(")[2]):
                    connection.execute('DROP INDEX "%s"' % name.replace('"', '""'))
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
            mode = connection.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            try:
                checked = connection.execute("PRAGMA quick_check").fetchone()[0]
            except sqlite3.Error as error:
                if "no such module" not in str(error):  # a table of a kind this Python's SQLite does not know
                    raise
                checked = "not checked: " + str(error)
        finally:
            connection.close()
    except sqlite3.Error as error:
        raise _Failed("index_failed", f"The index cannot be made one file: {error}") from None
    if str(mode).lower() != "delete" or _side_files(database) or (checked != "ok" and not checked.startswith("not ")):
        raise _Failed("index_failed", f"The index is not one sound file (journal mode {mode}, check {checked})")
    return checked


def _read_as_bound(database):
    """Read the finished index once as the question whether it can be bound reads it
    (understanding._read_index without ``whole``, which understanding.bindable and the scope
    check's index_refusal ask with: the bind's connection, which does not trust the file's
    schema, the tables a bind reads, the list of files held to its shape, the nodes and edges
    counted) and raise _Failed where that reader calls the file unreadable. A build then never
    answers ``ready`` for a file that no reader of the same machine reads, whatever a later
    schema of the tool holds and whatever this Python's SQLite makes of it: before, the build
    answered ``ready``, every bind and every scope check ``index_unreadable``, and building
    again gave the same file. The reader's sentence is passed on; it holds nothing that was read
    from the file.

    The rows of nodes and edges are not read here, on purpose. One of them that a bind does not
    read (a name longer than a bind takes, a line that is no number) makes the bind answer
    ``index_unreadable`` and nobody else: the scope check reads rows by a rule of its own and
    still has its index, and the receipt's registrations still reach the host
    (docs/structure-index.md, the class ``bind_missing``). A build that stored nothing for such
    an index would take both away. An index that is only larger than a bind reads is an index
    all the same, and the bind says so."""
    from . import understanding
    try:
        understanding._read_index(database, whole=False)
    except understanding._IndexRefusal as refusal:
        if refusal.code == "index_unreadable":
            raise _Failed("index_unreadable", "The index was built, and a bind on this machine could not read it. "
                          + refusal.detail) from None


def _contents(database, snapshot, target):
    """What a receipt says of a finished index: its counts, the files of the checkout it has no node
    for, and the registration-like calls that run when a module is imported (a call made by a file
    itself, resolved or not, whose name holds "register" or "REGISTRY"), each with the line as the
    commit has it."""
    connection = open_index(database)
    try:
        counts = {table: connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                  for table in ("files", "nodes", "edges", "unresolved_refs")}
        indexed = {row[0] for row in connection.execute("SELECT DISTINCT file_path FROM nodes")}
        calls = set()
        kinds = ", ".join("'%s'" % kind for kind in REGISTRATION_KINDS)
        for path, line, metadata, name in connection.execute(
                "SELECT source.file_path, edges.line, edges.metadata, target.name FROM edges "
                "JOIN nodes AS source ON source.id = edges.source JOIN nodes AS target ON target.id = edges.target "
                "WHERE source.kind = 'file' AND edges.kind IN (%s)" % kinds):
            try:
                called = json.loads(metadata or "{}").get("refName") or name
            except (ValueError, AttributeError):
                called = name
            calls.add((path, line or 0, str(called)))
        for path, line, called in connection.execute(
                "SELECT nodes.file_path, unresolved_refs.line, unresolved_refs.reference_name FROM unresolved_refs "
                "JOIN nodes ON nodes.id = unresolved_refs.from_node_id "
                "WHERE nodes.kind = 'file' AND unresolved_refs.reference_kind IN (%s)" % kinds):
            calls.add((path, line or 0, str(called)))
    finally:
        connection.close()
    registrations, texts, whole = [], {}, os.path.realpath(target)
    for path, line, called in sorted(calls):
        if not registration_like(called):
            continue
        if path not in texts:
            texts[path] = []
            if os.path.realpath(target / path).startswith(whole + os.sep):  # never through a link that leads out
                try:
                    texts[path] = (target / path).read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    pass
        text = texts[path][line - 1].strip()[:200] if 0 < line <= len(texts[path]) else ""
        registrations.append({"file": _shown(path), "line": line, "call": _shown(called), "text": _shown(text)})
    return counts, sorted(_shown(name) for name in snapshot["files"] if name not in indexed), registrations


def _shown(text):
    """``text`` as a record can hold it: a name of bytes that are no UTF-8 with those bytes spelled out."""
    try:
        return os.fsencode(text).decode("utf-8", "backslashreplace")
    except UnicodeEncodeError:  # no name of a file: a character that stands alone
        return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _home_entries(scratch):
    """What the tool left in its home directory, which must be nothing: the files there, by name."""
    home, found = scratch / "home", []
    for directory, directories, files in os.walk(home):
        linked = [name for name in directories if os.path.islink(os.path.join(directory, name))]
        found += [_shown(os.path.relpath(os.path.join(directory, name), home)) for name in files + linked]
    return sorted(found)[:20]


def _answer(result, entry, reused):
    receipt = entry["receipt"]
    answer = {**result, "status": "ready", "reused": reused, "installed_now": False,
              **{name: entry[name] for name in ("db_path", "receipt_path", "status_path")},
              **{name: receipt.get(name) for name in ("db_sha256", "counts", "confinement", "seconds", "created_at")},
              "source": {name: receipt["source"].get(name) for name in ("git_head", "tree", "content_sha256")},
              "registrations": receipt.get("registrations", [])[:ANSWER_REGISTRATIONS],
              "registration_count": len(receipt.get("registrations", [])),
              "not_indexed": receipt.get("not_indexed", [])[:ANSWER_FILES],
              "not_indexed_count": len(receipt.get("not_indexed", []))}
    warnings = []
    if receipt.get("home_written"):
        warnings.append("codegraph wrote into its home directory, which the pinned version was not seen to do: "
                        + ", ".join(receipt["home_written"]))
    if receipt.get("unparsed_languages"):
        warnings.append("No file of these languages gave a symbol: " + ", ".join(map(str, receipt["unparsed_languages"])))
    if receipt.get("not_copied"):
        warnings.append("Left out of the copy that was indexed (the tool's own files in the commit, links that lead "
                        "out of it): " + ", ".join(receipt["not_copied"][:ANSWER_FILES]))
    if receipt.get("locked_bases"):
        warnings.append("codegraph could not lock its database in " + ", ".join(map(str, receipt["locked_bases"]))
                        + ", which is no local disk to it; the index was built in " + str(receipt.get("base_directory"))
                        + ". Set TMPDIR to a directory on a local disk")
    if warnings:
        answer["warnings"] = warnings
    return answer


class _Locked(_Failed):
    """A start of the tool that ended because it could not lock its database (LOCKED): what a file
    system that is no local disk's makes of it, whatever the machine calls that file system."""


def _build(root, store, tree, head, prefix, snapshot, binding, deadline, result, started):
    """Install the bundle where it is missing, build the index in a scratch directory on the first
    base directory that serves (and once more on the next where the tool could not lock its
    database on the first), and store it: the call's answer."""
    prepared = prepare_codegraph(allow_execution=True, timeout=max(1, deadline - time.monotonic()))
    if prepared["status"] != "ready":
        return {**result, **{name: prepared[name] for name in ("status", "reason", "detail") if name in prepared},
                "next_step": BUILD_NEXT_STEP}
    bundle = Path(prepared["directory"])
    failure_log = store / (tree + ".failed.log")
    for left in store.glob(".building-" + tree + "-*"):  # of a call that was killed: this one holds the tree's lock
        shutil.rmtree(left, ignore_errors=True)
    logs, written, locked, looked = [], [], [], []

    def attempt(base, base_kind, home, entries):
        """One build in a scratch directory of ``base``: the answer of the index it stored. _Failed says
        why there is none (_Locked: the tool could not lock its database there). The scratch directory
        goes whatever happened, after a look into the tool's home directory in it."""
        _remove_stale(home)
        made = Path(tempfile.mkdtemp(dir=home))
        scratch = made.joinpath(*NESTED)
        try:
            for name in ("home", "tmp"):
                (scratch / name).mkdir(parents=True)
            copy, target, left_out = _copy(root, head, prefix, scratch, deadline, entries)
            database = target / ".codegraph" / DATABASE
            from . import check_sandbox
            confined = "sandbox" if check_sandbox.kind() else "environment"

            built = _run(bundle, "init", target, scratch, copy, head, deadline - time.monotonic())
            logs.append("$ codegraph " + " ".join(ARGV["init"]) + " <copy>\n" + _output(built))
            if built["status"] == "timed_out":
                raise _Failed("index_timed_out", "The tool did not finish within the time limit")
            if _does_not_start(built, _command(bundle)):
                raise _Failed("bundle_does_not_start", _tail(built))
            if built["status"] != "passed":
                raise (_Locked if LOCKED in _output(built) else _Failed)("index_failed", _tail(built))
            if not database.is_file() or database.is_symlink():
                raise _Failed("index_failed", "The tool ended without an error and wrote no index")
            said = _run(bundle, "status", target, scratch, copy, head, min(STATUS_SECONDS, deadline - time.monotonic()))
            logs.append("$ codegraph " + " ".join(ARGV["status"]) + " <copy>\n" + _output(said))
            written[:] = _home_entries(scratch)  # after the last start of the tool
            if said["status"] == "timed_out":
                raise _Failed("index_timed_out", "The tool did not say what it built within the time limit")
            status, refused = _status_gate(said)
            if refused is not None:
                raise _Failed(*refused)
            _metadata_gate(database, head)
            checked = _one_file(database)
            try:
                counts, not_indexed, registrations = _contents(database, snapshot, target)
            except (sqlite3.Error, TypeError, ValueError) as error:  # tables, or values in them, that are not an index's
                raise _Failed("index_failed", f"The index cannot be read: {type(error).__name__}: {error}") from None
            _read_as_bound(database)
            receipt = {"schema_version": ENTRY_VERSION, "status": "ready", "tool": "codegraph", "version": VERSION,
                       "extraction_version": EXTRACTION_VERSION, "integrity": prepared["integrity"],
                       "platform": prepared["platform"],
                       "source": {"git_head": head, "tree": tree, "files": binding["files"],
                                  "content_sha256": binding["content_sha256"]},
                       "db_sha256": _sha256(database), "counts": counts, "confinement": confined,
                       "base_directory": str(base), "base_filesystem": base_kind, "locked_bases": list(locked),
                       "quick_check": checked,
                       "home_written": list(written), "not_copied": [_shown(name) for name in left_out],
                       "unparsed_languages": status.get("unparsedLanguages") or [],
                       "not_indexed": not_indexed, "registrations": registrations,
                       "seconds": round(time.monotonic() - started, 3), "created_at": _now()}
            try:
                entry = _store(store, tree, database, receipt, status, logs)
            except (OSError, ValueError) as error:  # a full quota, a state root that cannot be written; a name
                # among the source's files that no record can hold
                raise _Failed("index_failed", f"The index was built and could not be stored in {store}: {error}") from None
            try:
                failure_log.unlink()
            except OSError:
                pass
            return {**_answer(result, entry, False), "installed_now": prepared["installed_now"]}
        except _Failed:
            if not written:
                written[:] = _home_entries(scratch)
            raise
        finally:
            shutil.rmtree(made, ignore_errors=True)

    try:
        entries, size = _listing(root, head, deadline)
        for base, base_kind, home in _local_bases(2 * size + FREE_BYTES, looked):
            place = f"{base} ({base_kind})" if base_kind else str(base)
            try:
                return attempt(base, base_kind, home, entries)
            except _Locked as failed:
                locked.append(place)
                if len(locked) > 1:  # once more, and no more
                    raise _Failed("index_failed", "The tool could not lock its database in %s and in %s: %s"
                                  % (*locked, failed.detail)) from None
                tail = failed.detail
            except _Failed as failed:
                if locked:  # after the failure's own words, which say what went wrong
                    failed.detail = f"{failed.detail} (in {place}, after the tool could not lock its database in {locked[0]})"
                raise
        if locked:
            passed = ". Passed over: " + ", ".join(looked) if looked else ""
            raise _Failed("index_failed", f"The tool could not lock its database in {locked[0]}, and there is no other "
                          f"directory on a local disk to build in: {tail}{passed}")
        raise _Failed("no_local_disk", "No directory on a local disk to build in: set TMPDIR to one. Looked at: "
                      + ", ".join(looked))
    except _Failed as failed:
        answer = _unavailable(result, failed.reason, failed.detail, BUILD_NEXT_STEP)
        if locked:
            answer["locked_bases"] = list(locked)  # whole, whatever the detail had room for
        if written:
            answer["home_written"] = list(written)
        if logs:
            try:
                failure_log.write_text("\n".join(logs), encoding="utf-8", errors="replace")
                answer["log_path"] = str(failure_log)
            except OSError:
                pass
        return answer


def _store(store, tree, database, receipt, status, logs):
    """Put a finished index into the store: a directory under a temporary name, renamed when it is
    whole, with the receipt written last inside it."""
    temporary = store / (".building-" + tree + "-" + uuid.uuid4().hex)
    temporary.mkdir(mode=0o700)
    try:
        shutil.copyfile(database, temporary / DATABASE)
        if _sha256(temporary / DATABASE) != receipt["db_sha256"]:
            raise OSError("The stored index is not the index that was built")
        (temporary / "codegraph.log").write_text("\n".join(logs), encoding="utf-8", errors="replace")
        write_json(temporary / STORE_STATUS, status)
        write_json(temporary / STORE_RECEIPT, receipt)
        _remove(store / tree)  # one that is no longer whole or current
        os.rename(temporary, store / tree)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return {"db_path": str(store / tree / DATABASE), "receipt_path": str(store / tree / STORE_RECEIPT),
            "status_path": str(store / tree / STORE_STATUS), "receipt": receipt}


def build_code_index(path, state_root, allow_execution=False, timeout=600):
    """Build the structure index of the checkout ``path`` at its commit, or find it in the store of
    ``state_root`` (the directory a run's page and review are given, outside the repository).

    Returns ``status: ready`` with ``db_path``, ``receipt_path``, the counts, ``registrations``
    (calls that register something when a module is imported, to read before the manifest is
    written) and ``reused`` (True when the index of this tree was already there: nothing was
    started), or ``status: unavailable`` with a ``reason``. The bundle is installed first when it
    is not there (prepare_codegraph). A second call for the same tree waits for the first and
    returns its index. Raises only for a missing authorization (PermissionError) and a malformed
    argument (ValueError: also a ``path`` that is not there, and a path that cannot be resolved),
    before anything is created.

    Two reasons speak of the checkout, before anything is installed or started.
    ``source_not_clean``: the source check that a bind makes refused it (understanding._clean_source).
    ``source_reason`` is that check's own reason (``source_untracked`` for a file that is in no
    commit, and the others of understanding.NEXT_STEPS), ``detail`` names the file where one file
    is the cause, and ``next_step`` says what to do about a file the caller's own run left behind
    before it goes on without the index; where a review of the checkout is refused as well,
    whatever is selected, it does not offer to go on (INCOMPLETE_NEXT_STEP), and ``detail`` ends
    with what the review is refused for. ``source_unreadable``: nothing was found out about the
    files, because Git is not there, did not answer or failed, the file system gave an error, or
    the commit moved while the checkout was read."""
    if allow_execution is not True:
        raise PermissionError("Building the structure index requires allow_execution=True")
    _timeout(timeout)
    started = time.monotonic()
    deadline = started + timeout
    try:
        root = Path(path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:  # no such path, a loop of links
        raise ValueError(f"The structure index is built for a repository directory: {error}") from None
    if not root.is_dir():
        raise ValueError("The structure index is built for a repository directory")
    try:
        state = Path(state_root).expanduser().resolve()
    except (OSError, RuntimeError) as error:  # a loop of links, a home directory nobody has
        raise ValueError(f"state_root names no directory: {error}") from None
    if state.is_relative_to(root):
        raise ValueError("state_root must be outside the repository: the index holds the original's names")
    result = {"schema_version": 1, "operation": "code_index", "tool": "codegraph", "version": VERSION,
              "extraction_version": EXTRACTION_VERSION, "reused": False}
    from . import understanding
    try:
        snapshot = collect_snapshot(root)
        try:
            binding = understanding._binding(snapshot, understanding._clean_source(root, snapshot))
        except ValueError as refusal:
            # The source check's own refusal, by the reason a bind gives for it. One of them is no finding
            # about the files: Git did not say what the commit holds.
            code = getattr(refusal, "code", "source_unsupported")
            if code == "source_unreadable":
                raise OSError(str(refusal)) from None
            # The step by whether a review of this checkout can start, not by the name of the reason. An
            # untracked file keeps its step, which does not go on either and says what to do about the file.
            seen = "" if code == "source_untracked" else understanding.review_refusal(snapshot)
            return {**_unavailable(result, "source_not_clean", str(refusal) + (": " + seen if seen else ""),
                                   INCOMPLETE_NEXT_STEP if seen or code == "source_not_committed" else SOURCE_NEXT_STEP),
                    "source_reason": code}
        # The source check holds no test, so a link among the tests that leads nowhere stops no build; a review
        # of the checkout is refused for it with every selection, which a ready answer says at once.
        ahead = understanding.review_refusal(snapshot)
        head = snapshot["git_head"]
        prefix = _git(root, deadline, "rev-parse", "--show-prefix").rstrip("/")
        if _git(root, deadline, "rev-parse", "--verify", "HEAD") != head:
            raise OSError("The checkout moved to another commit while it was read")
        tree = _git(root, deadline, "rev-parse", "--verify", head + (":" + prefix if prefix else "^{tree}"))
        top = Path(os.path.realpath(_git(root, deadline, "rev-parse", "--show-toplevel")))
    except _Failed as failed:  # Git did not say where the checkout lies in its repository
        return _unavailable(result, failed.reason, failed.detail, BUILD_NEXT_STEP)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        # Nothing was found out about the files: no git on the PATH, a Git command that did not answer or
        # failed, an error of the file system, a commit that moved meanwhile.
        return _unavailable(result, "source_unreadable", error, BUILD_NEXT_STEP)
    if state.is_relative_to(top):  # the directory asked for may lie in a larger repository
        raise ValueError("state_root must be outside the repository: the index holds the original's names")
    store = state / STORE

    def told(answer):
        if ahead and answer.get("status") == "ready":
            answer["warnings"] = [*answer.get("warnings", []), REVIEW_REFUSED % ahead]
        return answer
    try:
        store.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry = _entry(store / tree, binding)
        if entry is not None:
            return told(_answer(result, entry, True))
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(file_lock(store / (".build-" + tree + ".lock"),
                                              timeout=max(0.0, deadline - time.monotonic())))
            except (FileLocksUnsupported, TimeoutError, ImportError) as error:  # ImportError: no fcntl here
                return _unavailable(result, "lock_unavailable", error, BUILD_NEXT_STEP)
            entry = _entry(store / tree, binding)  # of the call this one waited for
            if entry is not None:
                return told(_answer(result, entry, True))
            return told(_build(root, store, tree, head, prefix, snapshot, binding, deadline, result, started))
    except OSError as error:  # a state root or a scratch directory that cannot be written
        return _unavailable(result, "index_failed", f"The index could not be built or stored: {error}", BUILD_NEXT_STEP)
