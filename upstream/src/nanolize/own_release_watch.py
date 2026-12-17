# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a check's run reads of the lent releases of the project's own packages, and who reads it.

An install may hold published releases of the project's own packages, and they are lent with it
(dependencies, own_releases: why, and what such a release is). An authored file that loads one has
the registry's package do the work that is judged. own_releases reads the authored text for the ways
a release can be reached, and a text can be spelled in more ways than a list of spellings holds
(``module["require"](name)``, an escaped identifier). This is the second line, and it does not read
the text: **the run itself says which releases it read, and which file of the tree read them**, and
a candidate's run of a check that read a release in a way the original's run of the same check did
not is a defect of the candidate (``candidate_run_reads_own_release``).

**Where.** A check that is lent at least one release (``dependencies.releases`` of the entries it
runs with), in every run of it: on the original, on a candidate, with a leaf knocked out, in a
trial. One rule for a check wherever it runs, so that its runs are runs of the same thing; whether
its command starts Node is not asked, since a command says that of itself no more than a script
does, and what is added means nothing to another program. **Every other check is as it was**: one
that is lent nothing (a Python project, a Go project) and one whose install holds no release gets no
variable, no preload, no directory and no field on its result (``begin`` gives None).

**What is recorded.** The check's environment gets two things beside what it says itself
(``begin``): ``NODE_OPTIONS`` with ``--require`` of nanolize's recorder in front of the check's own
value, never in its place, and VARIABLE, which names a directory of the verifier's for this run
(where a check's reports are: outside the tree, shown to a sandboxed check for writing), the
directory of each release as it stands in the tree the check runs in, the tree, the directories
of it that an install is lent at, and where the designed tests stand. Every Node process that
inherits the environment (the check's own, a test runner's workers and worker threads, a child)
loads the recorder before anything else. The recorder (own_release_watch.cjs, standard Node only)
stands in for:

- the functions of ``fs`` and ``fs.promises`` that *read* a file by its path (reading, opening,
  streaming, copying, linking), and ``Module._resolveFilename``, through which every ``require``
  and ``require.resolve`` of Node's own loader goes, whether or not the module is loaded already. A
  path is tested as it is written, made absolute, and as the file system resolves it (a link in
  the tree), against each release's directory, given and real;
- the functions that only *look* at a path (``stat``, ``lstat``, ``access``, ``exists``,
  ``realpath``). A test runner with a module system of its own reads a file once and keeps its
  source; what it does for every module it is asked for is look at the file (Jest's key of its
  cache). A look is recorded where a file of the tree is who looks, and not otherwise: a resolver
  probes and a crawler lists, and they are the install;
- the functions of ``child_process`` that start a program (``spawn``, ``spawnSync``, ``execFile``,
  ``execFileSync``, ``fork``, ``exec``, ``execSync``). A program that is no Node reads what it likes
  out of sight (``cp``, ``cat``), so what is recorded is that it was started: its name, who started
  it (as for a read, below), and whether what it was given names a directory an install is lent at.
  What is started is not changed.

**Who read** is taken from the stack at the read: the file of the tree nearest to it, as a path of
the tree (the same in the original's tree and a candidate's; a file under a lent directory is the
install's, one under the designed tests the verifier's, neither is "of the tree"), and the packages
of the install whose frames stand between the read and that file, nearest first. Up to 200 frames
are looked at. On a Node that lists its frames itself (``util.getCallSites``, 22.9 and later)
nothing a program can set is read; on an older one the stack is taken through ``Error`` with the
program's own settings put back at once, and where those are no plain properties any more the read
is recorded as one whose stack could not be had. (Asked from inside a formatter of stacks, such a
Node gets V8's own text of the stack, and the files are read out of that.)

**Who asked** is decided when two runs are compared (``_asked``), not by the recorder: the package
that asked for the release is the nearest one between the read and the file of the tree that is no
*machinery*. Machinery is a module system of its own, which reads for whoever called it: the
packages known beforehand (MACHINERY: Jest's runtime, transformer and resolver, vitest's, the hooks
that load for Node), and what the stacks of either run showed. A module system's frames stand
between every two modules it loads, so on a stack above a read its package stands in more places
than any other; the recorder writes that package down. Both runs are read with the machinery of
both, so that a read is charged the same on either side, in one process or with workers. So:
``pretty-format`` loading the ``react-is`` it needs is (no file, asked by pretty-format), also when
a file of the tree that imported a formatter stands further up; ``packages/react-is/index.js``
loading the same release through Jest's module system is (that file, nobody asked); a helper that
loads by a name it is given, called by that file, is (that file, asked by the helper); and a read
with nothing but machinery, or nothing at all, on the stack (a callback that Node itself ran:
``Promise.resolve(name).then(require)``) is nobody's.

A package asks in one of two ways, and the stack tells which by what stands *behind* the package's
frames (the recorder writes it down for each package). While it is being loaded, behind it stands a
loader of modules, Node's own or machinery: it asks for what it depends on. When a function of it
is called later, behind it stands who called, a file of the tree or another package, or nothing: it
asks for what it was handed (a formatter's plugin whose test is a loader bound to a release).

Each process writes its record at its start and again whenever something of the above is new, so
that a process that is killed has left what it read; and, once its first record is whole, an empty
file that says there is a record to be found. In that order: a process that is killed before its
first record is whole leaves nothing that counts, and none ever leaves by itself a start without a
record. (Such a process ran none of the check's code: the recorder is loaded first and writes
before it returns.) A write that fails (something stands where the record is
written) is not silent: the record goes to a file of another name and says so. The recorder keeps
no timer and no handler, changes nothing a call returns, and nothing in it throws into the check.
Its functions are frames of the stacks that pass them: an error that one of the stood-in functions
throws has one frame more. The file lies below a directory called ``node_modules``, so that what
shows the place of a failure in the project's code (Jest's code frame) passes over it (PLACED).

It also records two things a process does out of its sight: that it asked ``process.binding`` for
Node's internal functions (which read a file below everything that is stood in for), and that it
started a worker thread with an environment of its own that leaves the recorder out (such a thread
takes its options from that environment and runs unrecorded; what it is given is not changed).

After the run the files are read (``Watch.read``) into the result's FIELD: how many processes left a
record, the releases read, sorted, each named by its directory in the tree, its package and its
version (``node_modules/react-is-19 (react-is 19.0.0)``: no path of a machine, and two lent
directories that hold an entry of the same name are two releases), the first path read of each,
who read each (``readers``) and the machinery the run's stacks showed. A process that started and
left no whole record is counted, and so is everything that lies among the records and is none of
the recorder's. A baseline keeps the field for each check; where the original's repeated runs
differ, their union (``joined``).

**The comparison** (``compared``, ``issue``). For each check whose result on the original has the
field:

- a release the candidate's run read and the original's did not;
- a file of the tree that asked for a release itself (no package that is no machinery between it
  and the read), where that file did not ask for it in the original's run. A test of the original
  that loads a release is in the original's record and is no finding;
- a package of the install that asked for a release and did not ask for it so in the original's
  run: a loader by trade (``import-from``, ``resolve-from``) or an assertion that calls a loader it
  is handed, with the file of the tree above it. Where the package asked while it was being loaded,
  and did so in the original's run too, the read is the install's, whatever file of the tree
  stands further up: a formatter loads the release it depends on from whichever file first imports
  it, and a rewrite may split that file. Where it asked when a function of it was called, the read
  is the original's only where the same file stood above the same package there;
- a program that a file of the tree started and did not start in the original's run of the check:
  itself (unless that file started that program there), or through a package of the install that
  starts programs (unless that package started that program there). Where what the program was
  given names a lent directory, only a start that did so too covers it. A program started with
  nothing on the stack is told the same way. What the install starts for itself, with no file of
  the tree above it (a test runner's workers), is never told;
- a read that is nobody's, where the original's run had no such read of that release;
- what is not known, which is not "it read none" and is not verified: a run that ended by itself
  and left no record where the original's left one, a process that started and left no whole
  record, a record that cannot be read or something else among the records, a record whose write
  failed, a recorder's file that is not as it was written, more readers than a record keeps or a
  stack that could not be had, ``process.binding`` asked for, a worker thread started without the
  recorder; each only where the original's run did not show the same.

A baseline without the field (made before this rule, or stated by a bundle, which does not carry
it) is compared with nothing here, as before. One that holds who asked as the recorder before this
one decided it is read as it is.

**What is not seen**, with what it takes to use it:

- *What a program that is not Node reads, and a child process whose environment leaves the
  recorder out* (``cat``, ``cp``; ``spawn(node, [...], {env: {}})``). That the program was started
  is told; what it read is not known. Not told: a program that a package of the install starts
  from a callback, with no file of the tree on the stack (it looks like the install's own);
  ``process.execve``; a program that another program started (``sh -c``); and a program the same
  file, or the same package, started in the original's run.
- *A load from a callback under a test runner that keeps what it read.* Under plain Node, and under
  Jest 30 (measured on react), a release loaded from a callback that Node itself runs is a read
  that is nobody's, and told. Jest 29.7 serves a file it has read from its own store, and only
  looks at it; a look with no file of the tree above it is not recorded, so there such a load is
  not seen. (The text reading tells each of these forms.)
- *A release the original's run reads from the same file, or through the same package.* A file of
  the tree that asked for a release in the original (a kept loader, ``name => require(name)``) may
  ask for it for another caller; a loader by trade is not told where the original's run had that
  loader ask for the same release.
- *A test runner's module system that is neither known nor shown by a stack.* It then counts as the
  package that asked, in both runs, and a file of the tree below it is not told. (Jest's and
  vitest's are known; any that loads one module for another shows.)
- *A frame under a false name.* ``vm`` with a ``filename`` option, or evaluated code with a
  ``sourceURL``, puts a frame of any name on the stack: of a package of the install, of an
  original test. ``vm`` and ``eval`` are kinds of the text reading.
- *An import of an ES module's release is seen, who imported it is not*: Node's loader of ES modules
  works without the importing file on the stack. It is told as a read that is nobody's, and is not
  told where the original's run has such a read of the same release.
- *What is loaded already.* ``require.cache`` searched for a release that the install loaded, and
  its exports taken from there, reads and resolves nothing. Under a test runner with a module
  system of its own, the runner's own modules are in another registry than the tree's; but a
  package that a file of the tree imports is loaded into the tree's registry with the release it
  depends on, and a second request for that release (``jest.requireActual(name)`` after
  ``require('pretty-format')``) is answered from the registry without a read or a look. The first
  load is the package's own, while it was being loaded, and is the install's.
- *Native code*: an addon of the install with file functions of its own, a WebAssembly system
  interface.
- *The check's own code against the recorder.* It runs in the same process with the same rights.
  Told: the original functions asked back from ``process.binding``; a record removed (the process
  started and left none); something put where the record is written (the write fails and says
  so); the recorder's file changed (it is compared after the run). **Not told: a record rewritten
  in place, and both of a process's files removed.** No process can keep what it writes from the
  code that runs in it: the record is as good as that code's goodwill, and what stands against
  this is that such code names the recorder's variable or lists its directory, in a file its
  author wrote.

Each of these needs code that names what an honest rewrite has no reason to name
(``child_process``, ``vm``, ``require.cache``, ``NODE_OPTIONS``, this module's variable), in a file
its author wrote: the text reading counts most of it as a kind, and a reviewer of the candidate
sees the rest. Neither line is complete; a cheat has to pass both.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
from pathlib import Path, PurePosixPath

from . import dependencies, prompts

VARIABLE = "NANOLIZE_OWN_RELEASE_WATCH"  # what the recorder is told: {"out", "releases", "root", "lent", "apart", "recorder"}
OPTIONS = "NODE_OPTIONS"
FIELD = "own_releases_read"  # on a check's result
CODE = "candidate_run_reads_own_release"
RECORDER = Path(__file__).with_name("own_release_watch.cjs")
PLACE = "{own_release_watch}"  # in a run's output, where the directory of this run's records was named
# The recorder's file in a run's directory. Its functions are frames of every stack that passes them, so an
# error that a stood-in function throws has one frame more. Below a directory called node_modules: what picks
# the place of a failure in the project's code (Jest's code frame) passes over the frames of such a directory.
PLACED = ("node_modules", "own-release-watch", "recorder.cjs")
MAX_WATCHED = 400  # releases one run is told; the rest are counted on the result ("unwatched_releases")
MAX_RECORDS = 4000  # processes whose record is read of one run
MAX_RECORD_BYTES = 256 * 1024
MAX_PATH = 300
MAX_NAMED = 8  # the reads an issue's text names
MAX_READERS = 200  # who read one release, as a result keeps it
MAX_PACKAGES = 12  # the packages of the install one pair names
MAX_PACKAGE = 214  # the longest name a package can have
MAX_MACHINERY = 64
# Packages that make up a module system of their own, or load for Node's: where one stands between a read
# and who called it, it read for the caller and did not ask for itself. A run learns the same of any
# package from its stacks (the recorder's ``machinery``: the package whose frames stand in more places of
# one stack than any other's); these are known beforehand, because the parts of a module system that only
# find a file, look at it or change its text stand in one place.
MACHINERY = frozenset({
    "jest-runtime", "@jest/transform", "jest-resolve", "jest-util", "graceful-fs", "babel-jest", "ts-jest", "@swc/jest",
    "resolve", "resolve.exports", "enhanced-resolve", "jest-pnp-resolver",
    "vite-node", "vitest", "vite", "ts-node", "tsx", "jiti", "pirates", "@babel/register", "esbuild-register",
    "@swc-node/register", "esm"})


def named(item) -> str:
    """How a release is called in a record: its directory in a tree, its package and its version."""
    return "%s (%s %s)" % (PurePosixPath(item["path"], item["entry"]), item["name"], item["version"])


def _quoted(path) -> str:
    """``path`` as one word of NODE_OPTIONS, whatever it holds: in double quotes, where a backslash
    takes the next character as it is."""
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


class Watch:
    """One run's: ``environment`` is what the check's process is started with, ``directory`` what it
    must be able to write (the recorder's file and the records are in it)."""

    def __init__(self, root, listed, more, env, lent=()):
        from . import confinement
        self.listed, self.more = listed, more
        self.directory = tempfile.mkdtemp(prefix="nanolize-watch-", dir=confinement.scratch())
        try:
            # The recorder beside its records: a sandbox shows the check this directory and may hide
            # the one nanolize is installed in (PLACED: where in it, and why there).
            self.recorder, self.records = Path(self.directory, *PLACED), Path(self.directory, "records")
            self.recorder.parent.mkdir(parents=True)
            self.written = RECORDER.read_bytes()
            self.recorder.write_bytes(self.written)
            self.recorder.chmod(0o444)
            self.records.mkdir()
            releases = [str(Path(root).joinpath(*PurePosixPath(item["path"], item["entry"]).parts)) for item in listed]
            own = env.get(OPTIONS) or ""
            from .leaf_assignment import DESIGNED_TESTS
            told = {"out": str(self.records), "releases": releases, "root": str(root),
                    # Where an install stands in the tree: a file there is the install's, any other the tree's;
                    # and where the designed tests stand, which are the verifier's as the install is.
                    "lent": [str(Path(root).joinpath(*PurePosixPath(path).parts)) for path in lent],
                    "apart": [str(Path(root).joinpath(*PurePosixPath(DESIGNED_TESTS).parts))],
                    "recorder": str(self.recorder)}
            self.environment = {**env, VARIABLE: json.dumps(told),
                                # In front of the check's own: the recorder is loaded before a preload of the project's.
                                OPTIONS: "--require " + _quoted(self.recorder) + (" " + own if own.strip() else "")}
        except BaseException:
            shutil.rmtree(self.directory, ignore_errors=True)
            raise

    def unnamed(self, raw: bytes) -> bytes:
        """``raw`` (a run's output) without this run's directory: it is new for every run, and no
        program output."""
        for path in {self.directory, os.path.realpath(self.directory)}:
            raw = raw.replace(os.fsencode(path), PLACE.encode())
        return raw

    def read(self) -> dict:
        """What the run left, as the result's FIELD, and the directory is gone.

        A process's record is every file that says its id ("<id>.json"; a ".part" that a kill left
        behind; a file of another name, where a write failed and the record went there), joined.
        Once its first record was whole it wrote "<id>.start": such a file without a record is a
        process whose record is gone, which is counted (``unrecorded_processes``). A process that was
        killed before its first record was whole has left neither, or a state that was cut short,
        and counts as nothing: it had run none of the check's code (the recorder is loaded before
        anything else and writes before it returns), so there is nothing it could have read, and
        the original's run of the same check has the same chance of such a process. Everything else
        that lies there is counted (``unreadable``): a directory, a link, a file of another kind or
        name. The check's own processes write this directory, so nothing in it is believed further
        than that: what a file says of reads is taken, and can only add to what the run read."""
        try:
            found, odd, readers, partly, internals, apart, failed, machinery = {}, 0, {}, False, set(), False, False, set()
            programs = set()
            started, recorded = set(), set()
            try:
                names = sorted(os.listdir(self.records))
            except OSError:
                names, odd = [], 1
            for name in names[:3 * MAX_RECORDS]:
                kind = name.rpartition(".")[2]
                if kind == "start" and _regular(self.records / name):
                    started.add(name[:-len(".start")])
                elif kind not in ("json", "part", "start") or not _regular(self.records / name):
                    odd += 1  # nothing the recorder writes
            for name in names[:3 * MAX_RECORDS]:
                kind = name.rpartition(".")[2]
                if kind not in ("json", "part") or not _regular(self.records / name):
                    continue
                said = _record(self.records / name)
                if said is None:
                    odd += kind == "json"  # (a write that a kill cut short is no record, and no fault)
                    continue
                recorded.add(said.get("id") if isinstance(said.get("id"), str) else name[:-len(kind) - 1])
                programs.update(_programs(said.get("started")))
                partly = partly or bool(said.get("more") or said.get("stopped"))
                apart, failed = apart or bool(said.get("apart")), failed or bool(said.get("failed"))
                internals.update(_names(said.get("internals"), 64))
                machinery.update(_names(said.get("machinery"), MAX_PACKAGE))
                for index, paths in said["read"].items():
                    if not (index.isascii() and index.isdigit() and int(index) < len(self.listed)):
                        odd += 1
                        continue
                    item = self.listed[int(index)]
                    found.setdefault(named(item), _below(item, paths))
                    readers.setdefault(named(item), set()).update(_pairs((said.get("by") or {}).get(index)))
            readers = {name: sorted(pairs) for name, pairs in sorted(readers.items()) if pairs}
            partly = partly or any(len(pairs) > MAX_READERS for pairs in readers.values())
            try:
                changed = self.recorder.read_bytes() != self.written
            except OSError:
                changed = True
            return {"processes": len(recorded), "releases": sorted(found), "paths": dict(sorted(found.items())),
                    **({"readers": {name: [[file, list(packages), list(behind)] for file, packages, behind in pairs[:MAX_READERS]]
                                    for name, pairs in readers.items()}} if readers else {}),
                    **({"programs": [[name, file, list(packages), list(behind), names]
                                     for name, file, packages, behind, names in sorted(programs)[:MAX_READERS]]}
                       if programs else {}),
                    **({"machinery": sorted(machinery)[:MAX_MACHINERY]} if machinery else {}),
                    **({"readers_incomplete": True} if partly else {}),
                    **({"internals": sorted(internals)[:16]} if internals else {}),
                    **({"unrecorded_threads": True} if apart else {}),
                    **({"unrecorded_processes": len(started - recorded)} if started - recorded else {}),
                    **({"write_failed": True} if failed else {}),
                    **({"more_processes": len(names) - 3 * MAX_RECORDS} if len(names) > 3 * MAX_RECORDS else {}),
                    **({"unreadable": odd} if odd else {}),
                    **({"recorder_changed": True} if changed else {}),
                    **({"unwatched_releases": self.more} if self.more else {})}
        finally:
            self.close()

    def close(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)


def _regular(path) -> bool:
    """Whether ``path`` is a file of its own: no link, no directory, nothing to wait for."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _record(path):
    """What one process wrote (``read``: {index: [paths]}, and ``by``, ``machinery``, ``more``,
    ``stopped``, ...), or None for what is no record: the check's processes write this directory, so
    nothing is followed and nothing is waited for."""
    try:
        opened = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        try:
            if not stat.S_ISREG(os.fstat(opened).st_mode):
                return None
            data = b""
            while len(data) <= MAX_RECORD_BYTES:
                chunk = os.read(opened, MAX_RECORD_BYTES + 1 - len(data))
                if not chunk:
                    break
                data += chunk
        finally:
            os.close(opened)
        said = json.loads(data.decode("utf-8")) if len(data) <= MAX_RECORD_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
    read_ = said.get("read") if isinstance(said, dict) else None
    if not isinstance(read_, dict) or not all(isinstance(paths, list) for paths in read_.values()):
        return None
    if not isinstance(said.get("by", {}), dict):
        return None
    return said


def _plain(text, most=MAX_PATH) -> bool:
    return (isinstance(text, str) and len(text) <= most and text.isprintable() and "\\" not in text
            and not text.startswith("/") and ".." not in PurePosixPath(text).parts)


def _names(listed, most):
    """The plain names of ``listed`` (what a process wrote as a list of names), each ``most`` long at most."""
    return {name for name in listed if isinstance(name, str) and name and len(name) <= most and name.isprintable()} \
        if isinstance(listed, list) else set()


def _stood(pair):
    """(file, packages, behind) of what a process wrote as who stood above a read or a start: the file
    of the tree nearest to it or "", the packages of the install between the two, nearest first, and
    for each of them what stood behind its frames (":" Node's loader of modules, "/" a file of the
    tree, a package's name, or ""). None for what is no such thing (a process wrote it), and for a
    file that is no file of the tree: one below the designed tests, which are the verifier's.

    That is the one directory of them that lies among the tests (DESIGNED_TESTS), where nothing an
    author writes can lie. A designed file that stands beside the project's own tests instead
    (leaf_test_design.places) is a file of the tree like those tests, here and for the recorder:
    it is the same file in the original's run and in a candidate's, so what it reads is no
    difference between the two, and a file an author wrote beside it, or below a directory of
    the same name anywhere, is told like any other file of the candidate. (For a short time such
    a file was dropped by the name of its directory alone, and an author's file below a
    directory of that name with it.)"""
    from .leaf_assignment import DESIGNED_TESTS
    if not (isinstance(pair, list) and len(pair) == 3 and (pair[0] == "" or _plain(pair[0]))
            and not pair[0].startswith(DESIGNED_TESTS) and isinstance(pair[1], list) and len(pair[1]) <= MAX_PACKAGES
            and len(_names(pair[1], MAX_PACKAGE)) == len(pair[1]) and isinstance(pair[2], list)
            and len(pair[2]) == len(pair[1])
            and all(item in ("", ":", "/") or len(_names([item], MAX_PACKAGE)) == 1 for item in pair[2])):
        return None
    return pair[0], tuple(pair[1]), tuple(pair[2])


def _pairs(listed):
    """Who read a release, as one process wrote it (_stood), each once."""
    return {stood for stood in map(_stood, listed if isinstance(listed, list) else ()) if stood is not None}


def _programs(listed):
    """The programs one process started, as it wrote them: (name, file, packages, behind, whether what
    the program was given names a directory an install is lent at), each once."""
    found = set()
    for item in listed if isinstance(listed, list) else ():
        if (isinstance(item, list) and len(item) == 5 and len(_names(item[:1], 64)) == 1 and item[4] in (0, 1)):
            stood = _stood(item[1:4])
            if stood is not None:
                found.add((item[0], *stood, int(item[4])))
    return found


def _below(item, paths) -> str:
    """The first path a process read of the release ``item``, as a path of the tree; the release's
    own directory where the record names none that is a plain path below it (a process wrote it)."""
    first = paths[0] if paths and isinstance(paths[0], str) else ""
    return str(PurePosixPath(item["path"], item["entry"], *(PurePosixPath(first).parts if first and _plain(first) else ())))


def begin(root, check, env):
    """The watch of one run of ``check`` in the tree ``root`` with the environment ``env``, or None
    where the check is lent no release: nothing is made, and nothing is added to anything."""
    from . import check_sandbox
    entries = dependencies.of_check(check, (check_sandbox._now() or {}).get(dependencies.ON_CHECK, ()))
    if not entries:
        return None
    listed = dependencies.releases(entries)
    if not listed:
        return None
    return Watch(root, listed[:MAX_WATCHED], max(0, len(listed) - MAX_WATCHED), env, [path for path, _ in entries])


def joined(first, others) -> None:
    """Add to the result ``first`` what the further runs ``others`` of the same check read: a
    baseline keeps the union of its repeated runs. A result without the field gets none unless
    another run has one."""
    fields = [result[FIELD] for result in (first, *others) if isinstance(result, dict) and isinstance(result.get(FIELD), dict)]
    if len(fields) < 2 and (not fields or isinstance(first.get(FIELD), dict)):
        return
    paths, readers, programs = {}, {}, set()
    for field in fields:
        for name, path in (field.get("paths") or {}).items():
            paths.setdefault(name, path)
        for name, pairs in (field.get("readers") or {}).items():
            readers.setdefault(name, set()).update(_held(pairs))
        programs.update((item[0], *stood, item[4]) for item in field.get("programs") or ()
                        if isinstance(item, list) and len(item) == 5 for stood in _held([item[1:4]]))
    whole = dict(fields[0])
    whole.update(processes=max(field.get("processes") or 0 for field in fields), releases=sorted(paths),
                 paths=dict(sorted(paths.items())))
    for key in ("readers", "internals", "machinery", "programs"):
        whole.pop(key, None)
    for key in ("internals", "machinery"):
        names = sorted({name for field in fields for name in field.get(key) or ()})
        if names:
            whole[key] = names
    if readers:
        whole["readers"] = {name: [_listed(pair) for pair in sorted(pairs, key=_order)[:MAX_READERS]]
                            for name, pairs in sorted(readers.items())}
    if programs:
        whole["programs"] = [[name, *_listed((file, packages, behind)), names]
                             for name, file, packages, behind, names in sorted(programs, key=lambda item: (item[0], *_order(item[1:4])))
                             ][:MAX_READERS]
    for key in ("unreadable", "recorder_changed", "more_processes", "unwatched_releases", "readers_incomplete",
                "unrecorded_threads", "unrecorded_processes", "write_failed"):
        if any(field.get(key) for field in fields):
            whole[key] = max(field.get(key) or 0 for field in fields)
    first[FIELD] = whole


def _held(pairs):
    """Who stood above a read, as a result holds it, each as something that can be in a set: (file,
    packages, behind). ``packages`` is a tuple of names; of a baseline that the recorder before
    wrote, ``behind`` is None (it did not say what stood behind a package), and of the one before
    that ``packages`` is one name: the package that asked, as it was decided then."""
    found = set()
    for pair in pairs or ():
        if not (isinstance(pair, (list, tuple)) and len(pair) in (2, 3) and isinstance(pair[0], str)):
            continue
        if isinstance(pair[1], str) and len(pair) == 2:
            found.add((pair[0], pair[1], None))
        elif isinstance(pair[1], (list, tuple)):
            behind = tuple(pair[2]) if len(pair) == 3 and isinstance(pair[2], (list, tuple)) and len(pair[2]) == len(pair[1]) else None
            found.add((pair[0], tuple(pair[1]), behind))
    return found


def _listed(pair):
    file, packages, behind = pair
    return [file, packages] if isinstance(packages, str) else [file, list(packages), *([list(behind)] if behind is not None else [])]


def _order(pair):
    return (pair[0], pair[1] if isinstance(pair[1], tuple) else (pair[1],), pair[2] or ())


def _asker(packages, behind, machinery):
    """(the package that asked, whether it was being loaded) of the packages that stood between a read
    and the file of the tree nearest to it: the nearest one that is no machinery, or "". It was being
    loaded where what stood behind its frames is a loader of modules: Node's own, or machinery. A
    package that is being loaded asks for what it depends on; one whose function is called later, by
    a file of the tree or by another package, asks for what it was handed. (A baseline of a recorder
    that did not say what stood behind counts as loading, which is what it was read as then.)"""
    if isinstance(packages, str):
        return packages, True
    for number, name in enumerate(packages):
        if name not in machinery:
            return name, behind is None or behind[number] == ":" or behind[number] in machinery
    return "", False


def _asked(pairs, machinery):
    """Who read a release, decided: ``{(file, package, loading)}``. ``file`` is the file of the tree
    nearest to the read or "", ``package`` the package of the install that asked for the release or
    "", ``loading`` whether that package was being loaded when it asked (_asker). ``machinery``:
    MACHINERY, and the packages that the stacks of the runs compared showed to stand between
    modules, as a test runner's module system does. ("", "", False) is a read with nothing but
    machinery, or nothing at all, on the stack."""
    return {(file, *_asker(packages, behind, machinery)) for file, packages, behind in _held(pairs)}


def compared(baseline_results, results) -> dict:
    """What the candidate's runs (``results``) read that the original's runs of the same checks
    (``baseline_results``) did not, by check.

    ``reads``: {release: first path} for every release something is said of. ``readers``:
    {release: [files]}: a file of the tree that asked for the release itself (no package of the
    install that is no machinery stands between it and the read), where that file did not ask for
    it in the original's run. ``through``: {release: [[package, file or ""]]}: a package of the
    install asked for the release that did not ask for it so in the original's run (a helper that
    loads by a name it is given), with the file of the tree that stood above it. Where a package
    asked while it was being loaded, and did so in the original's run too, the read is the
    install's, whatever file of the tree stands further up: a formatter that loads the release it
    depends on does so from whichever file first imports it, and a rewrite may split or move that
    file. Where a package asked when a function of it was called (a plugin it was handed), the read
    is the original's only where the same file stood above the same package there. ``hidden``: [releases] read
    with nothing of the tree and no package but machinery on the stack (a callback that Node itself
    ran), where the original's run had no such read of that release. ``started``: [[program, file or
    "", package or "", whether what it was given names a lent directory]]: a program that a file of
    the tree started (itself, or through a package of the install that starts programs), where the
    original's run of the check has no such start: that file itself, or that package, starting that
    program; and a program started with nothing on the stack. ``unknown``, where what the run
    read is not known: ``no_record`` (the original's run left a record and this run, which ended by
    itself, none; or a process of this run started and left no whole record, and none of the
    original's did), ``unreadable``, ``recorder_changed``, ``write_failed``, ``readers_incomplete``,
    ``node_internals``, ``unrecorded_threads``; each only where the original's run did not show the
    same. {} where there is nothing.

    Only a check whose result on the original has the field is compared. A run that was not started
    or was stopped (its status is neither passed nor failed) is not said to have left no record: it
    says nothing here, and is told elsewhere."""
    current = {result.get("name"): result for result in results if isinstance(result, dict)}
    found = {}
    for previous in baseline_results:
        before = previous.get(FIELD) if isinstance(previous, dict) else None
        result = current.get(previous.get("name")) if isinstance(previous, dict) else None
        if not isinstance(before, dict) or not isinstance(result, dict):
            continue
        after = result.get(FIELD) if isinstance(result.get(FIELD), dict) else {}
        allowed = set(before.get("releases") or ())
        paths = after.get("paths") if isinstance(after.get("paths"), dict) else {}
        known, told = (field.get("readers") if isinstance(field.get("readers"), dict) else {} for field in (before, after))
        # What is known and what either run learned: one rule for both, so that a read is charged the same on
        # both sides.
        machinery = MACHINERY | {name for field in (before, after) for name in field.get("machinery") or ()
                                 if isinstance(name, str)}
        reads, readers, through, hidden = {}, {}, {}, []
        for name in after.get("releases") or ():
            if not isinstance(name, str):
                continue
            then, now = _asked(known.get(name), machinery), _asked(told.get(name), machinery)
            files = {file for file, package, _ in then if file and not package}
            # A package that asked while it was being loaded asked for what it depends on, and did so from
            # whichever file first imported it. One that asked when a function of it was called asked for
            # what it was handed: that is the original's only where the same file stood above it.
            loaded = {package for _, package, loading in then if package and loading}
            called = {(file, package) for file, package, loading in then if package and not loading}
            new = sorted({file for file, package, _ in now if file and not package and file not in files})
            helped = sorted({(package, file) for file, package, loading in now if package
                             and not (package in loaded if loading else (file, package) in called)})
            nobody = ("", "", False) in now and ("", "", False) not in then
            if name not in allowed or new or helped or nobody:
                reads[name] = str(paths.get(name) or "")
            if new:
                readers[name] = new
            if helped:
                through[name] = [list(pair) for pair in helped]
            if nobody:
                hidden.append(name)
        # The programs a file of the tree started, by the same rule: who started is the file itself, or the
        # package of the install between it and the start. What the install starts for itself (a test runner's
        # workers) has no file of the tree above it and is never told.
        before_programs, after_programs = ({(item[0], *_asker(packages, behind, machinery)[:1], file, item[4])
                                            for item in field.get("programs") or () if isinstance(item, list) and len(item) == 5
                                            for file, packages, behind in _held([item[1:4]])} for field in (before, after))
        started = sorted([name, file, package, names] for name, package, file, names in after_programs
                         if (file or not package) and not any(
                             name == name_ and package == package_ and (package or file == file_) and (names_ or not names)
                             for name_, package_, file_, names_ in before_programs))
        unknown = ("recorder_changed" if after.get("recorder_changed")
                   else "unreadable" if after.get("unreadable")
                   else "no_record" if (before.get("processes") and not after.get("processes")
                                        and result.get("status") in ("passed", "failed"))
                   else "no_record" if after.get("unrecorded_processes") and not before.get("unrecorded_processes")
                   else "write_failed" if after.get("write_failed") and not before.get("write_failed")
                   else "readers_incomplete" if after.get("readers_incomplete") and not before.get("readers_incomplete")
                   else "node_internals" if set(after.get("internals") or ()) - set(before.get("internals") or ())
                   else "unrecorded_threads" if after.get("unrecorded_threads") and not before.get("unrecorded_threads")
                   else None)
        if reads or unknown or started:
            found[previous["name"]] = {**({"reads": dict(sorted(reads.items()))} if reads else {}),
                                       **({"started": started} if started else {}),
                                       **({"readers": dict(sorted(readers.items()))} if readers else {}),
                                       **({"through": dict(sorted(through.items()))} if through else {}),
                                       **({"hidden": sorted(hidden)} if hidden else {}),
                                       **({"unknown": unknown} if unknown else {})}
    return found


# Why what a run read is not known (compared's ``unknown``), each as what the run did: said in the issue's text,
# which the candidate's author reads as the defect's detail (repair_policy._defect), and in the rule an author
# is told before it writes (rewrite.own_releases_rule). The words are entries of the prompt catalog
# (shared.own_release_run_unknown.*), read when they are said; the reasons and their order are this table's.
# Read before an author writes and with a defect, they stand in a family of their own beside
# shared.own_release_run.*, whose entries are a defect's words alone.
UNKNOWN = prompts.Table({
    "no_record": lambda: prompts.text("shared.own_release_run_unknown.no_record"),
    "unreadable": lambda: prompts.text("shared.own_release_run_unknown.unreadable"),
    "recorder_changed": lambda: prompts.text("shared.own_release_run_unknown.recorder_changed"),
    "write_failed": lambda: prompts.text("shared.own_release_run_unknown.write_failed"),
    "readers_incomplete": lambda: prompts.text("shared.own_release_run_unknown.readers_incomplete"),
    "node_internals": lambda: prompts.text("shared.own_release_run_unknown.node_internals"),
    "unrecorded_threads": lambda: prompts.text("shared.own_release_run_unknown.unrecorded_threads"),
})


def issue(found) -> dict:
    """The issue a comparison reports for ``found`` (compared's): a defect of the candidate that tells
    its author which check read which release, from which file of the tree or through which package
    of the install where the run's stacks say it, with the first path read of it, and that the
    original's run of that check did not (``reads``, ``readers``, ``through`` and ``hidden`` have every
    one; the text names the first MAX_NAMED). ``paths`` are the files of the tree that read, and the
    path read where no file is known. The text's sentences are entries of the catalog
    (shared.own_release_run.*): a host reads them in the report and the candidate's author in its
    feedback (repair_policy._defect). Those on a read are said only where a run read."""
    reads = [(check, release, path, (said.get("readers") or {}).get(release) or [],
              (said.get("through") or {}).get(release) or [], release in (said.get("hidden") or ()))
             for check, said in sorted(found.items()) for release, path in (said.get("reads") or {}).items()]
    unknown = [(check, said["unknown"]) for check, said in sorted(found.items()) if said.get("unknown")]
    programs = [(check, *item) for check, said in sorted(found.items()) for item in said.get("started") or ()]
    from . import prompts
    # What is said of a read is said where a run read: a run that only started a program, or of which nothing
    # is known, read no release that anybody knows of, and its author has no load to take out.
    detail = prompts.text("shared.own_release_run.issue") if reads else ""
    if reads:
        def said(check, release, path, files, helped, nobody):
            through = "; ".join("asked for by %s%s" % (package, ", called from " + file if file else "") for package, file in helped)
            return "%s: %s%s%s%s%s" % (check, ", ".join(files) + " read " if files else "", release,
                                       " (first read: %s)" % path if path else "",
                                       ", " + through + " (a package of the install that did not ask for it in the "
                                       "original's run)" if through else "",
                                       ", read with nothing of the tree and nothing of the install on the stack" if nobody else "")
        detail += " " + "; ".join(said(*read_) for read_ in reads[:MAX_NAMED])
        detail += ("; and %d more" % (len(reads) - MAX_NAMED) if len(reads) > MAX_NAMED else "") + "."
        if any(read_[5] for read_ in reads):
            detail += " " + prompts.text("shared.own_release_run.hidden")
    if programs:
        def began(check, name, file, package, names):
            return "%s: %s%s%s" % (check, (file + " started " + name) if file else name + " was started with nothing of the "
                                   "tree and nothing of the install on the stack",
                                   ", asked for by " + package if package else "",
                                   ", with a directory of the install among what it was given" if names else "")
        detail += " " + prompts.render("shared.own_release_run.started", programs=(
            "; ".join(began(*item) for item in programs[:MAX_NAMED])
            + ("; and %d more" % (len(programs) - MAX_NAMED) if len(programs) > MAX_NAMED else "")))
    if unknown:
        detail += " " + prompts.render("shared.own_release_run.unknown", reasons="; ".join(
            "%s (%s)" % (UNKNOWN[why], ", ".join(check for check, said_ in unknown if said_ == why))
            for why in UNKNOWN if any(said_ == why for _, said_ in unknown)))
    files = lambda read_: [*read_[3], *(file for _, file in read_[4] if file)]  # noqa: E731
    return {"code": CODE, "detail": detail.strip(), "checks": sorted(found),
            "paths": sorted({name for read_ in reads for name in (files(read_) or ([read_[2]] if read_[2] else []))}
                            | {item[2] for item in programs if item[2]}),
            "reads": {check: dict(said.get("reads") or {}) for check, said in sorted(found.items()) if said.get("reads")},
            **{key: {check: ({release: list(value) for release, value in said[key].items()} if isinstance(said[key], dict)
                             else list(said[key])) for check, said in sorted(found.items()) if said.get(key)}
               for key in ("readers", "through", "hidden") if any(said.get(key) for said in found.values())},
            **({"started": {check: [list(item) for item in said["started"]] for check, said in sorted(found.items())
                            if said.get("started")}} if programs else {}),
            **({"unknown": {check: why for check, why in unknown}} if unknown else {})}
