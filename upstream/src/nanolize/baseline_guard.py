# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The original baseline's reuse guard: a saved baseline is reused only while what it observed is unchanged.

A controller job may ask for the original baseline more than once: under a new contract, after
an environment was prepared, or with ``force``. Running the original's checks is the expensive
part, so a saved baseline is reused while a fingerprint of everything those checks read still
equals the one saved with it. Otherwise the checks run again: nothing here ever decides that a
change it could not measure did not matter.

The fingerprint binds

- the original tree: every tracked and non-ignored byte (execution._candidate_tree);
- the check definitions, each check's scope in the plan and the leaf test validation policy;
- the declared verification inputs;
- each check's interpreter, executable and environment, with the installed distributions' metadata;
- native binaries anywhere in the tree, git-ignored build outputs included (not in environments:
  see _native), each directory link there by where it leads, when that is a directory of the
  tree that is measured where it is (_linked), and each link there whose name is a native
  binary's by the file of the tree it leads to (_file_link: a versioned library's links);
- files a check's argv names that the tree does not bind (a verifier script or data outside it);
- what the caller says the baseline belongs to: the contract and the original's environment revision.

Fingerprinting hashes files and asks each check's interpreter for its metadata (the verifier's
own probe, which is why it needs execution authorization). It never imports the target and never
runs a check. What it cannot see is the owner's to invalidate: preparing the original advances
the revision bound here, and ``force`` captures regardless. Not bound: services and data no check
declares or names; directories an argv names; a distribution's files beyond its metadata (the
probe records name, version, location and editable root, so editing an editable install's source
outside the tree, or reinstalling the same version, changes nothing here); and native binaries
inside an environment (they change with what the probe records, or not at all).

The environment is the one of the process that measures, the one the checks inherit: a job
worker's (execution._worker_environment). A manual tool call must run in that environment too
(job_debug's manual calls), or a baseline one of them captured is never reused by the other.
Interpreters are bound by their real paths.

A captured baseline also records what the owner's preparation recipes left beside the original's
source, where the caller names those entries (``prepared``: _prepared). That record is no part of the
fingerprint: it says what an export of the commit is lent (leaf_test_validity._lend_built), and a
check that rewrites such a file must not end its own capture.

``bound`` names what a baseline belongs to, as the job's run ledger counts it:
``{"contract", "original_environment_revision", "environment_revision"}``. Only the first two are
part of the fingerprint, so preparing a candidate (which advances ``environment_revision`` alone)
leaves the original's baseline reusable.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import uuid

from . import capability_verification as scoped
from . import execution as ex
from . import verification as legacy
from .records import digest
from .repository import SKIP_DIRS, UNMEASURED_DIRS, is_private_state

NATIVE = (".so", ".pyd", ".dll", ".dylib")
# Not walked for native binaries: Git's own store, tool state, caches and environments, which the
# probe binds by their metadata; names that may hold source (build outputs above all) are walked.
UNWALKED = SKIP_DIRS - UNMEASURED_DIRS
UNAVAILABLE = "unavailable"
# What a baseline records of the entries a preparation left beside the original's source (_prepared): so many
# entries, and no file larger than this. Every export is lent them, and each file is read and hashed for it.
MAX_PREPARED = 500
MAX_PREPARED_BYTES = 4 * 1024 * 1024


class OriginalChanged(RuntimeError):
    """What the original's checks read changed while they ran, or while a candidate was compared
    against their baseline. The observation is not kept and the error is raised, never returned as
    a tool result; the saved state is intact, so the owner may resume once the cause is gone: from
    the job's checkpoint, or, under its first baseline capture (no checkpoint yet), at that capture
    (execution's original_changed wait)."""


class PlaceChanged(OriginalChanged):
    """Under a baseline capture nothing that was measured changed but where the checks ran (the
    environment's ``check_executor``: the kind of compute node, see check_executor.identity): the
    capture began on one kind of node and a batch of it ended on another. It is not kept, like
    any other capture during which the fingerprint changed, and no file or installation has to be
    repaired before the next one: the place the job's checks run in is the one named now. The
    job's first capture is therefore made again by the job itself (job_tools.freeze)."""


def _environment_directory(path):
    """A virtual environment (any name: .tox/py311, env, ...): its interpreter's probe binds it."""
    return (path / "pyvenv.cfg").is_file()


def _walked(path):
    """Whether the walk for native binaries enters the directory ``path`` of the tree: not Git's own
    store, tool state, a cache or an environment (UNWALKED, _environment_directory)."""
    return path.name not in UNWALKED and not is_private_state(path.name) and not _environment_directory(path)


def _linked(original, link, given=None, to=os.path.isdir):
    """Where the directory link ``link`` in the tree ``original`` leads, as a repository-relative
    name ("." for the tree itself), when what it leads to is measured where it is; else None.
    ``to``: what a link must lead to, for a caller that asks the same of a link to a regular file
    (_prepared).

    A link is not followed. What it leads to is measured all the same when its text names, with no
    other link on the way, a directory inside the tree that the walk enters (_walked, for the
    directory and every directory above it): the tree digest and the native binaries then bind
    that directory under its own name, and the link adds a second name for it. A build that links
    a package's data directory to the directory of the checkout that holds the data leaves such a
    link (one project's did, and every baseline of its job was incomplete for it). A link that
    leads out of the tree, to or through another link, or into a directory that is not walked
    brings in what nothing measures, and stays unmeasured.

    The name it leads to is what is recorded, never the link's text: a build writes that as an
    absolute path, which names the job's own worktree. The tree itself may be reached through a
    link (a home directory that is one): the comparison is made on the tree's real path, and an
    absolute text may name the tree either way, by its real path or by the one the job was given
    (``given``, where it is another than ``original``: a fingerprint walks the resolved tree)."""
    try:
        root, given = os.path.realpath(original), os.path.normpath(str(original if given is None else given))
        text = os.readlink(link)
        straight = os.path.normpath(os.path.join(os.path.realpath(link.parent), text))
        if os.path.isabs(text) and (straight == given or straight.startswith(given + os.sep)):
            straight = root + straight[len(given):]  # the tree as the job was given it, not as it resolves
        if straight != os.path.realpath(link) or not to(straight):
            return None  # another link on the way, or (the text changed since the walk listed it) no directory
        relative = Path(straight).relative_to(root)
    except (OSError, ValueError):
        return None  # outside the tree, or unreadable
    place = original
    for name in relative.parts:
        place = place / name
        if not _walked(place):
            return None
    return relative.as_posix()


def _native(original, given=None):
    """Native binaries in the tree by repository-relative name, wherever Git would ignore them: a
    built extension changes what a check imports without changing one tracked byte. Environments
    are not walked (see UNWALKED): their lib64 link would leave every fingerprint incomplete, and
    one a check creates would change the fingerprint under its own capture. A directory link is
    recorded by where it leads when that is measured (_linked; ``given``: the path the tree was
    given as, which a link's text may use), and is unmeasured otherwise."""
    found = {}

    def unreadable(error):
        found[os.path.relpath(error.filename, original)] = {"status": UNAVAILABLE, "reason": "unreadable_directory"}
    for directory, dirs, names in os.walk(original, followlinks=False, onerror=unreadable):
        dirs[:] = sorted(name for name in dirs if _walked(Path(directory, name)))
        for name in dirs:
            if Path(directory, name).is_symlink():  # not followed
                target = _linked(original, Path(directory, name), given)
                found[Path(directory, name).relative_to(original).as_posix()] = (
                    {"status": UNAVAILABLE, "reason": "unfollowed_directory_symlink"} if target is None
                    else {"kind": "directory_link", "target": target})
        for name in sorted(names):
            if _native_name(name):
                relative = Path(directory, name).relative_to(original).as_posix()
                led = _file_link(original, Path(directory, name), given) if Path(directory, name).is_symlink() else None
                found[relative] = led if led is not None else legacy._input_fingerprint(original, relative)
    return found


FOLLOWED = 8  # the links of a chain that a file link is followed through, at most (_file_link)


def _file_link(original, link, given=None, left=FOLLOWED):
    """What a fingerprint records of ``link``, a link in the tree ``original`` whose name is a native
    binary's, where it leads to a file of the tree: ``{"kind": "file_link", "target": <the
    repository-relative name its own text leads to>}``; None where it does not (the caller then
    records it as it records every file it cannot read: unavailable).

    A build with versioned shared libraries leaves such links beside the library
    (``libllama.so -> libllama.so.1 -> libllama.so.1.1.0``). A link among the inputs is never
    followed (verification._input_path), so each was a native binary that could not be read: every
    baseline of such a project was incomplete, captured again by every later capture, and one
    host cancelled its jobs for the code that says so. A link is recorded by where it leads, as a
    directory link is (_linked: the name, never the link's text, which a build may write as an
    absolute path of the job's own worktree), and what it leads to is measured where it is:

    - a file or a link whose own name is a native binary's is an entry of the walk itself (the
      file by its digest, the link by where it leads in turn): the record names it and adds
      nothing;
    - a file of any other name is measured here, by its digest (``sha256``, the fingerprint of the
      file as an input has it);
    - a link of any other name is followed here (``leads``: what this function says of it), through
      at most FOLLOWED links in all.

    So a link whose target is changed, pointed elsewhere or taken away changes the fingerprint.
    Each step leads, with no link among the directories on the way, to a place inside the tree
    that the walk enters (_walked, for every directory above it). A link that leads out of the
    tree, nowhere, to a directory, into a directory that is not walked or behind a linked
    directory brings in what nothing measures here, and stays unavailable."""
    try:
        root, known = os.path.realpath(original), os.path.normpath(str(original if given is None else given))
        text = os.readlink(link)
        straight = os.path.normpath(os.path.join(os.path.realpath(link.parent), text))
        if os.path.isabs(text) and (straight == known or straight.startswith(known + os.sep)):
            straight = root + straight[len(known):]  # the tree as the job was given it, not as it resolves
        if os.path.realpath(os.path.dirname(straight)) != os.path.dirname(straight):
            return None  # behind a linked directory
        relative = Path(straight).relative_to(root)
        place = Path(original)
        for name in relative.parts[:-1]:
            place = place / name
            if not _walked(place):
                return None
        target, entry = Path(original, relative), {"kind": "file_link", "target": relative.as_posix()}
        if not relative.parts or not target.is_file():
            return None  # the tree itself, nowhere (a link that leads to none, or back to itself), or a directory
        if _native_name(relative.name):
            return entry  # measured by its own entry
        if target.is_symlink():
            led = _file_link(original, target, given, left - 1) if left > 1 else None
            return None if led is None else {**entry, "leads": led}
        measured = legacy._input_fingerprint(original, relative.as_posix())
        return None if measured.get("status") == UNAVAILABLE else {**entry, "sha256": measured["sha256"]}
    except (OSError, ValueError):
        return None  # outside the tree, or unreadable


def _native_name(name):
    """Whether a file is a native binary by its name: an extension module or a library, a versioned one too."""
    return name.lower().endswith(NATIVE) or ".so." in name.lower()


def _prepared(original, names, built_from=()):
    """What a baseline records of ``names``, the entries the owner's preparation recipes left beside
    the source of the tree ``original`` (repository-relative names, as a job's preparations record
    them: job_tools.freeze.prepared): what of them is there now and an export of the commit can be
    lent (leaf_test_validity._lend_built), by path and digest, never by content. Returns the
    entries, sorted by path, and how many more were left out for a bound.

    - ``{"path", "kind": "file", "sha256", "bytes"}``: a regular file (a generated module, a data
      file a build wrote). An export is lent the file while the tree's still has these bytes.
    - ``{"path", "kind": "link", "target"}``: a link to a regular file of the tree, by the
      repository-relative name of that file, under the rule a directory link is measured by
      (_linked: inside the tree, no other link on the way, nothing of Git's store, of tool state or
      of an environment). An export is lent a link to its own file of that name.
    - ``{"path", "kind": "directory"}``: a directory the recipes made (recorded by a job while it
      holds nothing: one made for what a check writes). An export is lent an empty one.

    ``built_from``: the paths the recipes declare they build from (job_tools.freeze.recipe_inputs:
    the ``inputs`` of the recipes that declare any). With them every entry also says ``from``,
    those paths, and a native binary among the names is recorded as well, by its name alone:
    ``{"path", "kind": "binary"}``, a regular file that is no link. Nothing is lent for such an
    entry (the rule for binaries lends it). Both are what the knockout of a capability whose own
    files a recipe builds from needs: it withholds from its export what may have been built from
    them (leaf_test_validity.withheld), and which recipe built which entry is not recorded, so
    ``from`` names what all of them build from. Without ``built_from`` the record is what it was.

    Not recorded: a native binary, without ``built_from``, and a link with such a name (the
    fingerprint finds the binaries
    itself, and an export is lent them by a rule of their own, which keeps a compiled copy of a
    module from standing in for the source a knockout rewrites); a directory link (_native records
    it where it is measured); a link that leads anywhere else; what is gone or cannot be read; a
    name that leaves the tree, lies in Git's store or behind a link. Left out for a bound, and counted: a file
    larger than MAX_PREPARED_BYTES, and every entry after the first MAX_PREPARED.

    Nothing here is part of the fingerprint: a check may write such a file again under its own
    capture, and the export that is lent it compares the bytes instead."""
    root, found, omitted = Path(original).resolve(strict=True), [], 0
    sources = sorted({path for path in built_from if isinstance(path, str) and path})
    for name in sorted({name for name in names if isinstance(name, str)}):
        parts = Path(name).parts
        if not parts or Path(name).is_absolute() or {"..", ".git"} & set(parts):
            continue
        native = _native_name(parts[-1])
        if native and not sources:
            continue
        name, path = "/".join(parts), root.joinpath(*parts)  # the name as every record spells it
        try:
            if os.path.realpath(path.parent) != str(path.parent):
                continue  # behind a link: what lies there is not the tree's (a job never names such an entry)
            if native:  # by its name alone: the rule for binaries lends it, and a knockout may withhold it
                entry = {"path": name, "kind": "binary"} if path.is_file() and not path.is_symlink() else None
            elif path.is_symlink():
                target = None if path.is_dir() else _linked(root, path, original, to=os.path.isfile)
                entry = None if target is None else {"path": name, "kind": "link", "target": target}
            elif path.is_file():
                size = path.stat().st_size
                if size > MAX_PREPARED_BYTES:
                    omitted += 1
                    continue
                data = path.read_bytes()
                entry = {"path": name, "kind": "file", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            else:
                entry = {"path": name, "kind": "directory"} if path.is_dir() else None
        except OSError:
            continue
        if entry is None:
            continue
        if len(found) >= MAX_PREPARED:
            omitted += 1
            continue
        found.append({**entry, "from": sources} if sources else entry)
    return found, omitted


def _named_files(original, declarations, tree_files):
    """Files a check's argv names whose bytes the tree digest does not bind: a verifier script or
    data outside the tree, or a git-ignored file inside it. Hashed, never run."""
    found = {}
    for check in declarations:
        argv = check["argv"]
        for index, argument in enumerate(argv):
            if index and argv[index - 1] == "-c":
                continue  # code, not a path
            path = Path(original, argument)  # an absolute argument stays itself
            try:
                if not path.is_file():
                    continue
                target = path.resolve()
            except (OSError, ValueError):
                continue  # an argv value need not be a filesystem path
            name = path.relative_to(original).as_posix() if path.is_relative_to(original) else str(path)
            if (tree_files.get(name) or {}).get("kind") != "file":
                found[name] = legacy._input_fingerprint(target.parent, target.name)
    return found


def _unmeasured(environment, native, named):
    """What a fingerprint could not measure, as ``[{"kind", "name", "reason"}]``, sorted; [] for a
    complete one. ``kind`` and ``reason`` are codes: an ``interpreter`` that did not answer the
    probe (the check's name; ``interpreter_not_probed``), an ``executable`` that was not found
    (as the check names it; ``executable_not_found``), something in the ``tree`` (its
    repository-relative name; ``unfollowed_directory_symlink`` for a directory link that leads to
    what is not measured, ``unreadable_directory``, ``unreadable_file`` for a native binary that
    could not be hashed), a ``named_file`` of a check's argv that could not be hashed (as the
    tree or the argv names it; ``unreadable_file``), and a ``dependency`` directory the checks are
    lent that could not be listed (its path in the tree; ``unreadable_directory``). Names are the owner's to read in the
    baseline's record; a result or an event gives the kinds and reasons, counted."""
    found = [{"kind": "interpreter", "name": name, "reason": "interpreter_not_probed"}
             for name, item in environment["python_runtimes"].items() if item.get("status") != "recorded"]
    found += [{"kind": "executable", "name": name, "reason": "executable_not_found"}
              for name, item in environment["executables"].items() if not item.get("path")]
    found += [{"kind": "dependency", "name": item["path"], "reason": "unreadable_directory"}
              for item in environment.get("dependencies") or () if item.get("status") == UNAVAILABLE]
    for kind, items in (("tree", native), ("named_file", named)):
        found += [{"kind": kind, "name": name, "reason": item.get("reason", "unreadable_file")}
                  for name, item in items.items() if item.get("status") == UNAVAILABLE]
    return sorted(found, key=lambda item: (item["kind"], item["name"]))


def fingerprint(original, plan, bound, *, check_validation=None, allow_execution=False, parts=None, built=False):
    """What a baseline of ``plan``'s checks on the tree ``original`` depends on, as digests.

    ``built``: a job's word that its own preparation ran in this tree (verification.built_programs:
    asked of Git once for the first words of all the checks; a file the tree itself holds costs no
    question). Its baselines record the programs that preparation built as the tree's own, and the
    fingerprint is of the same records.

    ``complete`` is false when something could not be measured (an interpreter that did not
    answer the probe, an executable that was not found, a directory link that leads to what is
    not measured, a file too large to hash): such a fingerprint never justifies reusing a baseline
    (see find). ``parts`` (a dict) is given the environment the ``environment`` digest was made
    of, for a caller that says which part of it changed (capture), and what could not be measured
    (``unmeasured``: _unmeasured); the fingerprint is the same without it.
    """
    legacy._require_execution(allow_execution)  # the probe launches each check's interpreter
    given, original = Path(original), Path(original).resolve(strict=True)
    declarations = scoped._all_checks(plan)
    tree = ex._candidate_tree(original)
    programs = legacy.job_programs(original, declarations, built, known=tree["files"])
    environment = legacy._environment(original, declarations, *(() if programs is None else (programs,)))
    if parts is not None:
        parts["environment"] = environment
    native = _native(original, given)
    named = _named_files(original, declarations, tree["files"])
    unmeasured = _unmeasured(environment, native, named)
    if parts is not None:
        parts["unmeasured"] = unmeasured
    complete = not unmeasured
    return {"schema_version": 1, "contract": bound["contract"],
            "original_environment_revision": bound["original_environment_revision"],
            "tree": digest(tree),
            "checks": digest({"declarations": declarations, "scopes": scoped._partition(plan),
                              "validation": check_validation}),
            "inputs": digest(legacy._verification_inputs(original, declarations, built=programs)),
            "environment": digest(environment), "native": digest(native), "named_files": digest(named),
            "complete": complete}


def unchanged(guard, current, during):
    """Raise OriginalChanged unless the original still measures as ``guard`` after ``during``."""
    changed = sorted(key for key in guard if current.get(key) != guard[key])
    if changed:
        raise OriginalChanged("The original's inputs or environment changed during " + during
                              + " (" + ", ".join(changed) + ")")


PLACE = "check_executor"  # in an observed environment: where the checks run when that is not this machine


def _only_place(guard, current, before, after):
    """Whether the fingerprints ``guard`` and ``current`` differ in nothing but where the checks
    ran: only their environment digests differ, and the environments they were made of
    (``before`` and ``after``: fingerprint's parts) are equal once that entry, which differs, is
    taken out. Anything that cannot be told so is not."""
    first, second = before.get("environment"), after.get("environment")
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False
    return ([key for key in guard if current.get(key) != guard[key]] == ["environment"]
            and first.get(PLACE) != second.get(PLACE)
            and {key: value for key, value in first.items() if key != PLACE}
            == {key: value for key, value in second.items() if key != PLACE})


def find(baselines, guard, bound, *, reuse=False):
    """The newest saved baseline the fingerprint ``guard`` supports, as (artifact id, record);
    (None, None) without one.

    ``baselines`` maps artifact ids to saved records, oldest first. A record supports ``guard``
    when the fingerprint saved with it is equal; a baseline saved without one never is. An
    incomplete fingerprint proves nothing about what it could not measure, so such a baseline is
    never reused by a capture (``reuse``) and supports a comparison only within the environment
    revision it was captured in. The evidence files of the baseline found must be the bytes that
    were saved: changed ones are an integrity error, never a reason to look further or to
    capture again.
    """
    for identity, record in reversed(list(baselines.items())):
        if record.get("reuse_guard") != guard:
            continue
        if not guard["complete"] and (reuse or record["environment_revision"] != bound["environment_revision"]):
            continue
        ex._frozen_unchanged(record["files"])
        return identity, record
    return None, None


def rebound(original, plan, record, directory, bound, *, check_validation=None):
    """``record`` (a saved baseline that capture found by its fingerprint, captured for another plan of
    the same original) as the record of a baseline of ``plan``, or None where only a capture can
    say what that plan's checks show (capability_verification.rebind_capability_baseline). The
    fingerprint is the saved one: it is what was measured around the checks that ran, and capture
    has just measured the same. The record says where its observation is from (``rebound_from``)."""
    baseline = scoped.rebind_capability_baseline(original, plan, record, output=Path(directory) / (uuid.uuid4().hex + ".json"),
                                                 check_validation=check_validation)
    if baseline is None:
        return None
    return {**baseline, "reuse_guard": record["reuse_guard"], "environment_revision": bound["environment_revision"],
            **{key: record[key] for key in ("unmeasured", "prepared", "prepared_omitted") if key in record},
            "rebound_from": record.get("baseline_id"),
            "files": ex._file_hashes([baseline["baseline_path"], baseline["original_baseline_path"]])}


def capture(original, plan, baselines, directory, bound, *, force=False, check_validation=None, deadline=None,
            allow_execution=False, require_readiness=True, compared_in=None, prepared=(), built_from=(), built=False):
    """The original baseline for ``bound``: a saved one while its fingerprint holds, else a new capture.

    Returns ``{"reused", "artifact", "baseline", "executed_checks"}``. A reused baseline names the
    artifact it was saved as and ran no check. A captured one is the record for the caller to save
    (``artifact`` is None): plugin's capture result with the fingerprint it holds for
    (``reuse_guard``), what that fingerprint could not measure when it is incomplete
    (``unmeasured``: _unmeasured; such a baseline is captured again by every later capture, and
    after the candidate's environment is prepared no comparison uses it: see find), the
    environment revision it was captured in and the digests of its two
    sealed files, the wrapper (a new file in ``directory``) and the original baseline. ``force``
    captures without looking at saved baselines. The fingerprint is taken before and after the
    checks run: a capture during which it changed is not a baseline of either state
    (OriginalChanged; PlaceChanged when all that changed is the kind of compute node the checks
    ran on). Without ``require_readiness`` a plan that is not ready (incomplete coverage, a
    selection of the checks) is captured too; its readiness is the caller's observation.
    ``compared_in``: the tree a candidate of this baseline is compared in (the job's candidate
    worktree), for the question which outputs depend on the tree (see below).

    ``prepared``: the entries the owner's preparation recipes left beside the original's source, by
    repository-relative name (a job's record of them). What of them is there when the capture
    begins, before a check ran, is kept in the captured record (``prepared``: _prepared, with
    ``prepared_omitted`` when a bound left some out) and lent to every export the capture's
    knockouts run in: a module a build generated, which Git ignores and no export of the commit
    holds. A record without ``prepared`` (no entry was named or found, or it was captured before
    there was one) lends its exports what they always were lent. ``built_from``: the paths the
    recipes declare they build from; the record then says of each entry that it may have been
    built from them, and names the native binaries too (_prepared), for the knockout of a
    capability whose own files are among those paths.

    ``built``: a job's word that its own preparation ran in this tree (fingerprint, and
    verification.observe_baseline, which records a program it built there as the tree's own).
    """
    def measure():
        parts = {}
        return fingerprint(original, plan, bound, check_validation=check_validation, allow_execution=allow_execution,
                           parts=parts, built=built), parts
    guard, before = measure()
    identity, record = (None, None) if force else find(baselines, guard, bound, reuse=True)
    if record is not None:
        return {"reused": True, "artifact": identity, "baseline": record, "executed_checks": 0}
    # The original has a worktree of its own here and every candidate another one: this capture asks which
    # output checks print something that depends on the tree (``_elsewhere``), in a copy whose path is as
    # long as the path of the tree the candidate is compared in.
    left, omitted = _prepared(original, prepared, built_from)
    baseline = scoped.capture_capability_baseline(
        original, plan, output=Path(directory) / (uuid.uuid4().hex + ".json"), allow_execution=allow_execution,
        check_validation=check_validation, _require_readiness=require_readiness, _deadline=deadline,
        _elsewhere=True if compared_in is None else str(compared_in), _prepared=left, _built=built)
    current, after = measure()
    try:
        unchanged(guard, current, "its baseline capture")
    except OriginalChanged as error:
        if _only_place(guard, current, before, after):
            raise PlaceChanged(str(error) + ": only the kind of compute node its checks ran on") from None
        raise
    record = {**baseline, "reuse_guard": guard, "environment_revision": bound["environment_revision"],
              **({"unmeasured": before["unmeasured"]} if before["unmeasured"] else {}),
              **({"prepared": left} if left else {}), **({"prepared_omitted": omitted} if omitted else {}),
              "files": ex._file_hashes([baseline["baseline_path"], baseline["original_baseline_path"]])}
    # The behavior checks that ran: a count check of the plan ran with them and is counted with no behavior check.
    from .capabilities import count_checks
    counted = count_checks(plan["manifest"]["checks"])
    return {"reused": False, "artifact": None, "baseline": record,
            "executed_checks": sum(check["status"] != "not_run" for check in baseline["checks"]
                                   if check["name"] not in counted)}
