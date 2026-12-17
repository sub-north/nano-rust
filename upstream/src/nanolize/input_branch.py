# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The input branch of a run: a branch of nanolize's own, in a worktree of its own, for what has
to be committed before a job starts.

A job runs from a commit. Two things may have to be committed before one starts: the test files
a conversion recovers from the checks it leaves out (graph_contract.convert), and test files the
host writes at the user's request for a repository that has none. Neither is committed on the
branch the user has checked out, and that checkout is never moved or written to. Both go to the
input branch: ``nanolize/input-<short id>``, made from the commit the user has checked out and
checked out in a second worktree of the repository, in the run's state directory
(``<state root>/input/<short id>/<the repository's folder name>``). From there on that worktree
is the repository of the run: the conversion writes into it, the plan is made from it and the
review is started on it, so the job starts from the input branch's commit and its result branch
holds what the input branch added.

Afterwards the user's repository has the input branch beside the branch they work on, which has
no new commit: merging it, taking its tests or deleting it is theirs to decide.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path, PurePosixPath

from .records import read_json, write_json
from .repository import (blocking, classify, collect_snapshot, collected_as_test, is_skipped_dir, pytest_collection,
                         pytest_naming, run_git)

PREFIX = "nanolize/input-"  # an input branch is nanolize/input-<short id>
DIRECTORY = "input"  # in a run's state directory: <short id>/RECORD and <short id>/<the repository's folder name>
RECORD = "input.json"
MESSAGE = "Add test files for a nanolize run"  # the commit of files a host names, unless it gives its own
MAX_FILES = 2000
MAX_LISTED = 20
MAX_FILES_TOLD = 200  # files a review's receipt names of those the input branch added (describe)
# What a review monitors of its original (execution._identity): a file of these kinds that is in no commit
# would be left out of the input worktree, and of every job, in silence.
MONITORED = frozenset({"source", "test", "dependency"})


def is_input(branch):
    """Whether ``branch``, the short name of a branch or None, is an input branch: one of
    nanolize's own, which may receive what nanolize has committed before a job."""
    return isinstance(branch, str) and branch.startswith(PREFIX) and len(branch) > len(PREFIX)


def _answer(root, *arguments, timeout=60):
    """What Git prints for ``arguments`` in ``root``, stripped, or None where it fails or cannot be asked."""
    try:
        done = run_git(Path(root), *arguments, timeout=timeout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return done.stdout.decode("utf-8", errors="replace").strip() if done.returncode == 0 else None


def _listed(names):
    names = sorted(names)
    return ", ".join(names[:MAX_LISTED]) + (" and %d more" % (len(names) - MAX_LISTED) if len(names) > MAX_LISTED else "")


def open_input(path, state_root=None):
    """The input worktree for the project at ``path``, made where there is none: what a host uses
    as the repository from here on (``path`` of the result: the project's own directory in the
    worktree, which is the worktree itself unless the project is a directory of a larger
    repository).

    Where ``path`` is itself an input worktree (on an input branch, with open_input's record
    beside it), it is returned as it is (``status`` "current"); ``state_root`` is not needed then.
    A checkout of the user's own that is on a branch of that name is theirs. Otherwise the
    worktree is made in ``state_root``, the run's state directory, from the commit that is
    checked out at ``path`` (``status`` "created"), on a new branch ``nanolize/input-<short id>``.
    A second call for the same repository at the same commit returns the worktree the first one
    made (``status`` "existing"), with whatever was committed there since, whatever the user's
    folder holds by then; once the user's checkout is at another commit a new one is made, and
    the earlier branch stays. Where a job still runs or can be resumed from that worktree, the
    result names it (``in_use``): the worktree is still the answer, and commit_files commits
    nothing there until the job has ended or was given up (close_input), so that nothing moves
    the job's original.

    Nothing of the user's checkout changes: no file, not its index, not the branch or commit it
    is at. The repository gets a branch and the record of a worktree. Refused (ValueError), with
    nothing made, where a job run from the worktree would silently differ from the checkout: a
    tracked file of the repository differs from the commit, or a source, test or dependency
    file of the project is in no commit (the rules a review holds its original to). An unborn
    branch has no commit to start from.

    Every result says whether a review of the worktree can start (_preflight): ``review_refusal``
    names what no review of it starts for, whatever is selected, and is "" where one can start.
    That is said of the worktree and not of the user's folder, which may differ from it in what
    Git does not hold: a submodule that is fetched there is an empty directory here."""
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("path must be the target repository directory")
    top = _answer(root, "rev-parse", "--show-toplevel")
    if top is None:
        raise ValueError("The directory is in no Git repository (or Git could not be asked): an input branch is a "
                         "branch of the project's own repository")
    top = Path(os.path.realpath(top))
    within = root.relative_to(top)  # the project's directory in the repository: "." at its top
    branch = _answer(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    head = _answer(root, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    if head is None:
        raise ValueError("The repository has no commit yet: a job runs from a commit, so commit the project first")
    if is_input(branch) and (recorded(top) or {}).get("branch") == branch:
        # The input worktree itself: one that open_input made, as its record beside it says. A checkout of the
        # user's that is on a branch of that name (an earlier run's branch, checked out in their own folder) is
        # theirs like any other, and gets a worktree of its own below.
        return _preflight(_result("current", top, within, branch, head, head, None, str(top)))
    if state_root is None:
        raise ValueError("state_root is needed: the input worktree is made in the run's state directory")
    state = Path(state_root).expanduser().resolve()
    if state.is_relative_to(top):
        # Also for a project that is a directory of a larger repository, whose default working root (beside
        # the project's folder) lies in that repository: the place beside the repository's top is named.
        raise ValueError("The state directory must be outside the repository: a worktree made inside it would be "
                         "files of the user's checkout. Use one beside the repository's top level, such as "
                         + str(top.parent / "nanolize-runs" / top.name / "state"))
    directory = state / DIRECTORY
    # Looked for before the checkout is judged: nothing is made for a worktree that is there, so a user who
    # went on working in their folder is not refused for it.
    for record in sorted(directory.glob("*/" + RECORD)) if directory.is_dir() else ():
        try:
            saved = read_json(record)
        except (OSError, ValueError):
            continue
        if not (isinstance(saved, dict) and saved.get("repository") == str(top) and is_input(saved.get("branch"))
                and isinstance(saved.get("worktree"), str)) or saved.get("closed"):
            continue  # another repository's, or one whose worktree close_input removed: its record stays
        if not Path(saved["worktree"]).is_dir():
            if _answer(top, "show-ref", "--verify", "--quiet", "refs/heads/" + saved["branch"]) is None:
                # A call that ended before Git made the worktree: its record names nothing. It goes.
                try:
                    record.unlink()
                    record.parent.rmdir()
                except OSError:
                    pass
            continue
        if (saved.get("base_commit") == head
                and _answer(saved["worktree"], "symbolic-ref", "--quiet", "--short", "HEAD") == saved["branch"]):
            found = _result("existing", Path(saved["worktree"]), within, saved["branch"],
                            _answer(saved["worktree"], "rev-parse", "HEAD"), head, branch, str(top))
            # The jobs that run or can be resumed from it, the run's own among them: the worktree is the one
            # of this repository at this commit all the same (a host that asks again gets its review's), and
            # nothing is committed there while they need it (commit_files).
            using = [words for words, kind in _needing(saved["worktree"], state) if kind != "review"]
            return _preflight({**found, **({"in_use": using} if using else {})})
    # Staged or not: every tracked path of the repository that is not as the commit holds it, as a review asks
    # it of its original (a change beside the project's directory is left out of the worktree like one in it).
    changed = _answer(top, "diff", "--name-only", "--no-ext-diff", "HEAD", "--")
    if changed is None:
        raise ValueError("Git could not say whether the checkout differs from its commit")
    if changed:
        raise ValueError("Tracked files of the checkout differ from its commit (" + _listed(changed.splitlines())
                         + "). A job runs from a commit, and the input worktree is made from the one that is "
                         "checked out, so these changes would be left out in silence: commit or discard them first")
    absent = _uncommitted(root)
    if absent:
        raise ValueError("Original source, tests and dependencies must be committed before execution, and these "
                         "files of the checkout are in no commit: " + _listed(absent) + ". They would be missing "
                         "from the input worktree and from every job: commit them, or remove them, first")
    for _ in range(20):
        short = uuid.uuid4().hex[:8]
        name = PREFIX + short
        if _answer(top, "show-ref", "--verify", "--quiet", "refs/heads/" + name) is None \
                and not (directory / short).exists():
            break
    else:
        raise RuntimeError("No free name for an input branch was found")
    (directory / short).mkdir(mode=0o700, parents=True)
    target = directory / short / top.name
    try:
        # The record first: a call whose process ends after Git made the worktree leaves one that the next
        # call finds, not a branch and a worktree that nothing names.
        write_json(directory / short / RECORD, {
            "schema_version": 1, "operation": "input_branch", "id": short, "repository": str(top),
            "base_commit": head, "base_branch": branch, "branch": name, "worktree": str(target)})
        made = run_git(top, "worktree", "add", "--quiet", "-b", name, str(target), head, timeout=600)
        if made.returncode:
            raise RuntimeError("The input worktree could not be made (git worktree add): "
                               + made.stderr.decode("utf-8", errors="replace").strip()[-300:])
        # Read here, so that a worktree that cannot be read is no worktree a later call finds.
        return _preflight(_result("created", target, within, name, head, head, branch, str(top)))
    except BaseException:
        # Nothing of a worktree that could not be finished stays: neither its folder nor its branch.
        try:
            run_git(top, "worktree", "remove", "--force", str(target), timeout=120)
            run_git(top, "branch", "-D", name, timeout=60)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        shutil.rmtree(directory / short, ignore_errors=True)
        raise


def _uncommitted(root):
    """The source, test and dependency files of the project at ``root`` that are in no commit: the
    files Git neither holds nor ignores there, outside the directories that are never inspected,
    that are of those kinds by their names (repository.classify), and a notebook that the project's
    pytest collects. This is what a snapshot of the checkout would say of them, asked of Git alone:
    no file is read for it."""
    try:  # not through _answer, which strips what Git prints: a name may begin or end with a space
        done = run_git(Path(root), "ls-files", "-z", "--others", "--exclude-standard", timeout=600)
    except (OSError, ValueError, subprocess.SubprocessError):
        done = None
    if done is None or done.returncode:
        raise ValueError("Git could not list the files of the checkout that are in no commit")
    listed = done.stdout.decode("utf-8", errors="replace")
    collection = naming = None
    absent = []
    for name in filter(None, listed.split("\0")):
        if any(is_skipped_dir(part) for part in PurePosixPath(name).parts):
            continue
        kind = classify(name)
        if kind == "other" and name.endswith(".ipynb"):
            if collection is None:
                collection, naming = pytest_collection(root), pytest_naming(root)
            kind = "test" if collected_as_test(name, b"", collection, naming) else kind
        if kind in MONITORED:
            absent.append(name)
    return sorted(absent)


# What a review of a checkout is refused for whatever is selected, beside the findings that stop every
# reader: a link that leads nowhere among the files every selection uses. One among the source stops only
# a selection that uses the file, which a manifest decides (capabilities.selection_use).
_ALWAYS_USED = frozenset({"test", "dependency"})
MAX_FINDINGS_TOLD = 5


def _preflight(result):
    """``result`` with whether a review of its worktree can start, said before anything is prepared
    for one (a test environment takes minutes to an hour, and the first step that reads the
    repository comes after it).

    ``review_refusal`` is what no review of the worktree starts for, whatever is selected, in the
    words of its snapshot (the first MAX_FINDINGS_TOLD findings), or "" where there is nothing:
    the findings that stop every reader (repository.stops_every_reader), and a link that leads
    nowhere among the tests or the dependency files. With one, ``next_step`` says to stop there.
    ``may_stop_a_selection`` (only where there is one) lists what stops a review only where the
    selection uses the file: a link among the source that leads nowhere. The run goes on: that is
    decided when the manifest gives the file to a capability. A Python file that does not parse is
    of that kind too and is not looked for here, since the snapshot is taken without the analysis;
    the plan names it."""
    snapshot = collect_snapshot(result["path"], analyze=False)
    stops = blocking(snapshot, lambda finding: finding.get("kind") in _ALWAYS_USED)
    later = [finding for finding in blocking(snapshot) if finding not in stops]
    refusal = "; ".join(finding["message"] for finding in stops[:MAX_FINDINGS_TOLD])
    if len(stops) > MAX_FINDINGS_TOLD:
        refusal += "; and %d more" % (len(stops) - MAX_FINDINGS_TOLD)
    return {**result, "review_refusal": refusal,
            **({"next_step": "No review of this worktree can start, whatever is selected: tell the user what "
                             "review_refusal names and stop here, before the test environment is prepared. "
                             "What it names is in the commit, so it is the user's to change and commit."}
               if refusal else {}),
            **({"may_stop_a_selection": [finding["message"] for finding in later[:MAX_FINDINGS_TOLD]]}
               if later else {})}


def _result(status, worktree, within, branch, head, base, base_branch, repository):
    return {"schema_version": 1, "operation": "input_branch", "status": status,
            # What every later call takes as the repository: the project's directory in the input worktree.
            "path": str(Path(worktree) / within), "worktree": str(worktree), "branch": branch,
            "head": head, "base_commit": base, "base_branch": base_branch, "repository": repository}


def _names(root, files):
    """``files`` as paths from ``root`` that name files there, or a ValueError that says which is none."""
    if not isinstance(files, (list, tuple)) or not files or len(files) > MAX_FILES \
            or not all(isinstance(name, str) and name for name in files):
        raise ValueError("commit lists the files to commit, as relative paths of the project (1 to %d)" % MAX_FILES)
    names = []
    for name in files:
        normal = os.path.normpath(name)
        if (os.path.isabs(name) or "\x00" in name or normal.startswith("..") or normal.split(os.sep)[0] == ".git"
                or name.startswith("-")):
            raise ValueError("commit takes relative paths of files inside the project: " + name[:200])
        if not (root / normal).is_file():
            raise ValueError("commit names a path that is no file of the input worktree: " + name[:200])
        names.append(Path(normal).as_posix())
    return sorted(set(names))


def commit_files(path, files, message=None):
    """Commit exactly ``files`` (relative paths of the project at ``path``) on the input branch that
    is checked out there, and nothing else of that worktree: the test files a conversion wrote
    there, or the ones a host wrote there at the user's request.

    Refused where ``path`` is not checked out on an input branch: nanolize commits nothing on a
    branch of the user's. The commit is made with the identity the repository or the account
    configures, and with nanolize's own where they configure none (graph_contract._commit_identity);
    the result says which (``commit_identity``, as a conversion's report does). A file that an
    ignore rule of the repository matches is added all the same and named (``ignored``): a job needs
    it in its commit. Files that the branch's last commit holds as they stand are left alone, so a
    repeated call commits nothing (``committed`` is then empty)."""
    from .graph_contract import COMMIT_IDENTITY, _commit_identity, _uncommitted
    root = Path(path).expanduser().resolve(strict=True)
    branch = _answer(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    if not is_input(branch):
        raise ValueError("nanolize commits only on an input branch of its own (" + PREFIX + "<id>), and the checkout "
                         "at this path is on " + (branch or "no branch") + ": open the input branch (nanolize "
                         "input-branch, MCP open_input_branch) and write the files in the worktree it names")
    top = _answer(root, "rev-parse", "--show-toplevel")
    if top is None or (recorded(os.path.realpath(top)) or {}).get("branch") != branch:
        # The name alone does not make a checkout nanolize's: the user may have an earlier run's branch
        # checked out in their own folder.
        raise ValueError("nanolize commits only in an input worktree it made, and this checkout on " + branch
                         + " is none (no record of one lies beside it): open the input branch (nanolize "
                         "input-branch, MCP open_input_branch) and write the files in the worktree it names")
    using = [words for words, kind in _needing(os.path.realpath(top), Path(os.path.realpath(top)).parents[2])
             if kind != "review"]
    if using:
        raise ValueError("A job still runs or can be resumed from this worktree (" + "; ".join(using[:MAX_LISTED])
                         + "): a commit here would move its original under it. Let the job end and release its "
                         "resources, or give it up and remove the worktree (close with give_up), then open the "
                         "input branch again and commit there")
    if message is None:
        message = MESSAGE
    if not isinstance(message, str) or not 1 <= len(message) <= 200 or not message.isprintable():
        raise ValueError("message is one printable line of at most 200 characters")
    names = _names(root, files)
    uncommitted, ignored = _uncommitted(root, names)
    author, committer, given = _commit_identity(root)
    said = {"commit_identity": author if author == committer else "mixed",
            "commit_author": author, "commit_committer": committer}
    if uncommitted:
        identity = [option for key, value in zip(("user.name", "user.email"), COMMIT_IDENTITY)
                    for option in ("-c", key + "=" + value)] if given else []
        for step, arguments in (("add", ("add", *(["--force"] if ignored else []), "--", *uncommitted)),
                                ("commit", (*identity, "-c", "commit.gpgsign=false", "commit", "--quiet",
                                            "-m", message, "--", *uncommitted))):
            done = run_git(root, *arguments, timeout=300)
            if done.returncode:
                run_git(root, "reset", "--quiet", "--", *uncommitted, timeout=120)  # nothing stays staged
                raise RuntimeError("The files could not be committed on " + branch + " (git " + step + "): "
                                   + done.stderr.decode("utf-8", errors="replace").strip()[-300:])
    return {"schema_version": 1, "operation": "input_branch_commit", "branch": branch,
            "head": _answer(root, "rev-parse", "HEAD"), "committed": uncommitted,
            **(said if uncommitted else {}), **({"ignored": ignored} if ignored else {})}


def recorded(worktree):
    """The record open_input wrote for the input worktree whose top is ``worktree``, or None: the
    file beside the worktree's folder, in a directory of the state's ``input`` directory that is
    named by the record's id, saying this worktree and an input branch. Nothing else is one of
    nanolize's own: a worktree somebody made by hand on a branch of that name has no such record."""
    worktree = Path(worktree)
    place = worktree.parent
    try:
        saved = read_json(place / RECORD)
    except (OSError, ValueError):
        return None
    if (isinstance(saved, dict) and saved.get("operation") == "input_branch" and place.parent.name == DIRECTORY
            and saved.get("id") == place.name and saved.get("worktree") == str(worktree)
            and is_input(saved.get("branch")) and saved["branch"] == PREFIX + place.name
            and all(isinstance(saved.get(key), str) for key in ("repository", "base_commit"))):
        return saved
    return None


def describe(path):
    """What a review says of the input branch it runs from (its receipt's ``input_branch``), or
    None where ``path`` is checked out on no input branch: the ``branch``, its ``worktree``, the
    project's ``path`` in it and the commit it is at (``head``). Where open_input made the
    worktree, also what the user had checked out (``base_commit``, ``base_branch``, their
    ``repository``), how many ``commits`` the input branch has beyond that, and the files of the
    project that those commits added or changed (``files``, the first MAX_FILES_TOLD of
    ``files_total``): the test files a conversion recovered or a host wrote, which a run's last
    report names with the branch they are on."""
    root = Path(path).expanduser().resolve()
    branch = _answer(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    top = _answer(root, "rev-parse", "--show-toplevel") if is_input(branch) else None
    if top is None:
        return None
    top = os.path.realpath(top)
    told = {"branch": branch, "worktree": top, "path": str(root), "head": _answer(root, "rev-parse", "HEAD")}
    saved = recorded(top)
    if saved is None:
        return told
    told.update(base_commit=saved["base_commit"], base_branch=saved.get("base_branch"), repository=saved["repository"])
    count = _answer(root, "rev-list", "--count", saved["base_commit"] + "..HEAD")
    changed = _answer(root, "diff", "--name-only", "--no-renames", "--no-ext-diff", "--relative",
                      saved["base_commit"], "HEAD", "--", ".")
    if count is not None and count.isdigit() and changed is not None:
        files = changed.splitlines()
        told.update(commits=int(count), files=files[:MAX_FILES_TOLD], files_total=len(files))
    return told


def _within(path, directory):
    """Whether the path ``path`` is ``directory`` or lies in it, by their real paths."""
    path, directory = os.path.realpath(path), os.path.realpath(directory)
    return path == directory or path.startswith(directory + os.sep)


def _alive(pid):
    """Whether a process with the id ``pid`` is there (one this account may not signal counts as there)."""
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


CACHES = frozenset({"__pycache__", ".pytest_cache"})  # what running Python leaves in a tree, beside nanolize's own


def _needing(worktree, state):
    """(words, kind) for each job and review of the state directory ``state`` that still needs
    the input worktree ``worktree``; ``kind`` is "running" (a job that has not ended),
    "unreleased" (one whose resources are not released), "resumable" (one that has ended and can
    be resumed) or "review".

    A job needs its original for as long as it can go on: a resume and the release both read
    the original. A fork is a job (job_debug.fork keeps them beside the jobs, with the same
    original). A review needs it while its service runs: every Submit plans from it. A
    review's record says which repository it was started on from this version on (``root`` in
    its owner.json); a running review whose record does not say counts as one that needs the
    worktree, since nothing shows that it does not. Whether a review's service runs is asked
    of this machine's processes only where its record names this machine or none
    (execution_backends.on_this_machine): one that says it runs on another machine is taken at
    its word, since its process is in no table that can be read here. A record that cannot be
    read is no user: it is no job or review that could run."""
    from .execution import ENDED
    from .execution_backends import on_this_machine
    found = []
    for directory in sorted([*(Path(state) / "jobs" / "jobs").glob("*"), *(Path(state) / "jobs" / "forks").glob("*")]):
        try:
            config, public = read_json(directory / "config.json"), read_json(directory / "public.json")
        except (OSError, ValueError):
            continue
        if not isinstance(config, dict) or not isinstance(public, dict) or not isinstance(config.get("root"), str) \
                or not _within(config["root"], worktree):
            continue
        kind = ("running" if public.get("status") not in ENDED else "unreleased" if public.get("cleanup_pending")
                else "resumable" if public.get("resume_available") is True else None)
        if kind is not None:
            found.append(("job " + directory.name + " (" + str(public.get("status")) + (
                ", can be resumed" if kind == "resumable" else
                ", its resources are not released" if kind == "unreleased" else "") + ")", kind))
    for directory in sorted((Path(state) / "reviews").glob("*")):
        try:
            process = read_json(directory / "process.json")
        except (OSError, ValueError):
            continue
        if not isinstance(process, dict) or process.get("status") not in ("starting", "ready"):
            continue
        elsewhere = isinstance(process.get("machine"), dict) and on_this_machine(process) is False
        if not elsewhere and not _alive(process.get("pid")):
            continue
        try:
            started_on = read_json(directory / "owner.json").get("root")
        except (OSError, ValueError, AttributeError):
            started_on = None
        if not isinstance(started_on, str) or _within(started_on, worktree):
            found.append(("review " + directory.name + " (running" + (" on another machine" if elsewhere else "") + (
                "" if isinstance(started_on, str) else "; its record does not say on which repository") + ")", "review"))
    return found


def users(worktree, state):
    """Who still needs the input worktree ``worktree`` among the jobs and reviews of the state
    directory ``state``, as words for a refusal; none where nobody does (_needing)."""
    return [words for words, _ in _needing(worktree, state)]


def close_input(path, state_root=None, delete_branch=False, force=False, give_up=False):
    """Remove an input worktree that open_input made, and with ``delete_branch`` its branch.

    ``path`` is the input worktree (or the project's directory in it), or the user's checkout
    with ``state_root``, where that state holds exactly one input worktree of the repository
    (with more, the error names them and the worktree's own path is asked for). The worktree is
    removed the way Git removes one (``git worktree remove``). Its record stays where it was,
    marked ``closed``: the jobs of the state name the worktree as their repository, and the
    record is what still says which repository that was and which branch nanolize made for it
    (a reset of the repository reads both). **The branch stays** unless ``delete_branch`` says otherwise: what was
    committed on it (recovered test files, tests a host wrote) is in the user's repository on
    that branch, to merge or to take, and a delivered job's result branch starts from it.

    Only what is nanolize's own is touched: a worktree with open_input's record beside it
    (recorded), on the input branch the record names, and that branch alone. Refused, with
    nothing changed, for any other worktree or branch; while a job or a review of the state
    still needs the worktree (_needing); and where the worktree holds a change or a file that is in
    no commit, which Git would delete with it (the error names them: commit them with
    commit_files, or pass ``force`` to let them go). What nanolize and running Python leave in
    a tree is not held against the removal: its own records (``.nanolize``), bytecode and test
    caches (CACHES), and files an ignore rule matches, a build's products, go with the worktree.

    A job that has ended and can be resumed keeps the worktree, since a resume starts from it,
    and for a run that was given up it can be resumed for good. ``give_up`` says that such jobs
    are not resumed: the worktree goes, and the result names them (``given_up``). A job that
    still runs, or has resources to release, and a running review are not given up by it.

    With ``delete_branch`` the result says the commit the branch was at (``head``) and whether
    another branch holds that commit (``held_elsewhere``): where none does, the commits made on
    the input branch are reachable from nothing afterwards, and ``git branch <name> <head>``
    brings the branch back while Git still has them."""
    for name, value in (("delete_branch", delete_branch), ("force", force), ("give_up", give_up)):
        if type(value) is not bool:
            raise ValueError(name + " must be true or false")
    root = Path(path).expanduser().resolve(strict=True)
    branch = _answer(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    top = _answer(root, "rev-parse", "--show-toplevel")
    if top is None:
        raise ValueError("The directory is in no Git repository (or Git could not be asked)")
    top = os.path.realpath(top)
    if is_input(branch):
        saved = recorded(top)
        if saved is None or saved["branch"] != branch:
            raise ValueError("This checkout is on " + branch + " and nanolize did not make it: no record of an input "
                             "worktree lies beside it (" + RECORD + "). Only a worktree that nanolize input-branch "
                             "made is removed; this one is its owner's to remove")
    else:
        if state_root is None:
            raise ValueError("The checkout at this path is on no input branch: give the input worktree's own path, "
                             "or state_root, the state directory that holds it")
        directory = Path(state_root).expanduser().resolve() / DIRECTORY
        candidates = []
        for record in sorted(directory.glob("*/" + RECORD)) if directory.is_dir() else ():
            try:
                worktree = read_json(record).get("worktree")
            except (OSError, ValueError, AttributeError):
                continue
            found = recorded(worktree) if isinstance(worktree, str) else None
            if found is not None and found["repository"] == top and not found.get("closed"):
                candidates.append(found)
        if not candidates:
            raise ValueError("The state directory holds no input worktree of this repository")
        if len(candidates) > 1:
            raise ValueError("The state directory holds %d input worktrees of this repository: name the one to "
                             "remove by its own path (%s)" % (len(candidates), _listed(
                                 item["worktree"] for item in candidates)))
        saved = candidates[0]
    worktree, name, repository = Path(saved["worktree"]), saved["branch"], Path(saved["repository"])
    place = worktree.parent
    found = _needing(worktree, place.parent.parent)
    needing = [words for words, kind in found if not (give_up and kind == "resumable")]
    if needing:
        raise ValueError("The input worktree is still needed: " + "; ".join(needing[:MAX_LISTED]) + (
            "; and %d more" % (len(needing) - MAX_LISTED) if len(needing) > MAX_LISTED else "")
            + ". A job runs and resumes from it, and a review plans every Submit from it: let a running job end "
            "and release its resources (cleanup_execution_job), and stop the review (stop_execution_review). A "
            "job that has ended and can be resumed keeps the worktree until the call says that it is not resumed "
            "(give_up, --give-up)")
    given_up = [words.split()[1] for words, kind in found if kind == "resumable"]
    if _answer(repository, "rev-parse", "--path-format=absolute", "--git-common-dir") is None:
        raise ValueError("The repository the worktree belongs to is not where its record says (" + str(repository)
                         + "): nothing was removed")
    head = _answer(repository, "rev-parse", "--verify", "--quiet", "refs/heads/" + name)
    present = worktree.is_dir()
    if present:
        if _answer(worktree, "symbolic-ref", "--quiet", "--short", "HEAD") != name:
            raise ValueError("The worktree is no longer on " + name + ": somebody checked out something else "
                             "there, so it is not removed")
        try:
            status = run_git(worktree, "status", "--porcelain", "--untracked-files=all", timeout=300)
        except (OSError, subprocess.SubprocessError):
            status = None
        if status is None or status.returncode:
            raise ValueError("Git could not say whether the worktree holds uncommitted files: nothing was removed")
        left = [line[3:] for line in status.stdout.decode("utf-8", errors="replace").splitlines() if len(line) > 3]
        # Not what a run itself leaves there: nanolize's own records and what running Python writes.
        from .repository import is_private_state
        loose = [name for name in left
                 if not any(is_private_state(part) or part in CACHES for part in Path(name.strip('"')).parts)]
        if loose and not force:
            raise ValueError("The worktree holds changes or files that are in no commit (" + _listed(loose)
                             + "), and removing it would delete them: commit them on the input branch (--commit, or "
                             "commit of the tool), or pass force to let them go")
        force = force or bool(left)  # Git asks for it whatever the files are; only a run's own are left by now
    # Git removes this one worktree, also where its folder is gone already (a state that was cleared by hand).
    # Never a prune: that would drop the records of other worktrees of the user's whose folders are away.
    removed = run_git(repository, "worktree", "remove", *(["--force"] if force else []), str(worktree), timeout=600)
    if removed.returncode:
        raise RuntimeError("The input worktree could not be removed (git worktree remove): "
                           + removed.stderr.decode("utf-8", errors="replace").strip()[-300:])
    result = {"schema_version": 1, "operation": "input_branch_close", "status": "closed", "worktree": str(worktree),
              "worktree_removed": present, "branch": name, "head": head, "branch_deleted": False,
              "repository": str(repository), **({"given_up": given_up} if give_up and given_up else {})}
    # The record stays, marked: it is what says of which repository the jobs' recorded worktree was, and that
    # the branch is one nanolize made, to whoever asks after the worktree is gone (run_reset).
    write_json(place / RECORD, {**saved, "closed": True, "head": head})
    if delete_branch and head is not None:
        # Asked before the branch goes: which other branches hold its commit.
        holding = _answer(repository, "for-each-ref", "--format=%(refname:short)", "--contains", head, "refs/heads")
        deleted = run_git(repository, "branch", "-D", name, timeout=60)
        if deleted.returncode:
            raise RuntimeError("The worktree was removed, and the branch " + name + " could not be deleted (git "
                               "branch -D): " + deleted.stderr.decode("utf-8", errors="replace").strip()[-300:])
        result.update(branch_deleted=True, held_elsewhere=bool(
            holding and [other for other in holding.splitlines() if other != name]))
        write_json(place / RECORD, {**saved, "closed": True, "head": head, "branch_deleted": True})
    return result


def input_branch(path, state_root=None, commit=None, message=None, close=False, delete_branch=False, force=False,
                 give_up=False):
    """open_input for ``path``; with ``commit`` (relative paths of the project), those files of the
    input worktree are then committed on its branch (commit_files, under ``commit`` of the result).

    One call for a host: the first, without ``commit``, names the worktree to write into and to
    use as the repository; a later one, with the files it wrote there, commits them. ``path``
    may be the user's checkout (with ``state_root``) or the input worktree itself.

    With ``close`` the call removes the input worktree instead (close_input, which takes
    ``delete_branch`` and ``force``): after a run has delivered, or for a run that is given up.
    The two do not go together with ``commit``."""
    if type(close) is not bool:
        raise ValueError("close must be true or false")
    if close:
        if commit is not None or message is not None:
            raise ValueError("close removes the input worktree and commits nothing: leave commit and message out")
        return close_input(path, state_root, delete_branch=delete_branch, force=force, give_up=give_up)
    if delete_branch or force or give_up:
        raise ValueError("delete_branch, force and give_up belong to close: pass close as well, or leave them out")
    opened = open_input(path, state_root)
    if commit is None:
        return opened
    return {**opened, "commit": (done := commit_files(opened["path"], commit, message)), "head": done["head"]}
