# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-pipeline parity: what fixed jobs produce today, compared with a recorded golden file.

Each scenario runs one fixed-strategy job to its end in-process with an offline author that
records what it saw, then reduces the job directory to a normalized record. ``invariants`` are
what plan.md (6, phase 5) says a fixed job keeps when the fixed pipeline runs on the
controller's tools: the configuration and the owner profile, the author's inputs byte for byte,
the public record and its events, the records under ``attempts/<n>/`` and what the run page
shows of the job, every file of the job directory (but the internal ones; a result page by the
data it shows, and whether its code is the shipped viewer's byte for byte), the report site,
verification bundle and delivery copy and the resources (one worktree, one run of the
preparation recipe). ``internal`` is what may change then: the journal's tools and lines and its
shape (its kinds of line and their keys, numbered by ``seq``), the checkpoints, the rewrite
progress and the run ledger fixed jobs keep since phase 5 (artifacts, candidate archive).

The resume tests (FixedResumeTests) stop a scenario's job at one
point of its stages (see POINTS), resume it as the owner would, and keep how its invariants then
differ from the uninterrupted job's. Today that is the events of the resume; besides, an
attempt stopped before a checkpoint sealed it is run again under
its number (the author is called again), a delivery resumed after its report site was written
reuses the site, and a candidate snapshot that was stopped leaves its partial folder.

After an intended change, record the golden again (the whole module, in one process: a resume
test compares with its scenario's record) and review its diff:
    cd tests && NANOLIZE_RECORD_FIXED_PARITY=1 ../.venv/bin/python -m unittest test_fixed_parity

The golden holds for the environment it was recorded in (see ``environment``); elsewhere the
comparison is skipped rather than failed, so record it locally to use it on another machine.

A line added to, or taken from, ``src/nanolize/runtime_guard.py`` above its launcher changes what
the golden holds for every failed check: a check runs through that launcher, whose source is the
guard's own, and its traceback (kept in ``attempts/<n>/verification.json``, and so in
``feedback.json``, ``verification.json`` and ``result.html``) names the launcher's line numbers.
Keep the guard's lines where they are, or record the golden again.
"""
import contextlib
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
import test_execution_installation as installation
from nanolize import capability_verification, confinement, execution, rewrite, rewrite_stages, run_dashboard
from nanolize import verification_bundle
from nanolize import viewer

GOLDEN = Path(__file__).with_name("fixed_parity_golden.json")
RECORDING = os.environ.get("NANOLIZE_RECORD_FIXED_PARITY") == "1"
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:[+-]\d\d:\d\d|Z)?")
DIGEST = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{64}|[0-9a-f]{40})(?![0-9a-f])")
TIMING = re.compile(r"duration")  # the only timing measurement fixed jobs record
# What else differs between two runs, which only the record's newer parts hold (see observed): random
# ids (uuid4 hex), the report site's folder (named by a prefix of its evidence digest), the delivery
# copy's folder (named by the time of delivery) and times as seconds since the epoch.
NAMES = [(re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])"), "<uuid>"),
         (re.compile(r"report-site-[0-9a-f]{24}"), "report-site-<digest>"),
         (re.compile(r"-nanolized-\d{8}-\d{6}"), "-nanolized-<stamp>")]
EPOCH = re.compile(r"epoch")
# A lending record's place among its job's (source_reference: "order"), which is a time in nanoseconds.
ORDER = "order"
# A commit's or digest's short form, which only the internal journal holds (a candidate's commit, an author request).
SHORT = [(re.compile(r"(?<![0-9a-f])[0-9a-f]{12}(?![0-9a-f])"), "<short>")]
# The job's own bookkeeping, whose files and lines may change with its tools (internal): checkpoints,
# the journal and the rewrite progress. Neither the run page nor any deliverable is read from them
# but for the checkpoint's phase and attempt, which the record keeps as internal too.
INTERNAL = ("checkpoints", "checkpoint.json", "checkpoint-seal.json", "operations.jsonl", "rewrite-progress.json",
            # Since phase 5 a fixed job keeps the run ledger too (job_tools.ledger), which no deliverable reads.
            "artifacts", "artifacts.lock", "candidates", "plans", "author-calls", "baselines",
            # What each author call reported it used and how long it ran (execution.AUTHOR_USAGE): lines of
            # times, which no deliverable reads; the attempt's runner.json carries the usage the run page shows.
            "author-usage.jsonl",
            # Where the job's checks ran and why (check_executor): a fact about the machine and how the job
            # was launched (its scheduler, NANOLIZE_CHECK_EXECUTOR), so it differs between two ways of running
            # the same tests; the folder holds a scheduler's batches.
            "check-executor.json", "check-batches")
# The data a result page embeds: compared as data, since its key order is not stable.
EMBEDDED = re.compile(r'(<script[^>]*type="application/json"[^>]*>)(.*?)(</script>)', re.S)
# A viewer page's data (viewer.write_capability_view: the result page and the report site's index).
VIEWER_DATA = re.compile(r'<script id="nanolize-data" type="application/json">(.*?)</script>', re.S)
ABSENT = "<absent>"


def normalize(value, run, timing=False):
    """``value`` with what differs between two runs of one scenario replaced; nothing else changes.

    - ``run`` (see Recorder.run_values), in order: this run's job directory, state root,
      repository root and fixture base directory (resolved and as given), the installation
      checks' temporary environment directory, the checkout's interpreter (so the golden holds
      for another checkout), the interpreter that one is made from, the account's directory for
      the temporary trees of checks and the job id (a random uuid4), each by a named placeholder;
    - ISO timestamps by <time>;
    - 40- and 64-hex runs (git commits, sha256 digests and ids derived from them) by <digest>:
      they bind run-specific paths, ids and commit times;
    - numbers under duration keys, at any depth, by <timing>.
    """
    if isinstance(value, dict):
        # Keys too: environment records are keyed by interpreter path.
        return {normalize(key, run): normalize(item, run, timing or bool(TIMING.search(key)))
                for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item, run, timing) for item in value]
    if isinstance(value, str):
        for pattern, placeholder in run:
            value = pattern.sub(placeholder, value)
        return DIGEST.sub("<digest>", TIME.sub("<time>", value))
    return "<timing>" if timing and type(value) in (int, float) else value


def observed(value, run):
    """normalize for the record's newer parts: run-specific names (NAMES) and numbers under epoch
    keys, at any depth, and a lending record's order number (ORDER) are replaced too. (The original
    parts keep plain normalize, as phase 0 recorded them, but for the delivery's result, which names
    each author call that was lent files by a random id.)"""
    def epochs(item):
        if isinstance(item, dict):
            return {key: "<time>" if (EPOCH.search(key) or key == ORDER) and type(inner) in (int, float)
                    else epochs(inner) for key, inner in item.items()}
        return [epochs(inner) for inner in item] if isinstance(item, list) else item
    return normalize(epochs(value), [*run, *NAMES])


def digest(value):
    """sha256 of normalized text, or of normalized JSON data with sorted keys."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def viewer_page(path):
    """A viewer page's embedded data and whether the page is exactly what the shipped viewer renders
    for that data (viewer.render_page: its markup, styles and scripts byte for byte), or None for any
    other file. The viewer's code is the same for every job and changes with the front end; only
    the data is what a job produced."""
    if path.suffix != ".html":
        return None
    text = path.read_bytes().decode("utf-8", errors="replace")
    found = VIEWER_DATA.search(text)
    try:
        payload = json.loads(found[1]) if found else None
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("plan"), dict):
        return None
    shipped = viewer.render_page(payload["plan"].get("name", "Capability plan"), payload, report="report" in payload)
    return payload, shipped == text


def content(path, run):
    """sha256 of one file's normalized content: JSON as data (so durations and epochs are normalized
    too), a viewer page rendered by the shipped viewer as its data only (see viewer_page), another
    page with its embedded data as data, other text as text, anything else as its bytes."""
    data = path.read_bytes()
    try:
        text = data.decode()
    except UnicodeDecodeError:
        return hashlib.sha256(data).hexdigest()
    if path.suffix == ".json":
        try:
            return digest(observed(json.loads(text), run))
        except ValueError:
            pass
    page = viewer_page(path)
    if page and page[1]:
        return digest(observed(page[0], run))
    if path.suffix == ".html":
        def data(found):
            try:
                return found[1] + json.dumps(observed(json.loads(found[2]), run), sort_keys=True) + found[3]
            except ValueError:
                return found[0]  # not data: compared as text
        text = EMBEDDED.sub(data, text)
    return digest(observed(text, run))


def tree(root, run, keep=lambda relative: True):
    """Every entry under ``root`` by its normalized relative path: a file's content (see content),
    "<link>" for a symbolic link, "<dir>" for an empty directory or a Git directory (not entered).
    ``keep(relative)`` leaves out what it refuses, and does not enter such a directory."""
    found = {}
    for directory, folders, files in os.walk(root):
        here = Path(directory)
        for name in list(folders):
            path = here / name
            relative = path.relative_to(root).as_posix()
            if not keep(relative) or path.is_symlink() or name == ".git":
                folders.remove(name)
                if keep(relative):
                    found[relative] = "<link>" if path.is_symlink() else "<dir>"
            elif not any(path.iterdir()):
                found[relative] = "<dir>"
        for name in files:
            path = here / name
            relative = path.relative_to(root).as_posix()
            if keep(relative):
                found[relative] = "<link>" if path.is_symlink() else content(path, run)
    # Files named by what a run makes up fall on one name (the lending records of a job's author calls,
    # each named by a random id): they are kept in the order of their content and numbered, so that the
    # record holds every one of them and does not depend on which name sorts last.
    named = {}
    for relative, value in sorted(found.items()):
        named.setdefault(observed(relative, run), []).append(value)
    return {name if len(values) == 1 else "%s #%d" % (name, number): value
            for name, values in sorted(named.items()) for number, value in enumerate(sorted(values), 1)}


def differences(record, base):
    """Where ``record`` differs from ``base``, two levels deep: {key: value} for a whole value, and
    {key: {subkey: value}} where both are objects; ABSENT for what ``record`` lacks."""
    found = {}
    for key in sorted(set(record) | set(base)):
        mine, theirs = record.get(key, ABSENT), base.get(key, ABSENT)
        if mine == theirs:
            continue
        if isinstance(mine, dict) and isinstance(theirs, dict):
            mine = {sub: mine.get(sub, ABSENT) for sub in sorted(set(mine) | set(theirs))
                    if mine.get(sub, ABSENT) != theirs.get(sub, ABSENT)}
        found[key] = mine
    return found


def load(path):
    return json.loads(path.read_text()) if path.is_file() else None


def environment():
    """What the records depend on besides nanolize's code. Hashed evidence names the base
    interpreter and the distributions of a fresh environment, and sizes are counted with tiktoken.
    The base interpreter is kept as a digest of where it is installed: the golden is committed, and
    names no directory of the machine it was recorded on."""
    try:
        tokenizer = metadata.version("tiktoken")
    except metadata.PackageNotFoundError:
        tokenizer = None
    return {"python": platform.python_version(), "platform": sys.platform,
            "base_prefix_sha256": hashlib.sha256(sys.base_prefix.encode()).hexdigest(), "tiktoken": tokenizer}


class Recorder:
    """Runs a scenario's job and compares its normalized record with the golden one."""

    maxDiff = None

    def run_job(self, **options):
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        return job

    def golden(self, *path):
        """The golden's record at ``path`` (keys), or None. Elsewhere than where it was recorded the
        test is skipped, and a missing record fails it."""
        golden = load(GOLDEN) or {}
        if golden.get("_environment") != environment():
            self.skipTest("The golden was recorded in another environment (" + json.dumps(golden.get("_environment"))
                          + "); record it here with NANOLIZE_RECORD_FIXED_PARITY=1 to compare")
        for key in path:
            golden = golden.get(key)
            if golden is None:
                self.fail("No golden record for " + "/".join(path) + "; record it with NANOLIZE_RECORD_FIXED_PARITY=1 "
                          "../.venv/bin/python -m unittest test_fixed_parity (from tests/) and review the diff")
        return golden

    def keep(self, path, value):
        """Save ``value`` as the golden's record at ``path`` (keys), with this environment."""
        golden = load(GOLDEN) or {}
        place = golden
        for key in path[:-1]:
            place = place.setdefault(key, {})
        place[path[-1]] = value
        golden["_environment"] = environment()
        GOLDEN.write_text(json.dumps(golden, sort_keys=True, indent=1) + "\n")

    def check(self, name, job, status):
        record = self.record(job)
        if RECORDING:
            self.assertEqual(record["invariants"]["public"]["status"], status)  # never record a missed scenario
            self.keep([name], record)
            return record
        golden = self.golden(name)
        for part in ("invariants", "internal"):
            for key in sorted(set(record[part]) | set(golden[part])):
                with self.subTest(part=part, key=key):
                    self.assertEqual(record[part].get(key), golden[part].get(key))
        self.assertEqual(record["invariants"]["public"]["status"], status)
        return record

    def run_values(self, job, job_dir):
        """What only this run has, as (pattern, placeholder) pairs for normalize, most specific first."""
        named = [(job_dir, "<job_dir>"), (self.state, "<state>"), (self.root, "<root>"), (self.base, "<base>")]
        run = [(re.escape(text), label) for path, label in named for text in dict.fromkeys(
            [os.path.realpath(path), str(path)])]
        # Installation checks run in a fresh environment under the system temporary directory.
        run += [(re.escape(text) + r"/nanolize-install-\w+", "<install_dir>")
                for text in dict.fromkeys([os.path.realpath(tempfile.gettempdir()), tempfile.gettempdir()])]
        # The checkout's interpreter, which installation evidence names.
        run += [(re.escape(text), "<python>")
                for text in dict.fromkeys([sys.executable, os.path.abspath(sys.executable)])]
        # The interpreter a virtual environment's one is made from, and where it is installed.
        run += [(re.escape(os.path.realpath(sys.executable)), "<base_python>"), (re.escape(sys.base_prefix), "<base_prefix>")]
        # The account's directory for the temporary trees of a job's checks (confinement.scratch_of), named
        # by the account's number: a job's configuration holds its own directory in it.
        scratch = confinement.scratch_of(job["job_id"])
        if scratch is not None:
            run += [(re.escape(text), "<scratch>") for text in dict.fromkeys(
                [os.path.realpath(scratch.parent), str(scratch.parent)])]
        run.append((job["job_id"], "<job_id>"))
        return [(re.compile(pattern), label) for pattern, label in run]

    def record(self, job):
        job_dir = self.private(job, "")
        run = self.run_values(job, job_dir)

        def norm(value):
            return normalize(value, run)

        def fingerprint(value):
            return None if value is None else {"sha256": digest(norm(value)), "keys": sorted(value)}

        config = load(job_dir / "config.json")
        public = norm(load(job_dir / "public.json"))
        control = job_dir / "authoring" / ".nanolize-rewrite"
        calls = int((control / "count").read_text()) if (control / "count").is_file() else 0
        journal = [json.loads(line) for line in (job_dir / "operations.jsonl").read_text().splitlines()]
        checkpoint = load(job_dir / "checkpoint.json")
        page = self.run_page(job_dir, config, run)
        sealed = page["freeze"].pop("checkpoint")  # the run page shows the checkpoint's phase, which is internal
        return {
            "invariants": {
                "config": {"keys": sorted(config), "strategy_present": "strategy" in config, "values": {
                    "max_attempts": config["max_attempts"], "mode": config["mode"],
                    "max_optimization_attempts": config["max_optimization_attempts"],
                    "installation_checks": [check["name"] for check in config["installation_checks"]]}},
                "author_calls": [{
                    "feedback": fingerprint(load(control / ("seen-%d.json" % n))),
                    "prompt_sha256": digest(norm((control / ("prompt-%d" % n)).read_text()))}
                    for n in range(1, calls + 1)],
                "public": {"status": public["status"], "phase": public["phase"],
                           "resume_available": public["resume_available"], "error": public.get("error"),
                           # The result names each author call that was lent files by its random id.
                           "result": observed(public.get("result"), run),
                           "events": [[event["phase"], event["message"]] for event in public["events"]]},
                "attempts": {directory.name: self.attempt(directory, norm, fingerprint) for directory in
                             sorted((job_dir / "attempts").iterdir(), key=lambda path: int(path.name))},
                "deliverables": {
                    "result_html": (job_dir / "result.html").is_file(),
                    "report_site": (job_dir / "report-site.json").is_file(),
                    "bundle_receipt": (load(job_dir / "bundle-receipt.json") or {}).get("status"),
                    "export": (load(job_dir / "export.json") or {}).get("status"),
                    "unresolved_failures": (job_dir / "unresolved-failures.json").is_file()},
                # The parts above are phase 0's; the ones below were added before phase 5 (see the module).
                "config_record": observed(config, run),
                "owner_profile": self.owner_profile(job),
                # Each author call's feedback.json and prompt as they were, not only as data.
                "author_inputs": [{
                    "feedback": digest(observed((control / ("seen-%d.json" % n)).read_text(), run))
                    if (control / ("seen-%d.json" % n)).is_file() else None,
                    "prompt": digest(observed((control / ("prompt-%d" % n)).read_text(), run))}
                    for n in range(1, calls + 1)],
                "public_record": observed({key: value for key, value in load(job_dir / "public.json").items()
                                           if key != "result"}, run),
                "run_page": page,
                # Every file of the job but its internal bookkeeping and the worktree's checkout (the
                # delivery copy holds the delivered tree): what the run page and each deliverable read.
                "files": tree(job_dir, run, keep=lambda relative: relative.split("/")[0] not in (*INTERNAL, "worktree")),
                # Whether each viewer page is the shipped viewer with its data (``files`` compares the data).
                "viewer_pages": {observed(path.relative_to(job_dir).as_posix(), run): page[1]
                                 for path in sorted(job_dir.glob("**/*.html")) if path.relative_to(job_dir).parts[0]
                                 not in (*INTERNAL, "worktree") and (page := viewer_page(path))},
                "delivery_copy": self.delivery_copy(job_dir, run),
                "resources": self.resources(run),
            },
            "internal": {
                "operations": [[entry["tool"], entry["caller"], entry["status"], entry.get("outcome")]
                               for entry in journal if entry["kind"] == "op"],
                "sessions": sum(entry["kind"] == "session" for entry in journal),
                "checkpoints": {"names": sorted(path.name for path in (job_dir / "checkpoints").glob("*.json")),
                                "phase": checkpoint["phase"], "attempt": checkpoint["attempt"]},
                "journal": observed(journal, [*run, *SHORT]),
                "journal_shape": self.journal_shape(journal),
                "checkpoint_keys": sorted(checkpoint),
                "progress": observed(load(job_dir / "rewrite-progress.json"), run),
                "run_page_checkpoint": sealed,
            },
        }

    def owner_profile(self, job):
        """Whether the saved configuration is still the owner's profile (what a later control of the
        job checks), or why not."""
        try:
            execution.ExecutionController.from_saved(self.state, job["job_id"])
        except ValueError as error:
            return str(error)
        return "matches the saved owner configuration"

    @staticmethod
    def run_page(job_dir, config, run):
        """What the run page shows of the job's progress (run_dashboard._job_progress)."""
        page = observed(run_dashboard._job_progress(job_dir, config), run)
        for attempt in page["attempts"]:
            attempt["head"] = attempt["head"] and "<head>"  # a commit's first 10 hex digits
        return page

    @staticmethod
    def delivery_copy(job_dir, run):
        """The one-commit repository delivered beside the original: its files, commit and branch."""
        record = load(job_dir / "export.json") or {}
        if record.get("status") != "saved":
            return None
        copy = Path(record["path"])

        def git(*arguments):
            return subprocess.run(["git", "-C", str(copy), *arguments], capture_output=True, text=True,
                                  check=True).stdout
        return {"files": tree(copy, run), "message": observed(git("log", "-1", "--format=%B"), run),
                "commits": int(git("rev-list", "--count", "HEAD")), "branch": git("symbolic-ref", "--short", "HEAD")}

    @staticmethod
    def journal_shape(journal):
        """The journal's kinds of line with the keys each kind holds, and whether ``seq`` numbers its
        lines from 1."""
        kinds = {}
        for entry in journal:
            kinds.setdefault(entry["kind"], set()).update(entry)
        return {"kinds": {kind: sorted(keys) for kind, keys in sorted(kinds.items())},
                "seq_numbers_lines": [entry.get("seq") for entry in journal] == list(range(1, len(journal) + 1))}

    def resources(self, run):
        """The repository's worktrees and branches, what lies beside it (the delivery copy) and how
        often the preparation recipe ran (see FixedParityTests.preparation_recipe)."""
        worktrees = [line.split(" ", 1)[1] for line in self.git("worktree", "list", "--porcelain").splitlines()
                     if line.startswith("worktree ")]
        runs = self.base / "preparation-runs"
        return {"worktrees": observed(worktrees, run),
                "branches": observed(self.git("for-each-ref", "--format=%(refname)", "refs/heads").split(), run),
                "beside_repository": sorted(observed([path.name for path in self.root.parent.iterdir()], run)),
                "preparation_runs": len(runs.read_text().splitlines()) if runs.is_file() else 0}

    @staticmethod
    def verification(report):
        if report is None:
            return None
        return {"status": report["status"], "verification_scope": report.get("verification_scope"),
                "budget_status": report.get("budget_status"),
                "checks": [[check["name"], check["status"], check.get("scope"), check.get("reason")]
                           for check in report["checks"]],
                "issues": sorted(issue["code"] for issue in report.get("issues", [])),
                "size": {key: report.get("actual_size", {}).get(key) for key in (
                    "complete", "total_tokens", "baseline_tokens", "target_percent", "retained_percent")},
                "ledger": report.get("obligation_ledger", {}).get("summary"),
                "rewrite_progress": report.get("rewrite_progress")}

    def attempt(self, directory, norm, fingerprint):
        def read(name):
            return norm(load(directory / name))
        runner, checks, installed = read("runner.json"), read("candidate-checks.json"), read("installation.json")
        decision, rejection = read("repair.json"), read("rejection.json")
        return {
            "runner": runner and {key: runner.get(key) for key in ("exit_code", "phase", "runner_invoked")},
            "candidate": (directory / "candidate.json").is_file(),
            "candidate_checks": checks and {"all_passed": checks["all_passed"], "results": [
                [result["name"], result["status"], result.get("exit_code")] for result in checks["results"]]},
            # The run page shows the targeted screen beside the full comparison.
            "screen": self.verification(read("targeted-verification.json")),
            "verification": self.verification(read("verification.json")),
            "installation": installed and {"status": installed["status"], "results": [
                [result["name"], result["status"]] for result in installed["results"]]},
            # A decision after rejected output names the rejection and carries no check lists.
            "repair": decision and {
                **{key: decision.get(key) for key in ("next_action", "reason", "retry", "stop_reason",
                                                      "failed_capabilities", "rejected_output")},
                "failed_checks": [check["id"] for check in decision["failed_checks"]]
                if "failed_checks" in decision else None},
            "feedback": fingerprint(load(directory / "feedback.json")),
            "author_feedback": fingerprint(load(directory / "author-feedback.json")),
            "rejection": rejection and {"reason": rejection["reason"],
                                        "categories": sorted(rejection.get("categories", {}))},
        }


# Where a resume test stops a job: "before" or "after" the n-th call of a stage kernel or of the
# public event writer, whose order the invariants fix (so the points stay where they are when the
# tools that call the kernels change). A point before the first checkpoint leaves nothing to resume.
KERNELS = {**{name: execution for name in (
    "_event", "_run_runner", "_commit", "_checks_phase", "_installation_phase",
    "_track_repair_round", "_install_control_feedback", "_result_view", "_deliver_report_site", "_export_delivery")},
    "verify_capability_scope": capability_verification, "integrate": rewrite,
    "export_verification_bundle": verification_bundle,
    **{name: rewrite_stages for name in ("restore", "discard_drafts", "remember")}}
# The events are counted from the worker's first one (the queued event is the submission's): 1 the
# worktree, 2 the baseline, 3 the sealed contract (said once the first checkpoint is written), 4 the
# first author call, and so on.
POINTS = {
    # Every step of one round: freezing, the author call and integration, each verification, acceptance, delivery.
    # "before _event 3" is a kill between the first checkpoint and the event that says the contract is sealed.
    "first_candidate_delivered": (
        "before _event 1", "after export_verification_bundle 1", "before _event 3", "before _event 4",
        "after _run_runner 1", "after integrate 1", "after _commit 1", "before _event 5", "after _checks_phase 2",
        "before _event 6", "after verify_capability_scope 1", "after _installation_phase 1",
        "after remember 1", "after _install_control_feedback 1", "after _result_view 1",
        "after _deliver_report_site 1", "after _export_delivery 1", "before _event 7"),
    # A repair round: the decision to repair, the repair author call and its acceptance.
    "repair_then_pass": (
        "after _track_repair_round 1", "after _install_control_feedback 1", "before _event 7", "after _event 7",
        "before _event 8", "after _run_runner 2", "after _commit 2", "after verify_capability_scope 2",
        "after _install_control_feedback 2"),
    # The stall stop and the restore of the best candidate.
    "stalled_repair_delivers_best": (
        "before _event 23", "after _event 23", "before _event 24", "after restore 1", "after integrate 6",
        "after verify_capability_scope 6", "before _event 27"),
    # Rejected output, before and after its decision.
    "rejected_output_then_retry": ("after discard_drafts 1", "before _event 5", "before _event 6"),
    "final_rejection_delivers_last_verified": (
        "after discard_drafts 1", "before _event 9", "before _event 10", "before _event 11"),
    "installation_checks": ("after _event 7", "after _installation_phase 1"),
    "preparation_recipe": ("before _event 4",),
}


@contextlib.contextmanager
def interrupt(point):
    """Raise fixture.Crash (a kill: no handler of the job sees it) at ``point`` (see POINTS)."""
    when, name, count = point.split()
    module = KERNELS[name]
    original, calls = getattr(module, name), []

    def stop(*args, **kwargs):
        calls.append(name)
        reached = len(calls) == int(count)
        if reached and when == "before":
            raise fixture.Crash(point)
        result = original(*args, **kwargs)
        if reached:
            raise fixture.Crash(point)
        return result
    with patch.object(module, name, stop):
        yield


class Resumes:
    """Generates a resume test per point of POINTS for the scenarios its class sets up."""

    def resumed(self, name, point):
        """Run scenario ``name``, stop it at ``point`` and resume it as ExecutionController.resume
        does (the worker then runs the pipeline): kept is whether it could be resumed, and how its
        invariants then differ from the uninterrupted job's (none before the first checkpoint)."""
        if RECORDING:
            whole = (load(GOLDEN) or {}).get(name, {}).get("invariants")
            if whole is None:
                self.fail("Record scenario " + name + " before its resumes (record the whole module at once)")
        else:
            whole, expected = self.golden(name, "invariants"), self.golden("_resumed", name, point)
        job, config = self.direct_job(self.controller(**getattr(self, name)()))
        with interrupt(point), self.assertRaises(fixture.Crash, msg="The job never reached " + point):
            execution._pipeline(config)
        job_dir = self.private(job, "")
        sealed = execution._has_checkpoint(job_dir)
        resumable = sealed and load(job_dir / "public.json")["status"] not in execution.TERMINAL
        if resumable:
            execution._recoverable_checkpoint(config)
            execution._event(job_dir, "queued", "Validated checkpoint accepted; resuming only unfinished stages.",
                             status="queued", reopen=True, cleanup_pending=False)
            execution._pipeline(config)
        found = {"resumable": resumable}
        if sealed:
            found["differences"] = differences(json.loads(json.dumps(self.record(job)["invariants"])), whole)
        if RECORDING:
            self.keep(["_resumed", name, point], found)
        else:
            self.assertEqual(found, expected)

    @classmethod
    def generate(cls, scenarios):
        for name in scenarios:
            for point in POINTS[name]:
                when, kernel, count = point.split()
                test = "test_" + name + "_resumes_" + when + "_" + kernel.strip("_") + "_" + count
                setattr(cls, test, lambda self, name=name, point=point: self.resumed(name, point))


class Scenarios(Recorder):
    """Jobs on the execution fixture's tiny repository; the parts contract counts failing tests.
    Each scenario sets up its author and returns the job's options."""

    def setUp(self):
        fixture.ExecutionTests.setUp(self)
        # Whether this machine can confine checks (bubblewrap, check_sandbox) is no part of the golden: the
        # scenarios run their checks as the account, as they did when the golden was first recorded, so a
        # record is the same on every machine and the preparation recipe's note beside the repository
        # (preparation_recipe) is kept, where a confined recipe's write outside its tree is not.
        unconfined = patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"})
        unconfined.start()
        self.addCleanup(unconfined.stop)

    git = fixture.ExecutionTests.git
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job
    write_runner = fixture.ExecutionTests.write_runner
    scripted_runner = fixture.ExecutionTests.scripted_runner
    parts_contract = repair.StalledRepairTests.parts_contract
    body_runner = repair.StalledRepairTests.body_runner
    owner_installation_checks = installation.ExecutionInstallationTests.installation_checks

    def first_candidate_delivered(self):
        self.body_runner([fixture.GOOD])
        return {}

    def repair_then_pass(self):
        self.parts_contract()
        self.body_runner([repair.B4, fixture.GOOD])
        return {}

    def stalled_repair_delivers_best(self):
        # Failing tests: 5, 3 (the best), 4, 4, 4; the stall stops repair and attempt 2 is restored.
        self.parts_contract()
        self.body_runner([repair.B4, repair.B2, repair.B3])
        return {"max_attempts": 9}

    def attempt_limit(self):
        self.parts_contract()
        self.body_runner([repair.B4, repair.B2, repair.B3])
        return {"max_attempts": 3}

    def rejected_output_then_retry(self):
        self.scripted_runner(["tests", "plain"])  # a verifier-owned test file, then plain correct code
        return {}

    def final_rejection_delivers_last_verified(self):
        self.scripted_runner(["bad", "tests"])
        return {"max_attempts": 2}

    def installation_checks(self):
        self.body_runner([fixture.GOOD])
        return {"installation_checks": self.owner_installation_checks(), "installation_python": sys.executable}

    def preparation_recipe(self):
        # The owner's preparation recipe notes each run in a file beside the repository. It runs as the
        # account ("sandbox": "none"): confined, a recipe has a temporary directory of its own in place
        # of the machine's, and the note would go with it when the recipe ends.
        self.body_runner([fixture.GOOD])
        notes = self.base / "preparation-runs"
        return {"prepare_checks": [{"name": "prepare", "sandbox": "none", "argv": [
            sys.executable, "-c", "import sys; open(sys.argv[1], 'a').write('ran\\n')", str(notes)]}]}


class FixedParityTests(Scenarios, unittest.TestCase):

    def test_first_candidate_delivered(self):
        self.check("first_candidate_delivered", self.run_job(**self.first_candidate_delivered()), "completed_with_gaps")

    def test_repair_then_pass(self):
        self.check("repair_then_pass", self.run_job(**self.repair_then_pass()), "completed_with_gaps")

    def test_stalled_repair_delivers_best(self):
        self.check("stalled_repair_delivers_best", self.run_job(**self.stalled_repair_delivers_best()),
                   "delivered_with_failures")

    def test_attempt_limit(self):
        self.check("attempt_limit", self.run_job(**self.attempt_limit()), "delivered_with_failures")

    def test_rejected_output_then_retry(self):
        self.check("rejected_output_then_retry", self.run_job(**self.rejected_output_then_retry()), "completed_with_gaps")

    def test_final_rejection_delivers_last_verified(self):
        self.check("final_rejection_delivers_last_verified",
                   self.run_job(**self.final_rejection_delivers_last_verified()), "delivered_with_failures")

    def test_installation_checks(self):
        self.check("installation_checks", self.run_job(**self.installation_checks()), "succeeded")

    def test_preparation_recipe_runs_once(self):
        record = self.check("preparation_recipe", self.run_job(**self.preparation_recipe()), "completed_with_gaps")
        self.assertEqual(record["invariants"]["resources"]["preparation_runs"], 1)
        self.assertEqual(len(record["invariants"]["resources"]["worktrees"]), 2)  # the repository's and the job's

    def test_interrupted_and_resumed(self):
        controller = self.controller(**self.first_candidate_delivered())
        job, config = self.direct_job(controller)
        # Killed after run_checks, inside compare_behavior; the resumed session verifies the candidate again.
        with fixture.crash_once(execution.scoped, "verify_capability_scope"), self.assertRaises(fixture.Crash):
            execution._pipeline(config)
        execution._event(config["job_dir"], "queued", "Resumed.", status="queued", reopen=True)
        execution._pipeline(config)
        record = self.check("interrupted_and_resumed", job, "completed_with_gaps")
        # An interruption changes the events only (the public record): everything else equals the
        # uninterrupted job. The journal (internal) keeps the stopped operation.
        whole = (load(GOLDEN) or {}).get("first_candidate_delivered", {}).get("invariants")
        if whole is not None:
            found = differences(json.loads(json.dumps(record["invariants"])), whole)
            self.assertEqual({key: sorted(value) for key, value in found.items()}, {
                "public": ["events"], "public_record": ["events"], "files": ["public.json"]})
        stopped = [entry for entry in record["internal"]["journal"] if entry["kind"] == "op" and entry["status"] == "error"]
        self.assertEqual([(entry["tool"], entry["error"], "message" in entry) for entry in stopped],
                         [("compare_behavior", "Crash", True)])


class FixedResumeTests(Scenarios, Resumes, unittest.TestCase):
    """A fixed job interrupted at one point and resumed (see POINTS)."""


FixedResumeTests.generate(POINTS)


if __name__ == "__main__":
    unittest.main()
