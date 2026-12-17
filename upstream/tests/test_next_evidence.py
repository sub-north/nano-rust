# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The evidence tools of the controller's final tool set: observations that need only the job's sealed
workspace, run in any order and again, and each keep one sealed artifact bound to what they saw."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_auto_repair as repair
import test_execution as fixture
import test_job_tools as tools
from nanolize import controller_memory, execution, job_debug, job_tools, records, rewrite
from nanolize.job_tools import (
    Refused, begin_session, freeze, history, invoke, ledger, read_journal, read_state, tool, verify,
)
from nanolize.strategies import fixed
from nanolize.strategies import controller as advice
from check_scenes import beside_the_tree

KINDS = ("checks", "verification", "installation")
GOOD, BAD = fixture.GOOD, fixture.BAD


def read(path):
    return json.loads(Path(path).read_text())


def save_candidate(ctx, body=GOOD):
    """What the controller's save_candidate leaves behind, by track A1's recipe: the drafts integrated
    and committed, archived as the next candidate, sealed in an edited checkpoint, then recorded."""
    config, job_dir, checkpoint = ctx.config, ctx.job_dir, ctx.checkpoint
    (job_dir / "authoring" / "core.py").write_text(body)
    rewrite.integrate(job_dir / "authoring", ctx.worktree, ctx.read("rewrite-state.json")["protected_files"],
                      baseline=ctx.read("baseline-result.json"))
    execution._commit(ctx.worktree)
    progress, attempt = execution._progress(config), checkpoint["attempt"] + 1
    record = ledger.archive(job_dir, progress, attempt, {"by": "author", "mode": "initial"},
                            execution._text_git(ctx.worktree, "rev-parse", "HEAD"))
    execution._checkpoint(config, "edited", checkpoint["frozen_hashes"], attempt, progress=progress)
    ctx.save("candidate", record)
    return {"outcome": "done", "candidate_id": record["id"]}


def newest(ctx, kind):
    """The evidence a later tool (acceptance, delivery) would find for the current candidate."""
    entry, content = ledger.latest(ctx.state, kind)
    return {"outcome": "ok", "id": entry and entry["id"], "status": content and content.get("status")}


class EvidenceTests(unittest.TestCase):
    """Real controller jobs, one tool call at a time."""
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    parts_contract = tools.JobToolTests.parts_contract

    def setUp(self):
        tools.JobToolTests.setUp(self)
        job_tools._load()
        for registry in (job_tools.TOOLS,):
            restore = patch.dict(registry)
            restore.start()
            self.addCleanup(restore.stop)
        # Stand-ins for tools other tracks build: a candidate as save_candidate leaves it, and a reader.
        tool("test_candidate", "rewrite", "Save the drafts as the next candidate.",
             params={"body": {"type": "string"}})(save_candidate)
        tool("test_newest", "verify", "The newest evidence of a kind bound to the current candidate.",
             params={"kind": {"type": "string"}}, required=("kind",), effects="read_state", neutral=True)(newest)

    def job(self, strategy="controller", **options):
        """A controller job (or a job of ``strategy``) with its contract sealed: (job, config, job directory)."""
        policy = {"controller_policy": {"runner_argv": [sys.executable, "-c", "pass"]}} if strategy == "controller" else {}
        controller = self.controller(strategy=strategy, **policy, **options)
        job, config = self.direct_job(controller, key=strategy)
        for name in freeze.order(config):
            self.assertNotIn(invoke(config, name)["outcome"], {"blocked", "failed"}, name)
        return job, config, self.private(job, "")

    def ops(self, directory):
        return [entry for entry in read_journal(directory) if entry["kind"] == "op"]

    def index(self, config, *kinds):
        """The ledger's index of the job's evidence, oldest first: (artifact id, candidate) pairs."""
        return [(item["id"], item["candidate"]) for item in ledger.index(read_state(config).history)
                if item["kind"] in (kinds or KINDS)]

    def current(self, config):
        """The id of the newest artifact of each evidence kind bound to the job's current candidate."""
        state = read_state(config)
        return {kind: (ledger.latest(state, kind)[0] or {}).get("id") for kind in KINDS}

    def script(self, name, text):
        path = self.base / name
        path.write_text(text)
        return [sys.executable, "-B", str(path)]

    def test_checks_run_before_any_candidate_without_comparing_and_never_run_a_retired_check(self):
        ran = self.base / "retired-ran"
        self.manifest["checks"].append({"name": "retired-check", "capabilities": ["extra"], "compare": "exit", "argv": [
            sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('ran')", str(ran)]})
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": [sys.executable, "-c", "pass"]}],
                                          prepare_checks=[{"name": "setup", "argv": [sys.executable, "-c", "pass"]}])
        ran.unlink(missing_ok=True)  # freezing the baseline observed the original's own checks
        base = self.git("rev-parse", "HEAD")
        # A prepared original: the baseline the freeze captured no longer describes it.
        self.assertEqual(invoke(config, "prepare_environment", {"target": "original"})["outcome"], "passed")
        # Checks need no baseline to compare with. Named: a controller job's run_checks without check_names runs
        # the owner's delivery checks alone (implementation plan S7).
        result = invoke(config, "run_checks", {"check_names": ["check-1", "candidate-check-1"]})
        self.assertEqual({key: result[key] for key in ("outcome", "scope", "checks", "passed", "not_passed")},
                         {"outcome": "passed", "scope": "full", "checks": 2, "passed": 2, "not_passed": []})
        self.assertFalse(ran.exists())  # the retired capability's check is outside the contract
        record = read(directory / "artifacts" / (result["artifact"] + ".json"))
        self.assertEqual(([row["name"] for row in record["behavior"]], [row["name"] for row in record["results"]],
                          record["all_passed"]), (["core-contract"], ["owner-gate"], True))
        self.assertEqual(invoke(config, "run_checks", {"check_names": ["check-2"]})["outcome"], "blocked")
        # Only a comparison needs the original baseline, and says so instead of failing.
        refused = invoke(config, "compare_behavior")
        self.assertEqual((refused["outcome"], "run capture_baseline" in refused["reason"]), ("blocked", True))
        self.assertFalse(invoke(config, "capture_baseline")["reused"])
        compared = invoke(config, "compare_behavior")  # the original against itself
        self.assertEqual((compared["outcome"], compared["baseline"]), ("checks_passed", "baseline-4"))
        self.assertEqual(invoke(config, "check_installation")["outcome"], "not_configured")
        # Each observed the unchanged worktree: bound to the base commit and to no candidate.
        lines = [entry for entry in self.ops(directory) if entry.get("artifacts")
                 and entry["artifacts"][0]["kind"] in KINDS]
        self.assertEqual([entry["artifacts"][0]["kind"] for entry in lines], list(KINDS))
        for entry in lines:
            self.assertEqual((entry["candidate"], entry["binding"]["candidate"], entry["binding"]["commit"]),
                             (None, None, base))
        self.assertEqual(self.current(config), {"checks": "checks-3", "verification": "verification-5",
                                                "installation": "installation-6"})
        self.assertEqual(execution._candidate_tree(directory / "worktree"), read(directory / "checkpoint.json")["candidate_tree"])
        self.assertTrue((directory / "attempts" / "0" / "verification.json").is_file())  # what the run page reads
        # Before the job's workspace is sealed there is nothing to bind an observation to.
        unsealed = tools.state(config={"job_dir": str(directory), "job_id": "a" * 32, "strategy": {"name": "controller"}})
        for name in ("run_checks", "run_benchmark", "compare_behavior", "check_installation"):
            self.assertIn("no sealed workspace", job_tools.lookup(name).requires(unsealed))

    def test_the_tools_wait_for_the_sealed_contract_though_both_worktrees_and_a_baseline_exist(self):
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]})
        job, config = self.direct_job(controller, key="controller")
        for name in freeze.NEXT_ORDER[:2]:  # create_workspace, capture_baseline
            self.assertNotIn(invoke(config, name)["outcome"], {"blocked", "failed"}, name)
        directory = self.private(job, "")
        # The contract may still change (designed tests) and no tree is sealed to bind an observation to.
        for name, params in (("run_checks", {}), ("compare_behavior", {}), ("check_installation", {}),
                             ("run_benchmark", {"check_names": ["check-1"]})):
            self.assertEqual(invoke(config, name, params),
                             {"outcome": "blocked", "reason": "The job has no sealed workspace to observe yet"}, name)
        self.assertEqual([item["kind"] for item in ledger.index(read_state(config).history)], ["baseline"])
        for name in freeze.NEXT_ORDER[2:]:
            self.assertNotIn(invoke(config, name)["outcome"], {"blocked", "failed"}, name)
        compared = invoke(config, "compare_behavior")  # the freeze's baseline, reused
        self.assertEqual((compared["outcome"], compared["baseline"]), ("checks_passed", "baseline-1"))
        self.assertFalse((directory / "baseline.json").exists())  # the fixed pipeline's wrapper; this job has none

    def test_the_tools_run_in_any_order_and_again_and_every_observation_is_kept(self):
        beside_the_tree(self)
        # An owner delivery check that fails the first time it runs and passes from then on.
        flaky = self.script("flaky.py", "from pathlib import Path\nimport sys\nseen = Path(sys.argv[1])\n"
                            "code = 0 if seen.exists() else 1\nseen.write_text('seen')\nsys.exit(code)\n")
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": [*flaky, str(self.base / "seen")]}])
        self.assertEqual(invoke(config, "test_candidate")["candidate_id"], "candidate-1")
        # The pipeline's order is checks, comparison, installation, each once; none of that applies.
        order = ["check_installation", "compare_behavior", "run_checks", "compare_behavior", "run_checks",
                 "check_installation"]
        outcomes = [invoke(config, name)["outcome"] for name in order]
        self.assertEqual(outcomes, ["not_configured", "checks_passed", "failed", "checks_passed", "passed",
                                    "not_configured"])  # a failed check is a result, never an exception
        # One artifact per call, in order, all bound to the candidate; none replaced another.
        self.assertEqual(self.index(config), [
            ("installation-2", "candidate-1"), ("verification-3", "candidate-1"), ("checks-4", "candidate-1"),
            ("verification-5", "candidate-1"), ("checks-6", "candidate-1"), ("installation-7", "candidate-1")])
        self.assertEqual([read(directory / "artifacts" / name)["status"] for name in ("checks-4.json", "checks-6.json")],
                         ["failed", "passed"])
        bindings = [entry["binding"] for entry in self.ops(directory)
                    if entry.get("artifacts") and entry["tool"] != "capture_baseline"]  # the freeze's baseline
        self.assertEqual(bindings[1:], [bindings[1]] * 6)  # one binding: the candidate, its commit and tree
        self.assertEqual((bindings[1]["candidate"], bindings[0]["candidate"]), ("candidate-1", None))
        self.assertEqual(self.current(config), {"checks": "checks-6", "verification": "verification-5",
                                                "installation": "installation-7"})
        # The candidate's own record is its newest full observation; the artifacts keep them all.
        self.assertEqual(read(directory / "attempts" / "1" / "candidate-checks.json"), read(directory / "artifacts" / "checks-6.json"))
        self.assertEqual(read(directory / "attempts" / "1" / "verification.json"), read(directory / "artifacts" / "verification-5.json"))

    def test_a_comparison_is_held_to_the_bound_it_is_read_with_before_anything_keeps_it(self):
        from nanolize import verification
        job, config, directory = self.job()
        self.assertEqual(invoke(config, "test_candidate")["candidate_id"], "candidate-1")
        whole = invoke(config, "compare_behavior")
        self.assertNotIn("given_up", read(directory / "artifacts" / (whole["artifact"] + ".json")))
        # A bound of one byte: the record gives up what it may, and says that it is too large still.
        with patch.object(verification, "MAX_COMPARISON_BYTES", verification._COMPARISON_MARGIN + 1):
            held = invoke(config, "compare_behavior")
        artifact = read(directory / "artifacts" / (held["artifact"] + ".json"))
        self.assertEqual({key: artifact["given_up"].get(key) for key in ("reason", "limit", "still_too_large")},
                         {"reason": "records_too_large", "limit": 1, "still_too_large": True})
        # The ledger's artifact and the attempt's record are the one record, and the call returned what it found.
        self.assertEqual(read(directory / "attempts" / "1" / "verification.json"), artifact)
        self.assertEqual({key: value for key, value in held.items() if key != "artifact"},
                         {key: value for key, value in whole.items() if key != "artifact"})

    def test_a_new_candidate_makes_earlier_evidence_stale_and_restored_bytes_need_fresh_evidence(self):
        job, config, directory = self.job()
        invoke(config, "test_candidate")
        for name in ("run_checks", "compare_behavior", "check_installation"):  # the behavior check by name (S7)
            invoke(config, name, {"check_names": ["check-1"]} if name == "run_checks" else {})
        first = self.current(config)
        self.assertEqual(first, {"checks": "checks-2", "verification": "verification-3", "installation": "installation-4"})
        tree = read(directory / "checkpoint.json")["candidate_tree"]["files"]
        invoke(config, "test_candidate", {"body": GOOD + "# another candidate\n"})
        self.assertEqual(self.current(config), dict.fromkeys(KINDS))  # nothing observed on candidate-2 yet
        self.assertEqual(len(self.index(config)), 3)  # the earlier observations stay on record
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.current(config)["verification"], "verification-5")
        # The first candidate's bytes again are a new candidate: its old pass is not this one's.
        self.assertEqual(invoke(config, "test_candidate", {"body": GOOD})["candidate_id"], "candidate-3")
        self.assertEqual(read(directory / "checkpoint.json")["candidate_tree"]["files"], tree)
        self.assertEqual(self.current(config), dict.fromkeys(KINDS))
        invoke(config, "compare_behavior")
        self.assertEqual(self.index(config, "verification"), [("verification-3", "candidate-1"),
                                                             ("verification-5", "candidate-2"),
                                                             ("verification-6", "candidate-3")])
        self.assertEqual(self.current(config)["verification"], "verification-6")

    def test_a_named_comparison_is_targeted_runs_once_and_needs_no_verified_candidate(self):
        self.parts_contract()
        job, config, directory = self.job()
        invoke(config, "test_candidate")
        kernel, calls = execution.scoped.verify_capability_scope, []

        def counted(*args, **kwargs):
            calls.append(kwargs.get("_check_names"))
            return kernel(*args, **kwargs)
        with patch.object(execution.scoped, "verify_capability_scope", counted):
            # The pipeline's screen follows a fully verified candidate and, once clear, compares in full.
            targeted = invoke(config, "compare_behavior", {"check_names": ["check-2"]})
            self.assertEqual((targeted["outcome"], targeted["scope"], calls), ("unverified", "targeted", [["parts-contract"]]))
            self.assertEqual(self.index(config), [("verification-2", "candidate-1")])
            report = read(directory / "artifacts" / "verification-2.json")
            self.assertEqual((report["verification_scope"], [check["current"].get("reason") for check in report["checks"]]),
                             ("targeted", ["deferred_repair_check", None]))
            self.assertEqual(read(directory / "attempts" / "1" / "targeted-verification.json"), report)
            self.assertFalse((directory / "attempts" / "1" / "verification.json").exists())  # no full comparison yet
            # Leaving no retained check out is a full comparison, however it was asked for.
            full = invoke(config, "compare_behavior", {"check_names": ["check-2", "check-1"]})
            self.assertEqual((full["outcome"], full["scope"], calls[1]), ("checks_passed", "full", ["core-contract", "parts-contract"]))
            self.assertEqual(invoke(config, "compare_behavior")["scope"], "full")
            self.assertEqual(calls[2:], [None])
            for names in (["check-3"], ["parts-contract"], ["candidate-check-1"]):  # no such check, a name, not a behavior check
                refused = invoke(config, "compare_behavior", {"check_names": names})
                self.assertEqual((refused["outcome"], "check-N" in refused["reason"]), ("blocked", True))
            self.assertEqual(len(calls), 3)  # a refused call compared nothing
        self.assertEqual(self.current(config)["verification"], "verification-4")
        self.assertEqual(read(directory / "attempts" / "1" / "verification.json"),
                         read(directory / "artifacts" / "verification-4.json"))
        self.assertFalse((directory / "verification.json").exists())  # the fixed pipeline's record, not an observation's

    def test_a_check_may_leave_a_file_behind_but_one_that_changes_the_candidate_is_an_error(self):
        beside_the_tree(self)
        trigger = self.base / "change-now"
        leave = [sys.executable, "-c", "open('leftover.txt', 'w').write('x')"]
        change = [sys.executable, "-c", "import os, sys\nif os.path.exists(sys.argv[1]): open('core.py', 'a').write('# changed\\n')",
                  str(trigger)]
        job, config, directory = self.job(candidate_checks=[{"name": "leaves-a-file", "argv": leave},
                                                            {"name": "changes-source", "argv": change}])
        invoke(config, "test_candidate")
        self.assertEqual(invoke(config, "run_checks")["outcome"], "passed")
        self.assertFalse((directory / "worktree" / "leftover.txt").exists())  # plugin's candidate protection
        self.assertEqual(read(directory / "attempts" / "1" / "warnings.json"),
                         {"untracked_files_removed_after_candidate_checks": 1})
        self.assertEqual(self.index(config), [("checks-2", "candidate-1")])
        trigger.write_text("")
        with self.assertRaises(execution.CandidateChangedByChecks):
            invoke(config, "run_checks")
        self.assertEqual(self.index(config), [("checks-2", "candidate-1")])  # what a changed candidate showed is no evidence
        failed = self.ops(directory)[-1]
        self.assertEqual((failed["tool"], failed["status"], failed["error"], "artifacts" in failed),
                         ("run_checks", "error", "CandidateChangedByChecks", False))
        self.assertEqual(len(list((directory / "artifacts").glob("checks-*.json"))), 1)

    def test_a_worktree_or_binding_that_changed_is_an_error_and_nothing_is_kept(self):
        beside_the_tree(self)
        # A check whose executable rewrites itself while it runs: it ran in another environment than it started in.
        program = self.base / "self-changing"
        program.write_text("#!/bin/sh\necho '# ran' >> \"$0\"\n")
        program.chmod(0o755)
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": [str(program)]}])
        invoke(config, "test_candidate")
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        with self.assertRaisesRegex(RuntimeError, "binding .*check environment.* changed during candidate checks"):
            invoke(config, "run_checks")
        self.assertEqual(self.index(config), [("verification-2", "candidate-1")])
        self.assertEqual(self.ops(directory)[-1]["status"], "error")
        # Any part of the binding counts, also the state head's (an owner revision cannot be made while a tool
        # runs: job-authorize takes the job's execution lock).
        revised, head = self.base / "revised", ledger.head
        with patch.object(ledger, "head", lambda progress: {
                **head(progress), "owner_revision": "revision-1" if revised.exists() else "initial"}):
            with patch.object(execution.scoped, "verify_capability_scope", side_effect=lambda *args, **kwargs: (
                    revised.write_text(""), {"status": "checks_passed", "checks": []})[1]):
                with self.assertRaisesRegex(RuntimeError, "binding .* changed during verification"):
                    invoke(config, "compare_behavior")
        self.assertEqual(self.index(config), [("verification-2", "candidate-1")])
        # The worktree stopped being the sealed candidate: an added resource, then changed source.
        resource = directory / "worktree" / "resource.dat"
        resource.write_text("different input")
        for name, params in (("compare_behavior", {}), ("run_checks", {"check_names": ["check-1"]}), ("check_installation", {}),
                             ("run_benchmark", {"check_names": ["check-1"]})):
            with self.assertRaisesRegex(RuntimeError, "not its sealed candidate"):
                invoke(config, name, params)
        resource.unlink()
        (directory / "worktree" / "core.py").write_text(BAD)
        with self.assertRaisesRegex(RuntimeError, "not its sealed candidate"):
            invoke(config, "compare_behavior")
        self.assertEqual(self.index(config), [("verification-2", "candidate-1")])  # no observation of other bytes
        with self.assertRaises(execution.CheckpointInvalid):
            execution._validate_checkpoint(config)  # as delivery validates before it uses the earlier pass
        # A resume returns the worktree to the sealed candidate, which the earlier pass was observed on.
        execution._recover_checkpoint(config)
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.current(config)["verification"], "verification-3")

    def test_evidence_is_sealed_survives_a_resume_and_a_fork_and_a_changed_artifact_stops_recovery(self):
        job, config, directory = self.job()
        invoke(config, "test_candidate")
        sealed = read(directory / "checkpoint.json")
        for name in ("run_checks", "compare_behavior", "check_installation"):
            invoke(config, name, {"check_names": ["check-1"]} if name == "run_checks" else {})  # by name (S7)
        current = self.current(config)
        self.assertEqual(current, {"checks": "checks-2", "verification": "verification-3", "installation": "installation-4"})
        record = read(directory / "checkpoint.json")
        files = {str(directory / "artifacts" / (name + ".json")) for name in current.values()}
        self.assertEqual(set(record["artifact_hashes"]) - set(sealed["artifact_hashes"]), files)
        # Sealing an observation changes nothing else of the checkpoint.
        self.assertEqual({key: value for key, value in record.items() if key != "artifact_hashes"},
                         {key: value for key, value in sealed.items() if key != "artifact_hashes"})
        self.assertEqual(execution._validate_checkpoint(config)["phase"], "edited")
        self.assertEqual(read_state(config).progress, record["progress"])
        # A resumed worker recovers the checkpoint and starts a session: the evidence is still current.
        execution._recover_checkpoint(config)
        begin_session(directory, "resume")
        state = read_state(config)
        self.assertEqual((state.ops, state.phase, self.current(config)), ((), "edited", current))
        # A fork carries the sealed observations with the job.
        fork = Path(job_debug.fork(directory, self.base / "fork")["fork"])
        self.assertEqual(self.current(read(fork / "config.json")), current)
        # Changed bytes of a sealed observation refuse the job; they are never observed again in silence.
        (directory / "artifacts" / "verification-3.json").write_text("{}")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence or checkpoint artifacts changed"):
            execution._recover_checkpoint(config)

    def test_a_killed_observation_leaves_no_evidence_and_the_next_one_starts_clean(self):
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": [sys.executable, "-c", "pass"]}])
        invoke(config, "test_candidate")
        sealed = read(directory / "checkpoint.json")
        with fixture.crash_once(execution.checks_api, "_run_check", lambda root, check: check["name"] == "owner-gate"):
            with self.assertRaises(fixture.Crash):
                invoke(config, "run_checks")  # killed after the behavior check ran
        self.assertEqual((self.index(config), read(directory / "checkpoint.json")), ([], sealed))
        self.assertEqual((self.ops(directory)[-1]["status"], "artifacts" in self.ops(directory)[-1]), ("error", False))
        self.assertFalse((directory / "attempts" / "1" / "candidate-checks.json").exists())
        execution._recover_checkpoint(config)
        self.assertEqual(invoke(config, "run_checks")["outcome"], "passed")
        self.assertEqual(self.index(config), [("checks-2", "candidate-1")])

    def test_checks_are_named_and_reported_by_id_and_never_by_name_or_output(self):
        self.parts_contract()
        secret = [sys.executable, "-c", "import sys; print('PRIVATE-OUTPUT'); sys.exit(3)"]
        job, config, directory = self.job(candidate_checks=[{"name": "owner-private-gate", "argv": secret},
                                                            {"name": "owner-second-gate", "argv": [sys.executable, "-c", "pass"]}])
        invoke(config, "test_candidate", {"body": BAD})
        every = {"check_names": ["check-1", "check-2", "candidate-check-1", "candidate-check-2"]}  # S7: by name
        results = [invoke(config, name, params, caller=advice.CALLER) for name, params in (
            ("run_checks", every), ("run_checks", {"check_names": ["candidate-check-1", "check-1"]}),
            ("run_benchmark", {"check_names": ["candidate-check-2"]}), ("compare_behavior", {}),
            ("compare_behavior", {"check_names": ["check-1"]}))]
        self.assertEqual([item["outcome"] for item in results], ["failed", "failed", "passed", "regressed", "regressed"])
        self.assertEqual((results[0]["checks"], results[0]["passed"], results[0]["not_passed_total"], results[0]["not_passed"]),
                         (4, 1, 3, [{"id": "check-1", "status": "failed", "exit_code": 1},
                                    {"id": "check-2", "status": "failed", "exit_code": 1},
                                    {"id": "candidate-check-1", "status": "failed", "exit_code": 3}]))
        self.assertEqual((results[1]["scope"], [row["id"] for row in results[1]["not_passed"]]),
                         ("targeted", ["check-1", "candidate-check-1"]))  # in the job's order, whatever the caller's
        self.assertEqual((results[3]["failed_checks"], results[3]["failed_capabilities"], results[4]["scope"]),
                         (["check-1", "check-2"], ["core"], "targeted"))
        # Whether the owner's delivery checks passed is known only from a run of every one of them.
        kept = [read(directory / "artifacts" / (item["artifact"] + ".json")) for item in results[:3]]
        self.assertEqual([record["all_passed"] for record in kept], [False, None, None])
        self.assertEqual(read(directory / "attempts" / "1" / "candidate-checks.json"), kept[0])  # what the run page shows
        # What the controller is shown of these calls, and its catalog, name no check and carry no output.
        shown = json.dumps([history.view(entry, advice.CALLER, full=True) for entry in self.ops(directory)]
                           + [item for item in job_tools.catalog(read_state(config))])
        for private in ("core-contract", "parts-contract", "owner-private-gate", "owner-second-gate", "PRIVATE-OUTPUT",
                        "test_core.py", str(directory)):
            self.assertNotIn(private, shown)
        self.assertIn("PRIVATE-OUTPUT", (directory / "artifacts" / (results[0]["artifact"] + ".json")).read_text())
        # A check is named by the id the contract and the handoff show; a name, even a real one, is refused.
        listed = {item["name"]: item for item in job_tools.catalog(read_state(config))}
        for name in ("run_checks", "run_benchmark", "compare_behavior"):
            self.assertIn("check-N", listed[name]["summary"])
            self.assertIn("never check names", listed[name]["summary"])
            for names in (["core-contract"], ["owner-private-gate"], ["check-9"], ["candidate-check-3"]):
                refused = invoke(config, name, {"check_names": names})
                self.assertEqual((refused["outcome"], names[0] in refused["reason"]), ("blocked", True), (name, names))
            # Nothing (but for run_checks, where it runs none of the checks: the fixed pipeline's run of the owner's
            # delivery checks when there are none), one check twice, not a list.
            for names in ([[]] if name != "run_checks" else []) + [["check-1", "check-1"], "check-1"]:
                with self.assertRaises(ValueError):
                    invoke(config, name, {"check_names": names})
        self.assertEqual(listed["run_benchmark"]["params"]["required"], ["check_names"])
        with self.assertRaises(ValueError):
            invoke(config, "run_benchmark")
        self.assertEqual(len(self.index(config)), 5)  # no refused call observed anything

    def test_a_benchmark_is_a_run_of_the_named_checks_with_their_durations_and_its_limits(self):
        slow = [sys.executable, "-c", "import time; time.sleep(0.2)"]
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": slow}])
        timed = invoke(config, "run_benchmark", {"check_names": ["candidate-check-1", "check-1"]})
        self.assertEqual((timed["outcome"], timed["scope"], list(timed["seconds"])), ("passed", "full", ["check-1", "candidate-check-1"]))
        self.assertGreaterEqual(timed["seconds"]["candidate-check-1"], 0.2)
        self.assertEqual(timed["limitations"], verify.TIMING_LIMITS)
        self.assertIn("Durations describe these runs only", timed["limitations"][0])
        # The same observation run_checks keeps, under the same kind, so it is evidence like any other run.
        entry = self.ops(directory)[-1]
        self.assertEqual((entry["tool"], [item["kind"] for item in entry["artifacts"]]), ("run_benchmark", ["checks"]))
        record = read(directory / "artifacts" / (timed["artifact"] + ".json"))
        self.assertEqual((set(record), record["all_passed"], record["results"][0]["duration_seconds"]),
                         ({"results", "behavior", "all_passed", "scope", "status"}, True, timed["seconds"]["candidate-check-1"]))
        self.assertNotIn("seconds", invoke(config, "run_checks"))

    def test_the_handoff_follows_what_the_tools_observed_on_each_candidate(self):
        job, config, directory = self.job()

        def issue():
            issues = controller_memory.feedback(config, read_state(config))["issues"]
            return [(item["current_obligation_id"], item["status"], item["failure_count"], item["reopened_count"],
                     [seen["candidate"] for seen in item["observations"]]) for item in issues]
        invoke(config, "test_candidate", {"body": BAD})
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "regressed")
        self.assertEqual(issue(), [("check-1", "unresolved", 1, 0, ["candidate-1"])])
        invoke(config, "test_candidate")  # the repair
        self.assertEqual(issue(), [("check-1", "awaiting_retest", 1, 0, ["candidate-1"])])
        self.assertEqual(invoke(config, "compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(issue(), [("check-1", "verified_resolved", 1, 0, ["candidate-1", "candidate-2"])])
        # The failing bytes again, as a restore of the first candidate brings them back: candidate-1's comparison is
        # of this code, so the issue is unresolved on it, as acceptance reads that comparison (ledger.current, decision
        # 75; it said awaiting_retest by candidate id), though nothing was observed on candidate-3 itself.
        invoke(config, "test_candidate", {"body": BAD})
        self.assertEqual(issue(), [("check-1", "unresolved", 1, 0, ["candidate-1", "candidate-2"])])
        self.assertIsNone(self.current(config)["verification"])
        self.assertEqual(ledger.current(read_state(config), "verification")[0]["candidate"], "candidate-1")
        invoke(config, "compare_behavior")
        self.assertEqual(issue(), [("check-1", "unresolved", 2, 1, ["candidate-1", "candidate-2", "candidate-3"])])

    def test_acceptance_reads_what_the_tools_observed_and_the_newest_observation_of_each_kind_counts(self):
        self.parts_contract()
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": [sys.executable, "-c", "pass"]}])
        invoke(config, "test_candidate")
        for name in ("compare_behavior", "check_installation"):
            invoke(config, name)

        def gaps():
            report = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
            return report["gaps"], report["failed"], report["details"]
        # A run that left the owner's delivery check out says nothing of it: a gap, not a failure.
        invoke(config, "run_checks", {"check_names": ["check-1", "check-2"]})
        missing, failed, details = gaps()
        self.assertEqual((missing, failed, details[missing[0]]["not_run"]),
                         (["owner_delivery_checks_not_passed"], False, ["candidate-check-1"]))
        invoke(config, "run_benchmark", {"check_names": ["candidate-check-1"]})  # a benchmark is a run like any other
        self.assertEqual(gaps(), ([], False, {}))
        # Once every owner delivery check ran on this code, a later run that leaves one out displaces nothing
        # (ledger.current), and neither does a targeted comparison after the full one: it is a screen.
        invoke(config, "run_checks", {"check_names": ["check-1", "check-2"]})
        invoke(config, "compare_behavior", {"check_names": ["check-2"]})
        self.assertEqual(gaps(), ([], False, {}))
        state = read_state(config)
        runs = [op["artifacts"][0]["id"] for op in state.history if op["tool"] in ("run_checks", "run_benchmark")]
        comparisons = [op["artifacts"][0]["id"] for op in state.history if op["tool"] == "compare_behavior"]
        self.assertEqual([(ledger.latest(state, kind)[0]["id"], ledger.current(state, kind)[0]["id"])
                          for kind in ("checks", "verification")],
                         [(runs[2], runs[1]), (comparisons[1], comparisons[0])])

    def test_a_sealed_job_waits_for_no_task_benchmark_and_keeps_no_record_of_one(self):
        job, config, directory = self.job()
        sealed = next(entry for entry in self.ops(directory) if entry["tool"] == "seal_contract")
        self.assertEqual((sealed["status"], "task_effort" in sealed["result"]), ("ok", False))
        state = read_state(config)
        self.assertNotIn("task_effort_preparation", state.progress)
        self.assertIsNone(job_tools.lookup("run_agent").requires(state))  # the first author call may start at once
        self.assertNotIn("task_effort", config)
        self.assertNotIn("task_effort_enabled", config["selection"])
        self.assertFalse(any((directory / name).exists() for name in ("task-effort", "task-effort-baseline.json")))

    def test_a_tool_called_by_hand_observes_in_a_workers_environment_and_finds_its_evidence(self):
        marker = "NANOLIZE_EVIDENCE_SHELL_ONLY"
        gate = [sys.executable, "-c", "import os, sys; sys.exit(sys.argv[1] in os.environ)", marker]
        job, config, directory = self.job(candidate_checks=[{"name": "owner-gate", "argv": gate}])
        with patch.dict(os.environ, execution._worker_environment(), clear=True):  # a job worker's process
            invoke(config, "test_candidate")
            self.assertEqual(invoke(config, "run_checks", caller=advice.CALLER)["outcome"], "passed")
        bound = self.ops(directory)[-1]["binding"]
        fork = Path(job_debug.fork(directory, self.base / "fork")["fork"])
        forked = read(fork / "config.json")
        # The owner's shell exports more than a worker gets, part of it in every check's environment, and
        # starts nanolize through another name of the same interpreter (python3, a console script's shebang).
        link = self.base / "python-by-another-name"
        link.symlink_to(os.path.realpath(sys.executable))
        with patch.dict(os.environ, {marker: "1", "VIRTUAL_ENV": str(self.base / "venv")}), \
                patch.object(sys, "executable", str(link)):
            shell = dict(os.environ)
            self.assertNotEqual(ledger.binding(read_state(forked))["environment"], bound["environment"])
            self.assertEqual(job_debug.call(fork, "get_run_state", allow_execution=True)["binding"], bound)
            found = job_debug.call(fork, "test_newest", {"kind": "checks"}, allow_execution=True)
            self.assertEqual((found["id"], found["status"]), ("checks-2", "passed"))  # the worker's observation
            self.assertEqual(job_debug.call(fork, "run_checks", allow_execution=True)["outcome"], "passed")
            by_hand = self.ops(fork)[-1]
            self.assertEqual((by_hand["caller"], by_hand["binding"]), ("owner", bound))
            with self.assertRaises(ValueError):
                job_debug.call(fork, "run_checks", {"check_names": "check-1"}, allow_execution=True)
            self.assertEqual(dict(os.environ), shell)  # the owner's process has its own environment back
            # Any other caller in this shell runs the checks in the shell's environment, as before.
            self.assertEqual(invoke(config, "run_checks")["outcome"], "failed")
            self.assertNotEqual(self.ops(directory)[-1]["binding"], bound)


class BindingTests(unittest.TestCase):
    """The check environment a binding names is the same however nanolize was started, and its cost does
    not grow with checks that share their environment."""

    def state(self, directory, checks):
        return tools.state("edited", 1, config={"job_dir": str(directory), "job_id": "a" * 32,
                                                "strategy": {"name": "controller"},
                                                "candidate_checks": checks})

    def test_the_interpreter_counts_by_its_real_path_whatever_name_started_it(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "worktree").mkdir()
            state = self.state(directory, [{"name": "unit", "argv": ["python3", "-c", "pass"]}])
            link = Path(directory) / "python3"
            link.symlink_to(os.path.realpath(sys.executable))
            digest = ledger.environment(state)
            with patch.object(sys, "executable", str(link)):
                self.assertEqual(ledger.environment(state), digest)
            with patch.object(sys, "version", sys.version + " (another build)"):
                self.assertNotEqual(ledger.environment(state), digest)

    def test_checks_that_share_their_environment_and_executable_are_fingerprinted_once(self):
        from nanolize import runtime_guard, verification
        checks = [*({"name": "unit-" + str(n), "argv": [sys.executable, "-m", "unittest", str(n)]} for n in range(300)),
                  {"name": "own-variable", "argv": [sys.executable, "-c", "pass"], "env": {"MODE": "fast"}},
                  {"name": "allowlisted", "argv": [sys.executable, "-c", "pass"], "env_allowlist": ["PATH"]},
                  {"name": "other-program", "argv": ["git", "--version"]}]
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "worktree").mkdir()
            state, worktree = self.state(directory, checks), Path(directory) / "worktree"
            # What each check's own fingerprint gives, check by check.
            expected = records.digest({"python": os.path.realpath(sys.executable), "version": sys.version, "checks": [
                {"environment": runtime_guard.environment_fingerprint(check, worktree)["sha256"],
                 "executable": verification._executable(worktree, check["argv"][0], runtime_guard.check_environment(check))}
                for check in checks]})
            calls = []
            fingerprint = runtime_guard.environment_fingerprint
            with patch.object(runtime_guard, "environment_fingerprint",
                              lambda check, root: (calls.append(check["name"]), fingerprint(check, root))[1]):
                self.assertEqual(ledger.environment(state), expected)
            self.assertEqual(calls, ["unit-0", "own-variable", "allowlisted", "other-program"])


class RegistrationTests(unittest.TestCase):
    """Every job has the observations (the fixed strategy runs them in plugin's order)."""

    def test_every_job_has_the_evidence_tools_as_observations(self):
        job_tools._load()
        edited = tools.state("edited", 1, [tools.op("save_candidate")])
        for name in ("run_checks", "compare_behavior", "check_installation", "run_benchmark"):
            spec = job_tools.lookup(name)
            # An observation asks for the workspace only (a comparison finds its original baseline when it
            # runs: freeze.original_baseline), and may run again on a verified candidate.
            self.assertEqual(spec.requires(tools.state("verified", 1)), spec.requires(edited))
            self.assertIsNone(spec.requires(edited))
            self.assertEqual(spec.requires(tools.state()), "The job has no sealed workspace to observe yet")

    def test_no_job_has_a_tool_that_prepares_or_measures_a_task_benchmark(self):
        job_tools._load()
        for name in ("prepare_tasks", "compare_task_effort"):
            self.assertIsNone(job_tools.lookup(name))
            with self.assertRaisesRegex(ValueError, "Unknown job tool: " + name):
                invoke({"job_dir": "/nonexistent", "job_id": "a" * 32}, name)


if __name__ == "__main__":
    unittest.main()
