# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller's acceptance tools, called one
at a time through job_tools.invoke on real jobs: audit_coverage, measure_code, the read-only
evaluate_acceptance and deliver(reason), whose status is the delivery acceptance report's.

These tests make a candidate as save_candidate makes one (integrate, commit, archive, seal,
record), select it in the state head and journal real comparisons as bound artifacts with the
ledger's own functions, so no author or check runs before the tool under test."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import test_execution as fixture
import test_job_tools as tools

from nanolize import controller_memory, execution, job_debug, job_tools, rewrite
from nanolize.job_tools import (
    Context,
    _append,
    acceptance,
    begin_session,
    deliver,
    invoke,
    ledger,
    read_journal,
    read_state,
    verify,
)
from nanolize.job_tools.freeze import NEXT_ORDER, original_baseline
from nanolize.strategies import DONE, advice, public_summary

COMPARISON = "current_full_behavior_comparison_missing_or_failed"
RETAINED = "original_retained_checks_not_passed"
INSTALLED = {"status": "passed", "results": []}  # what check_installation records when every step passed


def read(path):
    return json.loads(Path(path).read_text())


class NextJob:
    """A next job frozen by the freeze tools, and the steps of the other tracks' tools done by hand."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    direct_job = fixture.ExecutionTests.direct_job
    private = fixture.ExecutionTests.private

    def job(self, freeze=True, **options):
        """(the job's controller, its config) for a controller job."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]},
                                     **options)
        job, config = self.direct_job(controller)
        self.assertEqual(job_tools.strategy_of(config), "controller")
        for name in NEXT_ORDER if freeze else ():
            self.assertNotEqual(invoke(config, name)["outcome"], "blocked", name)
        return controller, config

    def journal_op(self, config, tool, kind, value, binding=None):
        """Journal ``value`` as a ``kind`` artifact of an operation of ``tool`` (an evidence tool's line)."""
        job_dir, state = Path(config["job_dir"]), read_state(config)
        _append(job_dir, {**tools.op(tool), "session": state.session, "caller": "owner", "params": {},
                          "started_at": execution._now(), "candidate": ledger.candidate(state),
                          "artifacts": [ledger.put(job_dir, kind, value)], "binding": binding or ledger.binding(state)})

    def save(self, config, body):
        """A new candidate with ``body`` as its core.py, made as save_candidate makes one: the drafts
        integrated and committed, archived as the current candidate, sealed in an edited checkpoint,
        then recorded. Returns its id."""
        job_dir = Path(config["job_dir"])
        state, progress = read_state(config), execution._progress(config)
        checkpoint, attempt = state.checkpoint, state.checkpoint["attempt"] + 1
        (job_dir / "authoring" / "core.py").write_text(body)
        rewrite.integrate(job_dir / "authoring", job_dir / "worktree", read(job_dir / "rewrite-state.json")["protected_files"],
                          baseline=read(job_dir / "baseline-result.json"))
        execution._commit(job_dir / "worktree")
        head = execution._text_git(job_dir / "worktree", "rev-parse", "HEAD")
        record = ledger.archive(job_dir, progress, attempt, {"by": "author", "mode": "initial"}, head)
        execution._checkpoint(config, "edited", checkpoint["frozen_hashes"], attempt, progress=progress)
        self.journal_op(config, "save_candidate", "candidate", record, ledger.binding(state))
        return record["id"]

    def compare(self, config, **options):
        """A real comparison of the current candidate (plugin's kernel) with the original baseline the
        job's state supports, journaled as a bound verification; returns the report."""
        job_dir = Path(config["job_dir"])
        with original_baseline(Context(config, read_state(config), "owner")) as baseline:
            report = execution.scoped.verify_capability_scope(job_dir / "worktree", baseline["baseline_path"],
                                                               allow_execution=True, **options)
        self.journal_op(config, "compare_behavior", "verification", report)
        return report

    def select(self, config, candidate_id):
        """The state head selects ``candidate_id``, sealed as select_candidate seals it."""
        checkpoint, progress = read_state(config).checkpoint, execution._progress(config)
        ledger.set_head(progress, selected={"id": candidate_id, "reason": "Clearer code with observed behavior"})
        execution._checkpoint(config, checkpoint["phase"], checkpoint["frozen_hashes"], checkpoint["attempt"],
                              progress=progress)

    def remote(self):
        """A bare repository the owner authorizes as the publishing remote "nanolize"."""
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "nanolize", str(remote))
        return remote

    @staticmethod
    def refs(remote):
        return subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref", "--format=%(refname) %(objectname)"],
                                       text=True).splitlines()


class NextAcceptanceToolTests(NextJob, unittest.TestCase):

    def test_every_job_has_the_acceptance_tools(self):
        evaluate, delivery = job_tools.lookup("evaluate_acceptance"), job_tools.lookup("deliver")
        self.assertEqual((evaluate.fn, evaluate.effects, evaluate.neutral, evaluate.params["properties"]["profile"]["enum"]),
                         (acceptance.evaluate, ("read_state",), True, ["behavior", "delivery"]))
        self.assertEqual((delivery.fn, delivery.params["required"], delivery.neutral),
                         (deliver.deliver_current, ["reason"], False))
        for name in ("audit_coverage", "measure_code"):
            self.assertTrue(job_tools.lookup(name).neutral)

    def test_audit_and_measurement_are_observations_of_a_prepared_job_and_the_measurement_is_bound(self):
        _, unprepared = self.job(freeze=False)
        for name in ("audit_coverage", "measure_code", "evaluate_acceptance"):
            refused = invoke(unprepared, name)
            self.assertEqual(refused["outcome"], "blocked", name)
            self.assertIn("create_workspace", refused["reason"])
        self.state = self.base / "second-state"
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        plan = read(job_dir / "plan.json")
        audit = invoke(config, "audit_coverage")
        self.assertEqual(audit, acceptance.coverage_observation(plan, read(job_dir / "execution-readiness.json")))
        self.assertEqual((audit["outcome"], audit["coverage"]["leaf_checks"]), ("ready", {"core": ["check-1"]}))
        self.assertNotIn("core-contract", json.dumps(audit))
        # Before a candidate the measurement observes the unchanged worktree, bound to no candidate.
        original = invoke(config, "measure_code")
        self.save(config, fixture.GOOD)
        measured = invoke(config, "measure_code")
        self.assertEqual((original["outcome"], measured["outcome"]), ("measured", "measured"))
        self.assertLess(measured["tokens"]["total"], original["tokens"]["total"])  # extra.py is gone
        state = read_state(config)
        lines = [entry for entry in state.history if entry["tool"] == "measure_code"]
        self.assertEqual([(entry["status"], entry["binding"]["candidate"], [item["kind"] for item in entry["artifacts"]])
                          for entry in lines], [("ok", None, ["measurement"]), ("ok", "candidate-1", ["measurement"])])
        entry, record = ledger.latest(state, "measurement")
        self.assertEqual((entry["id"], set(record)), (lines[1]["artifacts"][0]["id"], {"code", "structure", "quality", "limitations"}))
        self.assertEqual(record["code"]["total_tokens"], measured["tokens"]["total"])
        self.assertEqual(record, acceptance.measure_code(plan, job_dir / "worktree")[0])
        self.assertEqual([entry["status"] for entry in state.history if entry["tool"] == "audit_coverage"], ["ok"])

    def test_evaluate_acceptance_reads_only_the_evidence_bound_to_the_current_candidate_and_changes_nothing(self):
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        first = self.save(config, fixture.GOOD)
        self.compare(config)
        behavior = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
        self.assertEqual((behavior["outcome"], behavior["gaps"], behavior["binding"]["candidate"]),
                         ("passed", [], first))
        # Delivery needs a real installation and the agent's selection; profile delivery is the default.
        self.assertEqual(invoke(config, "evaluate_acceptance")["gaps"], ["installation_not_passed", "candidate_not_selected"])
        self.select(config, first)
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        unchanged = {path: path.read_bytes() for path in job_dir.rglob("*")
                     if path.is_file() and path.name != job_tools.JOURNAL}
        before = len(read_journal(job_dir))
        passed = invoke(config, "evaluate_acceptance", {"profile": "delivery"})
        self.assertEqual((passed["outcome"], passed["gaps"], passed["failed"]), ("passed", [], False))
        # Read-only: one journal line without artifacts, and not one byte of the job changed.
        lines = read_journal(job_dir)[before:]
        self.assertEqual([(line["kind"], line["tool"], line["status"], line.get("artifacts")) for line in lines],
                         [("op", "evaluate_acceptance", "ok", None)])
        self.assertEqual({path: path.read_bytes() for path in job_dir.rglob("*")
                          if path.is_file() and path.name != job_tools.JOURNAL}, unchanged)
        # Another candidate: the first one's comparison and installation are no evidence for it.
        self.save(config, fixture.BAD)
        report = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
        self.assertEqual((report["gaps"], report["details"][COMPARISON]["reason"], report["failed"]),
                         ([COMPARISON, RETAINED], "not_compared", False))
        self.assertEqual(invoke(config, "evaluate_acceptance")["details"]["candidate_not_selected"],
                         {"failed": False, "candidate": "candidate-2", "selected": first, "closable": True})

    def test_a_check_that_failed_and_passed_on_the_same_content_stays_unstable_after_a_restore(self):
        _, config = self.job(candidate_checks=[{"name": "smoke", "argv": [sys.executable, "-c", "pass"]}])

        def checks(status, code):
            self.journal_op(config, "run_checks", "checks", {
                "all_passed": status == "passed", "results": [{"name": "smoke", "status": status, "exit_code": code}]})
        first = self.save(config, fixture.GOOD)
        checks("failed", 1)
        self.save(config, fixture.BAD)
        third = self.save(config, fixture.GOOD)  # the first candidate's bytes saved again: a new commit
        checks("passed", 0)
        bindings = [entry["binding"] for entry in read_state(config).history if entry["tool"] == "run_checks"]
        self.assertEqual([binding["candidate"] for binding in bindings], [first, third])
        self.assertNotEqual(bindings[0]["commit"], bindings[1]["commit"])
        self.assertEqual(bindings[0]["content_sha256"], bindings[1]["content_sha256"])
        # A binding is still compared whole: the first candidate's failure is not the current evidence.
        self.assertEqual(ledger.latest(read_state(config), "checks")[1]["all_passed"], True)
        report = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
        self.assertIn("unstable_observations", report["gaps"])
        self.assertEqual([(item["id"], item["failed"], item["passed"])
                          for item in report["details"]["unstable_observations"]["checks"]],
                         [("candidate-check-1", ["checks-2"], ["checks-3"])])  # baseline-1 is the freeze's
        issue = controller_memory.handoff(config, read_state(config))["issues"][0]
        self.assertEqual((issue["status"], issue["unstable"]), ("verified_resolved", True))


class NextDeliveryTests(NextJob, unittest.TestCase):

    def assert_not_delivered(self, controller, config, sealed):
        job_dir = Path(config["job_dir"])
        # These jobs are driven by hand and were launched with no worker (direct_job). A status call takes
        # such a job's record for a stopped worker's once it is five seconds old, and on a slow or loaded
        # host the comparisons between two of these calls take longer than that: the test then failed on
        # the job's status, not on what it is about. The record's age is not what is under test.
        os.utime(job_dir / "public.json")
        self.assertNotIn(controller.status(config["job_id"])["status"], execution.TERMINAL)
        self.assertFalse(any((job_dir / name).exists() for name in ("result.html", "export.json", "report-site.json",
                                                                      "unresolved-failures.json")))
        self.assertEqual(read(job_dir / "checkpoint.json"), sealed)
        self.assertFalse(ledger.head(read(job_dir / "rewrite-progress.json"))["delivered"])
        self.assertEqual(ledger.latest(read_state(config), "delivery"), (None, None))

    def test_a_selected_candidate_without_installation_checks_is_delivered_with_gaps_by_plugins_kernel(self):
        controller, config = self.job()
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.assertEqual(invoke(config, "measure_code")["outcome"], "measured")
        self.select(config, candidate)
        delivered = invoke(config, "deliver", {"reason": "Installation is not configured"})
        self.assertEqual(delivered, {"outcome": "completed_with_gaps", "candidate": candidate,
                                     "gaps": ["installation_not_passed"], "failed": False,
                                     "publication_status": "not_requested", "unresolved": 0})
        public = controller.status(config["job_id"])
        result = public["result"]
        self.assertEqual((public["status"], public["resume_available"]), ("completed_with_gaps", False))
        self.assertEqual((result["acceptance"]["gaps"], "task_effort" in result, result["report_site"]["status"]),
                         (["installation_not_passed"], False, "generated"))
        self.assertEqual((result["candidate"], result["installation"]["status"], result["verification_status"]),
                         (candidate, "not_configured", "checks_passed"))
        self.assertNotIn("binding", result["acceptance"])  # the public record names no commit or environment
        self.assertIn("installation not passed", result["summary"])
        self.assertIn("verification_bundle", result)
        self.assertTrue((job_dir / "result.html").is_file())
        head = execution._text_git(job_dir / "worktree", "rev-parse", "HEAD")
        self.assertEqual(read(job_dir / "export.json")["status"], "saved")  # the owner's delivery copy
        # The agent's reason and the report are recorded with the delivery; the state head says delivered, sealed.
        state = read_state(config)
        entry, record = ledger.latest(state, "delivery")
        self.assertEqual((entry["tool"], record["reason"], record["acceptance"]["gaps"], record["result"]["candidate"]),
                         ("deliver", "Installation is not configured", ["installation_not_passed"], candidate))
        self.assertEqual(ledger.head(state.progress), {**ledger.head({}), "candidate": candidate, "selected": {
            "id": candidate, "reason": "Clearer code with observed behavior"}, "delivered": True,
            "original": ledger.head(state.progress)["original"]})  # the original's tree, sealed by create_workspace
        self.assertEqual(read(job_dir / "checkpoint.json")["progress"], read(job_dir / "rewrite-progress.json"))
        self.assertEqual(read(job_dir / "checkpoint.json")["candidate_tree"]["head"], head)
        self.assertEqual(invoke(config, "evaluate_acceptance")["gaps"], ["installation_not_passed"])  # no integrity error

    def test_nothing_is_delivered_without_a_full_comparison_of_the_current_candidate(self):
        remote = self.remote()
        self.manifest["checks"].append({"name": "core-default", "capabilities": ["core"], "compare": "exit", "argv": [
            sys.executable, "-B", "-c", "from core import read; assert read({}, 'x', 3) == 3"]})  # a check to screen
        controller, config = self.job(publish_remote="nanolize")
        job_dir = Path(config["job_dir"])
        refused = invoke(config, "deliver", {"reason": "Nothing to deliver yet"})
        self.assertEqual(refused, {"outcome": "blocked", "reason": "No candidate to deliver: save one and compare it first"})
        first = self.save(config, fixture.GOOD)
        self.select(config, first)
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        sealed = read(job_dir / "checkpoint.json")
        refusals = []

        def refusal():
            result = invoke(config, "deliver", {"reason": "Deliver"})
            self.assertEqual(result["outcome"], "blocked", result)
            self.assert_not_delivered(controller, config, sealed)
            self.assertEqual(self.refs(remote), [])
            refusals.append(result)
            return result["reason"]
        self.assertIn("No full behavior comparison", refusal())
        self.compare(config, _check_names=["core-contract"])  # a screen that passed is no full comparison
        self.assertIn("No full behavior comparison", refusal())
        report = self.compare(config)
        # Frozen inputs changed under the newest comparison: nothing it observed is evidence.
        self.journal_op(config, "compare_behavior", "verification", {
            **report, "issues": [*report["issues"], {"code": "original_tests_changed", "paths": []}]})
        self.assertIn("frozen_evidence_changed", refusal())
        # A comparison of the first candidate is no comparison of the second.
        second = self.save(config, fixture.GOOD + "# the same behavior\n")
        self.select(config, second)
        sealed = read(job_dir / "checkpoint.json")
        self.assertIn("No full behavior comparison", refusal())
        # Without a full comparison of the current code the tools table refuses the call before it runs (no report);
        # since the owner's decision 34 also one whose comparison saw frozen inputs change, with the reason the
        # delivery acceptance report gives (before: the report refused it, and the result carried the report).
        undelivered = {"outcome": "blocked", "reason": acceptance.UNDELIVERABLE["not_compared"]}
        self.assertEqual([refusals[index] for index in (0, 1, 3)], [undelivered] * 3)
        frozen = acceptance.UNDELIVERABLE["frozen_evidence_changed"]
        self.assertEqual(refusals[2], {"outcome": "blocked", "reason": frozen})
        self.assertEqual([entry["status"] for entry in read_state(config).history if entry["tool"] == "deliver"],
                         ["blocked"] * 5)
        # Compared, it is delivered with its gap (no installation observed on it), and the remote gets nothing.
        self.compare(config)
        delivered = invoke(config, "deliver", {"reason": "Deliver"})
        self.assertEqual((delivered["outcome"], delivered["gaps"], delivered["publication_status"]),
                         ("completed_with_gaps", ["installation_not_passed"], "blocked_missing_installation"))
        self.assertEqual(self.refs(remote), [])

    def unfinished(self, config, tool, caller, ref=None):
        """A start line without its op line: an operation of ``caller`` whose worker runs elsewhere."""
        state = read_state(config)
        _append(Path(config["job_dir"]), {"kind": "start", "process": {"host": "elsewhere", "pid": 1, "start": "1", "uid": 0},
                                          "op": {"kind": "op", "session": state.session, "tool": tool, "caller": caller,
                                                 "params": {}, "started_at": execution._now(), **({"ref": ref} if ref else {})}})

    def test_a_delivered_strategy_summary_counts_finished_operations_as_the_run_page_does(self):
        def counts(summary):
            return {key: summary[key] for key in ("rounds", "calls", "fixed_steps")}
        # The controller's deliver: a controller call the last worker left interrupted, and a step running elsewhere.
        _, config = self.job()
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.select(config, candidate)
        self.unfinished(config, "run_checks", "strategy:controller", {"round": 1, "index": 0})
        begin_session(Path(config["job_dir"]), "resume")
        self.unfinished(config, "measure_code", "strategy:fixed")
        self.assertEqual([op["status"] for op in read_state(config).history[-2:]], ["interrupted", "running"])
        invoke(config, "deliver", {"reason": "Deliver"})
        delivered = read(Path(config["job_dir"]) / "public.json")["result"]["strategy"]
        self.assertEqual(counts(delivered), {"rounds": 0, "calls": 0, "fixed_steps": 0})
        self.assertEqual(counts(delivered), counts(public_summary(config, read_journal(Path(config["job_dir"])))))
        # The advice's steps, which a job takes when its agent does not choose, delivery included: the same counts.
        self.state = self.base / "advised-state"
        _, config = self.job(freeze=False)
        taken = []
        while (step := advice.step(read_state(config))) != DONE:
            if step.tool == "deliver":
                self.unfinished(config, "run_checks", "strategy:controller", {"round": 1, "index": 0})
            self.assertNotEqual(invoke(config, step.tool, step.params, caller=step.caller)["outcome"], "blocked", step)
            taken.append(step.tool)
        self.assertEqual(taken, tools.FOLLOWED)
        delivered = read(Path(config["job_dir"]) / "public.json")["result"]["strategy"]
        self.assertEqual(counts(delivered), {"rounds": 0, "calls": 0, "fixed_steps": len(tools.FOLLOWED)})
        self.assertEqual(counts(delivered), counts(public_summary(config, read_journal(Path(config["job_dir"])))))

    def test_a_failing_candidate_is_delivered_with_failures_listed_for_the_owner_alone(self):
        remote = self.remote()
        controller, config = self.job(publish_remote="nanolize")
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.BAD)
        self.assertEqual(self.compare(config)["status"], "regressed")
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        self.select(config, candidate)
        delivered = invoke(config, "deliver", {"reason": "The fewest failures"})
        self.assertEqual((delivered["outcome"], delivered["failed"], delivered["publication_status"]),
                         ("delivered_with_failures", True, "blocked_unresolved_failures"))
        self.assertEqual(self.refs(remote), [])
        unresolved = read(job_dir / "unresolved-failures.json")  # the owner's private list
        self.assertEqual([(item["check"], item["capabilities"]) for item in unresolved["failures"]],
                         [("core-contract", ["core"])])
        public = controller.status(config["job_id"])
        result = public["result"]
        self.assertEqual(public["status"], "delivered_with_failures")
        self.assertEqual((result["unresolved_total"], result["unresolved_checks"], delivered["unresolved"]),
                         (unresolved["total"], 1, unresolved["total"]))
        self.assertTrue(result["summary"].startswith("Delivered for review with failures: "), result["summary"])
        self.assertIn("still fail", result["summary"])
        self.assertEqual((result["acceptance"]["failed"], result["acceptance"]["gaps"][:2]), (True, [COMPARISON, RETAINED]))
        self.assertNotIn("core-contract", json.dumps(result))
        self.assertEqual(read(job_dir / "export.json")["status"], "saved")
        self.assertTrue(ledger.head(read(job_dir / "checkpoint.json")["progress"])["delivered"])

    def test_only_a_succeeded_delivery_is_pushed_and_a_fork_never_publishes_or_exports(self):
        remote = self.remote()
        controller, config = self.job(publish_remote="nanolize")
        job_dir = Path(config["job_dir"])
        candidate = self.save(config, fixture.GOOD)
        self.compare(config)
        self.journal_op(config, "check_installation", "installation", INSTALLED)
        self.select(config, candidate)
        fork_dir = Path(job_debug.fork(job_dir, self.base / "fork")["fork"])
        fork = read(fork_dir / "config.json")
        self.compare(fork)  # evidence binds to where its checks ran: the fork compares its own worktree
        self.journal_op(fork, "check_installation", "installation", INSTALLED)
        debugged = invoke(fork, "deliver", {"reason": "Debugging the delivery"})
        self.assertEqual((debugged["outcome"], debugged["publication_status"]), ("succeeded", "not_requested"))
        self.assertFalse((fork_dir / "export.json").exists())  # a fork is a private debugging copy
        self.assertEqual(self.refs(remote), [])
        # The job itself: its selected candidate passed everything, so the result branch is pushed.
        published = invoke(config, "deliver", {"reason": "Every gap is closed"})
        self.assertEqual((published["outcome"], published["gaps"], published["publication_status"]),
                         ("succeeded", [], "published"))
        head = execution._text_git(job_dir / "worktree", "rev-parse", "HEAD")
        self.assertEqual(self.refs(remote), ["refs/heads/" + config["branch"] + " " + head])
        public = controller.status(config["job_id"])
        self.assertEqual((public["status"], public["result"]["publication_status"]), ("succeeded", "published"))
        self.assertEqual(read(job_dir / "export.json")["status"], "saved")

if __name__ == "__main__":
    unittest.main()
