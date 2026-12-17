# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts, revision requests and owner authorizations wired into a job of the controller's tool
tools: the state head and binding, save_contract and request_revision
as tools, the authorization wait and the owner's job-authorize (CLI, alias, MCP).

Jobs are real (a reviewed manifest, a submitted configuration, the frozen contract made by the
freeze tools) and run no worker: tools are called with ``invoke``, as job-call does. A comment
names the scenario of the controller branch's tests (test_controller_revisions and
test_controller_messages) a test ports, and which part.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from mcp.server.mcpserver.exceptions import ToolError

import test_execution as fixture
import test_job_paused as paused
import test_next_acceptance as accepted
from nanolize import execution as ex
from nanolize import cli, job_debug, job_runner, job_tools, mcp_server
from nanolize import rewrite
from nanolize.execution_readiness import ReadinessBlocked
from nanolize.job_tools import OWNER, Refused, _append, contract, freeze, invoke, ledger, read_state
from nanolize.strategies import fixed

PASS = [sys.executable, "-c", "pass"]


class NextJob(unittest.TestCase):
    """A submitted controller job whose contract the freeze tools froze: check-1 is
    core-contract, check-2 export-check, both retained."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    direct_job = fixture.ExecutionTests.direct_job
    private = fixture.ExecutionTests.private

    def selection(self, controller, percent=50):
        return {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": percent,
                "locked": [], "excluded": []}

    def frozen(self, strategy="controller", **options):
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": PASS})
        # Its owner attends it, so the controller's question or revision request with wait pauses it.
        policy = {} if strategy == "fixed" else {"controller_policy": {"runner_argv": PASS, "owner_attends": True}}
        self.owner = self.controller(strategy=strategy, **policy, **options)
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        self.marker = self.base / "a-proposed-check-ran"
        for tool in (freeze.order(config)):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        return config

    def revision(self, name="extra-contract"):
        """One appended behavior check; running it would leave the marker file."""
        return {"reason": "Add explicit owner observation", "checks": [{
            "name": name, "capabilities": ["extra"], "compare": "exit",
            "argv": [sys.executable, "-B", "-c", "open(%r, 'w')" % str(self.marker)]}]}

    def seal(self, config, **changes):
        """Move the state head as a tool does: change it in the progress and seal a checkpoint."""
        state = read_state(config)
        progress = copy.deepcopy(state.progress)
        ledger.set_head(progress, **changes)
        ex._checkpoint(config, state.checkpoint["phase"], state.checkpoint["frozen_hashes"],
                       state.checkpoint["attempt"], progress=progress)

    def observe(self, config, kind="checks"):
        """An observation saved under the job's binding now, as an evidence tool's line records it."""
        state = read_state(config)
        reference = ledger.put(self.job_dir, kind, {"observed": True})
        _append(self.job_dir, {"kind": "op", "session": state.session, "tool": "run_checks", "caller": "owner",
                               "status": "ok", "outcome": "passed", "started_at": "t", "artifacts": [reference],
                               "binding": ledger.binding(state)})
        return reference["id"]

    def authorized(self, config, revision=None, *, seal=True):
        """An owner authorization on record (its journal line), as job-authorize leaves it; ``seal``
        also moves the state head to it."""
        state = read_state(config)
        run = ledger.head(state.progress)
        chain = contract.authorizations(self.job_dir, state.history)
        plan = contract.adopt_initial(self.job_dir, state.checkpoint["frozen_hashes"])
        record, _ = contract.authorize(config, chain, self.job_dir / freeze.ORIGINAL, plan, revision or self.revision(),
                                       owner_revision=run["owner_revision"], allow_execution=True)
        reference = ledger.put(self.job_dir, "authorization", record)
        _append(self.job_dir, {"kind": OWNER, "session": state.session, "tool": "authorize", "caller": "owner",
                               "status": "ok", "outcome": "authorized", "started_at": "t", "artifacts": [reference]})
        if seal:
            self.seal(config, owner_revision=reference["id"])
        return reference["id"]


class StateHeadTests(NextJob):
    def test_the_state_head_names_the_contracts_the_owner_revision_and_what_the_job_awaits(self):
        config = self.frozen()
        run = ledger.head(read_state(config).progress)
        self.assertEqual(run, {"candidate": None, "selected": None, "delivered": False, "contract": "initial",
                               "requirements_contract": "initial", "owner_revision": "initial", "awaiting": None,
                               "original": run["original"]})  # the original's tree, sealed by create_workspace

    def test_another_contract_or_owner_revision_makes_earlier_evidence_stale(self):
        config = self.frozen()
        seen = self.observe(config)
        self.assertEqual(ledger.latest(read_state(config), "checks")[0]["id"], seen)
        for change in ({"contract": "contract-3"}, {"owner_revision": "authorization-4"}):
            with self.subTest(change=change):
                self.seal(config, **change)
                state = read_state(config)
                self.assertEqual({key: ledger.binding(state)[key] for key in change}, change)
                self.assertEqual(ledger.latest(state, "checks"), (None, None))  # on record, no longer current
                self.seal(config, contract="initial", owner_revision="initial")
                self.assertEqual(ledger.latest(read_state(config), "checks")[0]["id"], seen)

    def test_a_candidate_records_the_contract_it_was_made_under(self):
        config = self.frozen()
        progress = copy.deepcopy(read_state(config).progress)
        ledger.set_head(progress, contract="contract-3")
        record = ledger.archive(self.job_dir, progress, 1, {"by": "author"}, "0" * 40)
        self.assertEqual(record["contract"], "contract-3")

    def test_the_owner_revision_is_the_authorization_the_sealed_state_head_names(self):
        config = self.frozen()
        self.assertEqual(ledger.owner_revision(self.job_dir), "initial")
        # An authorization whose owner command ended before its seal is on record and grants nothing.
        orphan = self.authorized(config, seal=False)
        self.assertEqual(ledger.owner_revision(self.job_dir), "initial")
        self.seal(config, owner_revision=orphan)
        self.assertEqual(ledger.owner_revision(self.job_dir), orphan)
        with self.assertRaisesRegex(ex.IdempotencyConflict, "owner revision is " + orphan):
            from nanolize.job_tools import manage
            manage.expect_revision(self.job_dir, "initial")
        self.seal(config, owner_revision="authorization-99")  # a head naming no authorization on record
        with self.assertRaisesRegex(ex.CheckpointInvalid, "names no chain of authorizations"):
            ledger.owner_revision(self.job_dir)

    def test_a_fixed_job_has_no_owner_revision_but_the_initial_one(self):
        config = self.frozen(strategy="fixed")
        self.assertEqual(ledger.owner_revision(self.job_dir), "initial")
        self.assertEqual({key: ledger.binding(read_state(config))[key] for key in ("contract", "owner_revision")},
                         {"contract": "initial", "owner_revision": "initial"})
        self.assertNotIn(ledger.HEAD, json.loads((self.job_dir / "rewrite-progress.json").read_text()))


class ContractToolTests(NextJob):
    def test_the_contract_tools_are_tools_of_every_job(self):
        self.assertTrue(job_tools.lookup("request_revision").neutral)
        self.assertFalse(job_tools.lookup("save_contract").neutral)

    def test_both_tools_wait_for_the_frozen_contract(self):
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "argv": PASS})
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS})
        _, config = self.direct_job(controller)
        self.marker = self.base / "a-proposed-check-ran"
        for name, params in (("save_contract", {"reason": "Diagnose"}), ("request_revision", {"revision": self.revision()})):
            self.assertEqual(invoke(config, name, params),
                             {"outcome": "blocked", "reason": "The job's contract is not frozen yet (seal_contract first)"})

    def test_a_diagnostic_contract_becomes_plan_json_and_the_head_and_is_sealed(self):
        # test_agent_controller: revisions_retain_original_obligations_and_old_evidence (the tool's part)
        config = self.frozen()
        sealed = (self.job_dir / "plan.json").read_bytes()
        seen = self.observe(config)
        result = invoke(config, "save_contract", {"reason": "Diagnose the export", "notes": "Core passes",
                                                  "check_names": ["check-2"], "environment": {"locale": "C"}})
        identity = result["contract"]
        self.assertEqual((result["outcome"], identity, result["checks"]), ("saved", "contract-3", ["check-2"]))
        self.assertEqual([{key: value for key, value in item.items() if key != "original_seconds"} for item in result["obligations"]], [
            {"id": "check-1", "capabilities": ["core"], "comparison": "output", "current": None, "kind": "runtime_probe"},
            {"id": "check-2", "capabilities": ["extra"], "comparison": "exit", "current": "check-1", "kind": "runtime_probe"}])
        self.assertTrue(all(type(item["original_seconds"]) is float for item in result["obligations"]))  # the frozen baseline's
        self.assertEqual(result["refreeze"], [{"step": "capture_baseline", "needed": True, "validate_leaf_tests": False,
                                               "acceptance": False}])
        # The requirements stay the initial contract's plan as the checkpoint sealed it; plan.json is the selection.
        self.assertEqual((self.job_dir / "plans" / "initial.json").read_bytes(), sealed)
        self.assertEqual((self.job_dir / "plan.json").read_bytes(), (self.job_dir / "plans" / (identity + ".json")).read_bytes())
        self.assertEqual([check["name"] for check in ex._read(self.job_dir / "plan.json")["checks"]["retained"]],
                         ["export-check"])
        state = read_state(config)
        self.assertEqual({key: ledger.head(state.checkpoint["progress"])[key] for key in ("contract", "requirements_contract")},
                         {"contract": identity, "requirements_contract": "initial"})
        self.assertEqual(ledger.get(self.job_dir, state.history, identity)["checks"], ["check-2"])
        ex._validate_checkpoint(config)  # the seal holds the new plan.json and every other frozen input as it was
        self.assertEqual(invoke(config, "get_run_state")["outcome"], "ok")  # progress and seal agree
        # The earlier observation stays on record and is no longer current.
        self.assertIn(seen, [item["id"] for item in ledger.index(state.history)])
        self.assertEqual(ledger.latest(state, "checks"), (None, None))
        # The next selection is made from the requirements again, and all of them is the requirements' plan.
        whole = invoke(config, "save_contract", {"reason": "Every check again"})
        self.assertEqual(ex._read(self.job_dir / "plan.json"), ex._read(self.job_dir / "plans" / "initial.json"))
        self.assertTrue(whole["refreeze"][0]["acceptance"])

    def test_a_new_contract_seals_its_plan_and_never_a_frozen_input_changed_since(self):
        config = self.frozen()
        receipt = self.job_dir / "bundle-receipt.json"
        receipt.write_text(json.dumps({**json.loads(receipt.read_text()), "status": "exported-elsewhere"}))
        self.assertEqual(invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})["outcome"],
                         "saved")
        with self.assertRaisesRegex(ex.CheckpointInvalid, "Frozen evidence or checkpoint artifacts changed"):
            ex._validate_checkpoint(config)

    def test_a_contract_is_planned_on_the_original_worktree_the_state_head_sealed(self):
        config = self.frozen()
        (self.root / "notes.txt").write_text("The owner's checkout may change after the review.\n")
        saved = invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        self.assertEqual(saved["outcome"], "saved")
        self.assertEqual(ex._read(self.job_dir / "plan.json")["root"], str(self.job_dir / freeze.ORIGINAL))
        (self.job_dir / freeze.ORIGINAL / "stray.py").write_text("x = 1\n")  # the original changed
        with self.assertRaisesRegex(ex.CheckpointInvalid, "original worktree changed"):
            invoke(config, "save_contract", {"reason": "Every check"})

    def test_a_refused_selection_changes_nothing(self):
        config = self.frozen()
        before = [(self.job_dir / name).read_bytes() for name in ("plan.json", "checkpoint.json", "rewrite-progress.json")]
        for names in (["check-9"], ["export-check"]):
            refused = invoke(config, "save_contract", {"reason": "Invent", "check_names": names})
            self.assertEqual(refused["outcome"], "blocked")
            self.assertIn("Not a behavior check", refused["reason"])
        self.assertEqual([(self.job_dir / name).read_bytes() for name in ("plan.json", "checkpoint.json",
                                                                          "rewrite-progress.json")], before)
        self.assertFalse([item for item in ledger.index(read_state(config).history) if item["kind"] == "contract"])

    def test_a_revision_request_is_data_and_grants_nothing(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (the proposal)
        config = self.frozen()
        saved = [(self.job_dir / name).read_bytes() for name in ("config.json", "plan.json", "checkpoint.json")]
        result = invoke(config, "request_revision", {"revision": self.revision()})
        self.assertEqual(result, {"outcome": "requested", "request_id": "revision_request-2",
                                  "owner_revision": "initial", "authorized": False})
        state = read_state(config)
        self.assertEqual(ledger.get(self.job_dir, state.history, "revision_request-2"),
                         {"schema_version": 1, "revision": self.revision(), "owner_revision": "initial"})
        self.assertFalse(self.marker.exists())
        self.assertEqual([(self.job_dir / name).read_bytes() for name in ("config.json", "plan.json", "checkpoint.json")],
                         saved)
        self.assertEqual(state.last()["tool"], "seal_contract")  # neutral: the job's last step is still the freeze
        self.assertEqual(job_runner.configured(config), config)
        # A reason alone is a question, not a revision; the planner's reason is the owner's to read.
        self.assertIn("does not contain a change", invoke(config, "request_revision", {"revision": {"reason": "Why?"}})["reason"])
        missing = self.revision()
        missing["checks"][0]["test_nodes"] = ["tests/test_missing.py::test_export"]
        self.assertEqual(invoke(config, "request_revision", {"revision": missing})["reason"], contract.UNPLANNED)

    def test_waiting_for_an_authorization_pauses_the_job_and_refuses_a_resume(self):
        # test_controller_revisions: pause_requires_matching_owner_grant_and_can_resume (the pause)
        config = self.frozen()
        with self.assertRaisesRegex(ex.AwaitingAuthorization, "authorize revision_request-2"):
            invoke(config, "request_revision", {"revision": self.revision(), "wait": True})
        state = read_state(config)
        line = [op for op in state.history if op["tool"] == "request_revision"][-1]
        self.assertEqual((line["status"], [item["id"] for item in line["artifacts"]]), ("stopped", ["revision_request-2"]))
        awaited = {"kind": "authorization", "id": "revision_request-2"}
        self.assertEqual(ledger.head(state.checkpoint["progress"])["awaiting"], awaited)  # sealed, so a resume keeps it
        ex._validate_checkpoint(config)
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))  # as the worker settles it
        status = self.owner.status(self.job["job_id"])
        self.assertEqual((status["pause"], status["resume_available"], status["actions"]),
                         ({"reason": "awaiting_authorization", "awaiting": ["revision_request-2"]}, False, ["cancel"]))
        with self.assertRaisesRegex(ex.AwaitingAnswer, "authorize revision_request-2; authorize it first \\(nanolize job-authorize\\)"):
            self.owner.resume(self.job["job_id"])
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "paused")  # the refusal changed nothing

    def test_a_worker_that_waits_for_an_authorization_says_so(self):
        settlement = paused.WorkerSettlementTests()
        settlement.setUp = paused.WorkerSettlementTests.setUp.__get__(settlement)
        settlement.setUp()
        self.addCleanup(settlement.doCleanups)
        record = settlement.settle(ex.AwaitingAuthorization("Waiting for revision_request-2"))
        self.assertEqual((record["status"], record["events"][-1]["message"]), (
            "paused", "Waiting for the owner to authorize the controller's revision request (nanolize job-authorize); "
                      "then resume the job."))

    def test_every_launch_runs_under_the_authorizations_the_sealed_head_names(self):
        config = self.frozen()
        saved = (self.job_dir / "config.json").read_bytes()
        self.authorized(config, seal=False)  # its owner command ended before the seal: no grant
        self.assertEqual(job_runner.configured(config), config)
        self.authorized(config, self.revision("later-contract"))
        names = [check["name"] for check in job_runner.configured(config)["manifest"]["checks"]]
        self.assertEqual(names, ["core-contract", "export-check", "later-contract"])
        self.assertEqual((self.job_dir / "config.json").read_bytes(), saved)  # config.json never changes
        seen = []
        with patch.object(ex, "_recover_checkpoint", side_effect=lambda given: seen.append(given) or 1 / 0), \
                self.assertRaises(ZeroDivisionError):
            job_runner.run(json.loads(saved))
        with patch.object(job_debug, "invoke", side_effect=lambda given, *args, **kwargs: seen.append(given) or {}):
            ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
            job_debug.call(self.job_dir, "get_run_state", allow_execution=True)
        with patch.object(job_runner, "_state", side_effect=lambda given: seen.append(given) or 1 / 0), \
                self.assertRaises(ZeroDivisionError):
            job_runner.step(json.loads(saved))
        self.assertEqual([[check["name"] for check in given["manifest"]["checks"]][-1] for given in seen],
                         ["later-contract"] * 3)


class AuthorizeTests(NextJob):
    """The owner's job-authorize on a job no worker runs."""

    def paused(self, strategy="controller", **options):
        config = self.frozen(strategy=strategy, **options)
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))  # as the worker settles a hold
        return config

    def status(self):
        return self.owner.status(self.job["job_id"])

    def authorize(self, revision=None, **options):
        return job_debug.authorize(self.job_dir, revision or self.revision(), allow_execution=True, **options)

    def cli(self, *args, status=0):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main([*args, "--json"]), status, output.getvalue())
        return json.loads(output.getvalue())

    def document(self, value):
        path = self.base / "revision.json"
        path.write_text(json.dumps(value))
        return str(path)

    def artifacts(self):
        return sorted(path.name for path in (self.job_dir / "artifacts").glob("*"))

    def test_an_authorization_saves_records_runs_nothing_and_makes_earlier_evidence_history(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (the grant)
        config = self.paused()
        seen = self.observe(config)
        saved = (self.job_dir / "config.json").read_bytes()
        result = self.authorize(expected_revision="initial")
        self.assertEqual({key: result[key] for key in ("outcome", "owner_revision", "contract", "requirements_contract",
                                                       "environment_revision", "executed_commands", "reopened")},
                         {"outcome": "authorized", "owner_revision": "authorization-3", "contract": "contract-4",
                          "requirements_contract": "contract-4", "environment_revision": 1, "executed_commands": 0,
                          "reopened": None})
        self.assertFalse(self.marker.exists())
        self.assertEqual((self.job_dir / "config.json").read_bytes(), saved)
        state = read_state(config)
        sealed = ledger.head(state.checkpoint["progress"])
        self.assertEqual({key: sealed[key] for key in ("contract", "requirements_contract", "owner_revision", "selected",
                                                       "environment_revision", "original_environment_revision")},
                         {"contract": "contract-4", "requirements_contract": "contract-4",
                          "owner_revision": "authorization-3", "selected": None, "environment_revision": 1,
                          "original_environment_revision": 1})
        self.assertEqual(ledger.owner_revision(self.job_dir), "authorization-3")
        # The owner's line names the records; it is in the history and never the job's last step.
        line = state.history[-1]
        self.assertEqual((line["kind"], line["tool"], line["caller"], [item["id"] for item in line["artifacts"]]),
                         (OWNER, "authorize", "owner", ["authorization-3", "contract-4"]))
        self.assertEqual(state.last()["tool"], "run_checks")
        self.assertEqual(ledger.get(self.job_dir, state.history, "contract-4")["authorization"], "authorization-3")
        # plan.json is the new requirements' plan, sealed; the configuration the job runs under has the new check.
        self.assertEqual([check["name"] for check in ex._read(self.job_dir / "plan.json")["checks"]["retained"]],
                         ["core-contract", "export-check", "extra-contract"])
        self.assertEqual((self.job_dir / "plan.json").read_bytes(), (self.job_dir / "plans/contract-4.json").read_bytes())
        ex._validate_checkpoint(config)
        self.assertEqual([check["name"] for check in job_runner.configured(config)["manifest"]["checks"]][-1],
                         "extra-contract")
        self.assertIn(seen, [item["id"] for item in ledger.index(state.history)])
        self.assertEqual(ledger.latest(state, "checks"), (None, None))
        status = self.status()
        self.assertEqual((status["status"], status["actions"]), ("paused", ["cancel", "resume"]))
        self.assertIn("authorized a revision (authorization-3)", status["events"][-1]["message"])
        # A selection made now selects among the new requirements, the authorized check included.
        selected = invoke(config, "save_contract", {"reason": "The new check alone", "check_names": ["check-3"]})
        self.assertEqual(selected["requirements_contract"], "contract-4")
        self.assertEqual([check["name"] for check in ex._read(self.job_dir / "plan.json")["checks"]["retained"]],
                         ["extra-contract"])
        # The controller sees that the owner authorized, not what the owner passed.
        view = invoke(config, "get_operation_history", {"name": "authorize"}, caller="strategy:controller")["items"]
        self.assertEqual((view[0]["caller"], view[0]["params"]), ("owner", None))

    def test_an_authorization_reopens_a_delivered_job_and_keeps_its_delivery(self):
        # The owner's decision (plan 10): a delivered controller job reopens as paused and can deliver again.
        config = self.frozen()
        self.seal(config, delivered=True, selected={"id": "candidate-1", "reason": "Fewest failures"})
        delivery = {"summary": "Delivered with gaps", "branch": "codex/x", "verification_status": "checks_passed"}
        ex._update_public(self.job_dir, lambda record: ex._with_event(
            record, "completed", "Delivered.", "completed_with_gaps", result=delivery, resume_available=False))
        self.assertEqual(self.status()["actions"], [])
        # The final set's delivery seals all it changes (no window after it, review-a1 finding 2): a
        # progress changed after it is refused, and a reopened job continues from the sealed one.
        _append(self.job_dir, {"kind": "op", "session": read_state(config).session, "tool": "deliver",
                               "caller": "strategy:controller", "status": "ok", "outcome": "completed_with_gaps",
                               "started_at": "t"})
        progress = json.loads((self.job_dir / "rewrite-progress.json").read_text())
        ex._save(self.job_dir / "rewrite-progress.json", {**progress, "stop_reason": "attempt_limit_reached"})
        with self.assertRaises(ex.ProgressChanged):
            self.authorize(expected_revision="initial")
        ex._save(self.job_dir / "rewrite-progress.json", progress)
        result = self.authorize(expected_revision="initial")
        self.assertEqual(result["reopened"], "delivery_record-4")
        state = read_state(config)
        self.assertEqual(ledger.get(self.job_dir, state.history, "delivery_record-4"),
                         {"status": "completed_with_gaps", "result": delivery})
        self.assertEqual({key: ledger.head(state.checkpoint["progress"])[key] for key in ("delivered", "selected")},
                         {"delivered": False, "selected": None})
        self.assertNotIn("stop_reason", state.checkpoint["progress"])
        status = self.status()
        self.assertEqual((status["status"], status["resume_available"], status["actions"]),
                         ("paused", True, ["cancel", "resume"]))
        self.assertNotIn("result", status)
        self.assertIn("open again", status["events"][-1]["message"])
        resumed = self.owner.resume(self.job["job_id"])
        self.assertIn(resumed["status"], {"queued", "running"})
        self.wait_for_worker()

    def wait_for_worker(self):
        """A resumed next job cannot run its loop yet; let its worker end before the test's cleanup."""
        fixture.ExecutionTests.wait(self, self.owner, self.job, timeout=120)

    def recorded(self, config, tool, kind, record):
        """Evidence saved under the job's binding now, as that tool's line records it; its id."""
        state = read_state(config)
        reference = ledger.put(self.job_dir, kind, record)
        _append(self.job_dir, {"kind": "op", "session": state.session, "tool": tool, "caller": "owner", "status": "ok",
                               "outcome": "failed", "started_at": "t", "artifacts": [reference],
                               "binding": ledger.binding(state)})
        return reference["id"]

    def test_the_owner_explains_a_failed_check_that_an_authorization_added(self):
        # Before: job-diagnose read config.json, which is never rewritten. A check that an authorization
        # added is a check only in the configuration as the authorizations extend it, so its issue was
        # "not one that failed in this evidence" and the owner's diagnostics of it were refused.
        from nanolize import controller_memory
        config = self.paused(candidate_checks=[{"name": "lint", "argv": PASS}])

        def checks(**results):
            return self.recorded(config, "run_checks", "checks", {"all_passed": all(results.values()), "results": [
                {"name": name, "status": "passed" if passed else "failed", "exit_code": 0 if passed else 1}
                for name, passed in results.items()]})
        before = checks(lint=False)  # observed under the owner's first configuration
        revision = self.authorize({**self.revision(), "candidate_checks": [{"name": "types", "argv": PASS}]},
                                  expected_revision="initial")["owner_revision"]
        self.assertEqual([check["name"] for check in ex._read(self.job_dir / "config.json")["candidate_checks"]], ["lint"])
        after = checks(lint=True, types=False)  # observed under the authorization: the added check failed
        lint, types = (controller_memory._identity("checks", check)
                       for check in job_runner.configured(config)["candidate_checks"])
        explained = job_debug.diagnose(self.job_dir, after, [{"issue_id": types, "summary": "An annotation is missing."}],
                                       expected_revision=revision)
        self.assertEqual((explained["diagnostics_id"], explained["evidence_id"], explained["diagnostics"][0]["issue_id"]),
                         ("diagnostics-1", after, types))
        # A check of the first configuration is explained as it always was.
        self.assertEqual(job_debug.diagnose(self.job_dir, before, [{"issue_id": lint, "summary": "A line is too long."}])
                         ["diagnostics_id"], "diagnostics-2")
        # Each piece of evidence is read under the configuration it was observed under: the added check
        # was no check of the earlier one, and a check that passed is still no failure to explain.
        for evidence, issue in ((before, types), (after, lint)):
            with self.subTest(evidence=evidence), self.assertRaisesRegex(ValueError, "these did not"):
                job_debug.diagnose(self.job_dir, evidence, [{"issue_id": issue, "summary": "It failed."}])

    def test_a_comparison_is_explained_by_the_plan_of_the_contract_it_was_observed_under(self):
        # plan.json is the plan of the contract in force now. A later contract that selects fewer checks
        # took the others out of it, and the owner's diagnostics of a check that failed in a comparison
        # made before were refused as those of a check that never failed.
        from nanolize import controller_memory
        config = self.paused()
        plan = contract.stored(self.job_dir, self.authorize(expected_revision="initial")["contract"])
        self.assertEqual([check["name"] for check in plan["manifest"]["checks"]],
                         ["core-contract", "export-check", "extra-contract"])
        failing = {"export-check"}
        comparison = self.recorded(config, "compare_behavior", "verification", {
            "status": "regressed", "verification_scope": "full", "issues": [], "checks": [
                {"name": check["name"], "compare": "exit", "scope": "retained", "capabilities": check["capabilities"],
                 "status": "regressed" if check["name"] in failing else "passed",
                 "baseline": {"status": "passed", "exit_code": 0, "duration_seconds": 1},
                 "current": {"status": "failed", "exit_code": 1} if check["name"] in failing
                 else {"status": "passed", "exit_code": 0}} for check in plan["manifest"]["checks"]]})
        export = controller_memory._identity("verification", plan["manifest"]["checks"][1])
        invoke(config, "save_contract", {"reason": "The new check alone", "check_names": ["check-3"]})
        self.assertEqual([check["name"] for check in ex._read(self.job_dir / "plan.json")["manifest"]["checks"]],
                         ["extra-contract"])
        explained = job_debug.diagnose(self.job_dir, comparison, [{"issue_id": export, "summary": "The export is empty."}])
        self.assertEqual((explained["evidence_id"], explained["diagnostics"][0]["issue_id"]), (comparison, export))
        passed = controller_memory._identity("verification", plan["manifest"]["checks"][0])
        with self.assertRaisesRegex(ValueError, "these did not"):
            job_debug.diagnose(self.job_dir, comparison, [{"issue_id": passed, "summary": "It failed."}])

    def test_a_candidate_verified_under_other_requirements_is_verified_no_longer(self):
        config = self.paused()
        state = read_state(config)
        ex._checkpoint(config, "verified", state.checkpoint["frozen_hashes"], 0, progress=state.progress)
        self.authorize(expected_revision="initial")
        self.assertEqual(read_state(config).checkpoint["phase"], "edited")
        ex._checkpoint(config, "verified", read_state(config).checkpoint["frozen_hashes"], 0, progress=read_state(config).progress)
        invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-1"]})
        self.assertEqual(read_state(config).checkpoint["phase"], "edited")
        ex._validate_checkpoint(config)

    def test_an_approval_takes_the_request_as_proposed_and_ends_its_wait(self):
        # test_controller_revisions: pause_requires_matching_owner_grant_and_can_resume
        config = self.frozen()
        with self.assertRaises(ex.AwaitingAuthorization):
            invoke(config, "request_revision", {"revision": self.revision(), "wait": True})
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        observed = self.observe(config)  # an artifact of another kind
        other = self.revision()
        other["reason"] = "Another reason"
        before = self.artifacts()
        for revision, request, problem in ((other, "revision_request-2", "does not match"),
                                           (self.revision(), "revision_request-10", "No such revision request"),
                                           (self.revision(), observed, "No such revision request")):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, problem):
                self.authorize(revision, request_id=request)
        self.assertEqual(self.artifacts(), before)
        self.assertEqual(self.status()["pause"]["reason"], "awaiting_authorization")
        result = self.authorize(request_id="revision_request-2")
        self.assertIsNone(result["awaiting"])
        state = read_state(config)
        self.assertEqual(ledger.get(self.job_dir, state.history, result["owner_revision"])["request_id"],
                         "revision_request-2")
        status = self.status()
        self.assertEqual((status["pause"], status["actions"]), ({"reason": "owner_hold", "awaiting": []},
                                                                 ["cancel", "resume"]))

    def test_a_job_waiting_for_an_authorization_can_be_cancelled_and_still_needs_it(self):
        # test_controller_revisions: paused_run_can_be_cancelled (the job's record; the worker's part needs the loop)
        config = self.frozen()
        with self.assertRaises(ex.AwaitingAuthorization):
            invoke(config, "request_revision", {"revision": self.revision(), "wait": True})
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        cancelled = self.owner.cancel(self.job["job_id"])
        self.assertEqual((cancelled["status"], cancelled["actions"]), ("cancelled", []))
        with self.assertRaisesRegex(ex.AwaitingAnswer, "revision_request-2"):
            self.owner.resume(self.job["job_id"])
        self.authorize(request_id="revision_request-2")  # a cancelled job stopped resumably is authorized too
        self.assertEqual((self.status()["status"], self.status()["actions"]), ("paused", ["cancel", "resume"]))

    def test_authorizing_a_revision_does_not_answer_a_pending_question(self):
        # test_controller_messages: authorizing_revision_does_not_resolve_unanswered_question
        config = self.frozen()
        with self.assertRaises(ex.AwaitingOwner):
            invoke(config, "request_clarification", {"question": "Is zero a value?", "wait": True})
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        self.authorize(expected_revision="initial")
        status = self.status()
        self.assertEqual((status["pause"]["reason"], status["actions"]), ("awaiting_clarification", ["cancel"]))
        with self.assertRaisesRegex(ex.AwaitingAnswer, "clarification-1"):
            self.owner.resume(self.job["job_id"])

    def test_the_owner_names_what_it_reviewed_and_a_stale_view_is_refused(self):
        self.paused()
        with self.assertRaisesRegex(ValueError, "Name the revision request"):
            self.authorize()
        first = self.authorize(expected_revision="initial")["owner_revision"]
        with self.assertRaisesRegex(ex.IdempotencyConflict, "owner revision is " + first):
            self.authorize(self.revision("later-contract"), expected_revision="initial")
        self.assertEqual(self.authorize(self.revision("later-contract"), expected_revision=first)["owner_revision"],
                         "authorization-4")
        # The same grant again is no revision: the check exists now. A reason alone or an empty append is none either.
        for revision in (self.revision(), {"reason": "Question only"}, {"reason": "Empty", "checks": []}):
            with self.subTest(revision=sorted(revision)), self.assertRaisesRegex(ValueError, "exists|change"):
                self.authorize(revision, expected_revision="authorization-4")

    def test_job_authorize_and_its_alias_and_mcp_share_one_core_that_needs_allow_execution(self):
        # test_controller_revisions: cli_and_mcp_share_explicit_owner_entrypoint
        self.paused()
        job, document = str(self.job_dir), self.document(self.revision())
        before = self.artifacts()
        refused = self.cli("job-authorize", job, "--revision", document, "--expected-revision", "initial", status=2)
        self.assertIn("allow", refused["message"].lower())
        with self.assertRaisesRegex(ToolError, "allow"):
            mcp_server.job_operation(job, "authorize", params={"revision": self.revision(), "expected_revision": "initial"})
        with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["control-authorize", job, "--revision", document, "--allow-execution"])  # no owner revision
        self.assertEqual(self.artifacts(), before)
        first = self.cli("job-authorize", job, "--revision", document, "--expected-revision", "initial",
                         "--allow-execution")
        second = self.cli("control-authorize", job, "--revision", self.document(self.revision("alias-contract")),
                          "--expected-revision", first["owner_revision"], "--allow-execution")
        third = mcp_server.job_operation(job, "authorize", allow_execution=True, params={
            "revision": self.revision("mcp-contract"), "expected_revision": second["owner_revision"]})
        self.assertEqual([item["owner_revision"] for item in (first, second, third)],
                         ["authorization-2", "authorization-4", "authorization-6"])
        stale = self.cli("control-authorize", job, "--revision", self.document(self.revision("late")),
                         "--expected-revision", "initial", "--allow-execution", status=2)
        self.assertIn("owner revision is authorization-6", stale["message"])
        names = [check["name"] for check in job_runner.configured(json.loads((self.job_dir / "config.json").read_text()))
                 ["manifest"]["checks"]]
        self.assertEqual(names[-3:], ["extra-contract", "alias-contract", "mcp-contract"])

    def test_a_fixed_job_is_never_authorized(self):
        self.frozen(strategy="fixed")
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Held."))
        with self.assertRaisesRegex(ValueError, "Only a controller job can"):
            self.authorize(expected_revision="initial")
        self.assertEqual(self.artifacts(), [])

    def test_only_a_job_no_worker_runs_is_authorized(self):
        self.frozen()  # running, as far as its record says
        with self.assertRaisesRegex(ValueError, "paused or delivered job"):
            self.authorize(expected_revision="initial")
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        with ex._lock(json.loads((self.job_dir / "config.json").read_text())["active_lock"]):
            with patch.object(job_debug, "LOCK_WAIT", 0.1), self.assertRaisesRegex(RuntimeError, "worker is running"):
                self.authorize(expected_revision="initial")
        self.assertEqual(self.artifacts(), ["baseline-1.json"])  # the freeze's

    def test_an_authorization_whose_command_died_before_its_seal_grants_nothing(self):
        config = self.paused()
        plan = (self.job_dir / "plan.json").read_bytes()
        with patch.object(contract, "install", side_effect=KeyboardInterrupt("killed")), \
                self.assertRaises(KeyboardInterrupt):
            self.authorize(expected_revision="initial")
        self.assertEqual(read_state(config).history[-1]["tool"], "authorize")  # on record
        self.assertEqual(((self.job_dir / "plan.json").read_bytes(), ledger.owner_revision(self.job_dir)), (plan, "initial"))
        self.assertEqual(job_runner.configured(config), config)
        ex._validate_checkpoint(config)
        retried = self.authorize(expected_revision="initial")
        self.assertEqual(ledger.owner_revision(self.job_dir), retried["owner_revision"])
        self.assertEqual([check["name"] for check in job_runner.configured(config)["manifest"]["checks"]][-1],
                         "extra-contract")

    def test_a_changed_authorization_stops_every_launch_before_anything_runs(self):
        # test_controller_revisions: tampered_grant_fails_without_execution
        config = self.paused()
        identity = self.authorize(expected_revision="initial")["owner_revision"]
        path = self.job_dir / "artifacts" / (identity + ".json")
        grant = json.loads(path.read_text())
        grant["grant"]["checks"][0]["argv"] = ["true"]
        path.write_text(json.dumps(grant))
        with self.assertRaisesRegex(ex.CheckpointInvalid, "artifact changed"):
            job_runner.configured(config)
        with self.assertRaisesRegex(ex.CheckpointInvalid, "artifact changed"):
            job_debug.call(self.job_dir, "get_run_state", allow_execution=True)
        self.assertFalse(self.marker.exists())


class ForkTests(NextJob):
    def test_a_fork_keeps_every_contract_plan_naming_its_own_worktree(self):
        config = self.frozen()
        invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        fork = Path(job_debug.fork(self.job_dir)["fork"])
        for name in ("initial.json", "contract-2.json"):  # planned on the original, as the freeze plans
            self.assertEqual(json.loads((fork / "plans" / name).read_text())["root"], str(fork / freeze.ORIGINAL), name)
        self.assertEqual((fork / "plan.json").read_bytes(), (fork / "plans" / "contract-2.json").read_bytes())
        forked = json.loads((fork / "config.json").read_text())
        ex._validate_checkpoint(forked)
        self.assertEqual(invoke(forked, "save_contract", {"reason": "All again"})["outcome"], "saved")
        self.assertEqual(json.loads((fork / "plan.json").read_text())["root"], str(fork / freeze.ORIGINAL))


class RefreezeTests(NextJob):
    """A job of the final set observes again under a new contract (part 2 of the contract work)."""
    save = accepted.NextJob.save
    journal_op = accepted.NextJob.journal_op

    def compare(self, config):
        """compare_behavior of the final set: its result names the baseline it compared with."""
        result = invoke(config, "compare_behavior")
        if result["outcome"] == "blocked":
            raise Refused(result["reason"])
        return result

    def gaps(self, config, profile="behavior"):
        report = invoke(config, "evaluate_acceptance", {"profile": profile})
        return report["outcome"], {name: report["details"][name] for name in report["gaps"]}

    def test_a_new_contract_gives_the_author_its_contract_and_knowledge_and_keeps_the_drafts(self):
        # test_controller_revisions: restored_candidate_receives_current_complete_knowledge (the control inputs)
        config = self.frozen()
        authoring = self.job_dir / "authoring"
        (authoring / "draft.py").write_text("x = 1\n")
        saved = invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        control = json.loads((authoring / rewrite.CONTROL / "contract.json").read_text())
        self.assertEqual(control, rewrite.contract(contract.stored(self.job_dir, saved["contract"])))
        self.assertEqual(len(control["behavior_obligations"]), 1)
        self.assertEqual((authoring / "draft.py").read_text(), "x = 1\n")  # what the author wrote stays
        ex._validate_checkpoint(config)  # the seal holds the new control inputs
        ex._recoverable_checkpoint(config)

    def test_acceptance_is_judged_on_the_requirements_and_a_selection_is_never_acceptance(self):
        # test_agent_controller: revisions_retain_original_obligations_and_old_evidence
        config = self.frozen()
        self.save(config, fixture.GOOD)
        self.compare(config)
        self.assertEqual(self.gaps(config)[0], "passed")
        invoke(config, "save_contract", {"reason": "Diagnose the export", "check_names": ["check-2"]})
        # A baseline belongs to one contract: the new contract owes its own, and compare_behavior says so before it runs.
        with self.assertRaisesRegex(Refused, "The contract in force still needs capture_baseline before a comparison"):
            self.compare(config)
        captured = invoke(config, "capture_baseline")
        self.assertEqual((captured["reused"], captured["executed_checks"]), (False, 1))
        self.compare(config)
        outcome, gaps = self.gaps(config)
        self.assertEqual(outcome, "incomplete")
        self.assertEqual(gaps["current_full_behavior_comparison_missing_or_failed"]["reason"], "diagnostic")
        self.assertEqual(gaps["original_retained_checks_not_passed"]["unverified"], {"missing_result": ["check-1"]})
        self.assertEqual(invoke(config, "deliver", {"reason": "Try"})["outcome"], "blocked")
        # A selection of every check is a selection: its baseline is its own, and diagnostic.
        invoke(config, "save_contract", {"reason": "Both, by name", "check_names": ["check-1", "check-2"]})
        named = invoke(config, "capture_baseline")
        self.assertEqual((named["reused"], named["executed_checks"]), (False, 2))
        self.compare(config)
        self.assertEqual(self.gaps(config)[1]["current_full_behavior_comparison_missing_or_failed"]["reason"], "diagnostic")
        # The complete contract again (no selection): it holds the requirements whole, so the baseline the
        # contract was sealed with is its baseline. The capture it owes finds that one and runs no check.
        # Before: a baseline belonged to one contract by its id, and both checks ran again.
        sealed = [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == "baseline"][0]
        invoke(config, "save_contract", {"reason": "Every check again"})
        with self.assertRaisesRegex(Refused, "The contract in force still needs capture_baseline before a comparison"):
            self.compare(config)  # the step is still taken: it is what says that nothing changed
        again = invoke(config, "capture_baseline")
        self.assertEqual((again["reused"], again["executed_checks"], again["artifact"]), (True, 0, sealed))
        self.compare(config)
        self.assertEqual(self.gaps(config)[0], "passed")
        state = read_state(config)
        self.assertEqual((contract.baseline_contract(state), ledger.head(state.progress)["contract"] != "initial"),
                         ("initial", True))
        self.assertIsNone(freeze.stale(state, ledger.get(self.job_dir, state.history, sealed)))

    def test_a_baseline_a_job_of_the_version_before_captured_under_the_contract_in_force_is_not_stale(self):
        # Before a no-selection contract's baselines belonged with its requirements (contract.baseline_contract),
        # the complete contract a job saved again owned a baseline under its own id. Such a job that goes on
        # under this version was told of the baseline its accepted comparison used: "it was captured under
        # contract contract-2, and contract-2 is in force".
        config = self.frozen()
        self.save(config, fixture.GOOD)
        with patch.object(contract, "baseline_contract", lambda state: ledger.head(state.progress)["contract"]):
            invoke(config, "save_contract", {"reason": "Every check again"})
            own = invoke(config, "capture_baseline")
            self.assertEqual(self.compare(config)["baseline"], own["artifact"])
        state = read_state(config)
        record = ledger.get(self.job_dir, state.history, own["artifact"])
        self.assertEqual((record["reuse_guard"]["contract"], contract.baseline_contract(state)),
                         (ledger.head(state.progress)["contract"], "initial"))
        self.assertIsNone(freeze.stale(state, record))
        self.assertEqual(self.gaps(config)[0], "passed")
        # A baseline of a third contract is stale as before.
        self.assertEqual(freeze.stale(state, {**record, "reuse_guard": {**record["reuse_guard"], "contract": "contract-9"}}),
                         "it was captured under contract contract-9, and " + ledger.head(state.progress)["contract"] + " is in force")

    def test_a_delivery_lists_the_untested_capabilities_of_the_baseline_its_comparison_used(self):
        # A controller job captures again after its seal (under an authorization that appended a valid test of
        # a leaf, for one), and baseline-result.json keeps the sealed baseline. Before, the delivery's result
        # listed the capabilities without a valid test from that file, whatever the job's baseline was by then.
        config = self.frozen()
        self.save(config, fixture.GOOD)
        again = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual(self.compare(config)["baseline"], again["artifact"])
        used = ledger.get(self.job_dir, read_state(config).history, again["artifact"])
        self.assertNotEqual(used, ex._read(self.job_dir / "baseline-result.json"))
        seen = []  # the baseline each call judges by; a call also names what the job settled before its seal
        with patch.object(freeze, "untested_capabilities",
                          side_effect=lambda plan, baseline, settled=None: seen.append(baseline)):
            self.assertNotEqual(invoke(config, "deliver", {"reason": "Deliver"})["outcome"], "blocked")
        self.assertEqual(seen, [used])

    def test_only_a_baseline_of_every_requirement_validates_leaf_tests(self):
        config = self.frozen(check_validation={"design": False})

        def baseline():
            captured = invoke(config, "capture_baseline")["artifact"]
            return ledger.get(self.job_dir, read_state(config).history, captured)
        invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        self.assertNotIn("leaf_coverage", baseline())  # diagnostic: no knockouts, no coverage verdict
        invoke(config, "save_contract", {"reason": "Every check again"})
        self.assertIn("leaf_coverage", baseline())

    def test_a_check_that_fails_on_the_original_is_no_criterion_and_never_a_pass(self):
        config = self.frozen()
        self.save(config, fixture.GOOD)
        failing = {"reason": "The owner's stricter observation", "checks": [{
            "name": "strict-contract", "capabilities": ["core"], "compare": "exit",
            "argv": [sys.executable, "-c", "raise SystemExit(1)"]}]}
        contract.grant(config, failing, expected_revision="initial")  # job-authorize's records, in this process
        config = job_runner.configured(config)
        self.assertEqual(invoke(config, "capture_baseline")["executed_checks"], 3)
        self.compare(config)
        # Change 6.6: the original itself fails it, so it is no criterion. It is listed apart and
        # behavior is accepted on the other checks (before: a gap nothing could close).
        behavior = invoke(config, "evaluate_acceptance", {"profile": "behavior"})
        self.assertEqual((behavior["outcome"], behavior["gaps"]), ("passed", []), behavior)
        self.assertEqual(behavior["not_criteria"], [{"check": "check-3", "reason": "failed_on_original"}])
        # Delivery judges the baseline that comparison used, not the one the job was sealed with.
        self.assertEqual(self.gaps(config, "delivery")[1]["original_coverage_incomplete"]["baseline"], "unverified")
        # The readiness of the new requirements was audited with the authorization.
        readiness = json.loads((self.job_dir / "execution-readiness.json").read_text())
        self.assertIn("strict-contract", sum(readiness["coverage"]["leaf_checks"].values(), []))


class UnusableBaselineTests(NextJob):
    """Work package 7: in the final set an unusable original baseline is an observation."""

    def test_an_unusable_baseline_is_sealed_as_an_observation_and_a_fixed_job_still_stops(self):
        self.manifest["checks"][0]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]  # fails on the original
        config = self.frozen()
        sealed = [op for op in read_state(config).history if op["tool"] == "seal_contract"][-1]["result"]
        self.assertEqual(sealed["baseline"], "unusable")
        self.assertTrue(any("did not pass" in problem for problem in sealed["problems"]))
        # The seal's event says it too (the result of a tool is on no page), with a count and the kinds: which
        # rule refused the baseline and what its record holds against the original, each with how many checks
        # it concerns. No check is named. (Before: "(1 problems, named in this step's result)", which named nothing.)
        said = [event for event in ex._read(self.job_dir / "public.json")["events"]
                if event.get("codes") == ["contract_sealed"]]
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0]["message"].startswith("The contract is sealed: "), said)
        self.assertEqual(len(sealed["problems"]), 1)
        self.assertTrue(said[0]["message"].endswith(
            " The original baseline is no usable oracle (1 problem, named in this step's result: "
            "no_stable_output_comparison for 1 check; issues of the baseline: preexisting_failure for 1 check)."), said)
        self.assertNotIn("core-contract", said[0]["message"])
        # The capture said the same when it ended, before the seal.
        captured = [event["message"] for event in ex._read(self.job_dir / "public.json")["events"]
                    if event.get("codes") == ["baseline_unusable"]]
        self.assertEqual(captured, [
            "The original baseline as it was captured is no usable oracle (1 problem, named in this step's result: "
            "no_stable_output_comparison for 1 check; issues of the baseline: preexisting_failure for 1 check). The job "
            "goes on: unless a later capture is usable, the contract is sealed on this one and the job can at most "
            "deliver with gaps."])
        # The controller reads the result: its checks by alias (test_controller_context), the owner's by name.
        baseline, aliases = ex._read(self.job_dir / "baseline-result.json"), {"core-contract": "check-1"}
        self.assertEqual(freeze.baseline_problems(config, baseline, aliases), sealed["problems"])
        self.assertIn("core-contract", freeze.baseline_problems(config, baseline)[0])
        ex._validate_checkpoint(config)  # recovery does not gate on it either
        self.setUp()
        self.manifest["checks"][0]["argv"] = [sys.executable, "-c", "raise SystemExit(1)"]
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": PASS})
        owner = self.controller(strategy="fixed")
        _, fixed_config = self.direct_job(owner)
        for tool in freeze.order(fixed_config)[:-1]:
            invoke(fixed_config, tool)
        with self.assertRaises(ex.BaselineUnusable):
            invoke(fixed_config, "seal_contract")

    def test_readiness_is_an_audit_when_the_job_is_submitted_and_its_workspace_created(self):
        # export-check covers nothing: the extra capability has no check, so readiness is incomplete
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["core"], "compare": "exit",
                                        "argv": PASS})
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS})
        _, config = self.direct_job(owner)
        self.assertEqual(invoke(config, "create_workspace")["outcome"], "created")
        self.assertEqual(json.loads((Path(config["job_dir"]) / "execution-readiness.json").read_text())["status"],
                         "blocked")
        with self.assertRaises(ReadinessBlocked):  # a fixed job still refuses it
            self.direct_job(self.controller(strategy="fixed"), key="fixed")

    def test_a_controller_job_is_refused_for_what_would_stop_its_baseline_or_its_seal(self):
        # The audit of a controller job was an observation whatever it found. A check input that cannot be
        # fingerprinted is no gap to report: the capture of the baseline stops at it, and two jobs of a pair
        # had been queued and ended there. Nor is a check that the seal of the contract refuses.
        (self.root / "docs").mkdir()
        (self.root / "docs/index.rst").write_text("docs\n")
        (self.root / "CHANGELOG.rst").write_text("changes\n")
        (self.root / "docs/changelog.rst").symlink_to("../CHANGELOG.rst")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Documents")
        self.manifest["checks"][0]["inputs"].append("docs")
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS})
        with self.assertRaises(ReadinessBlocked) as refusal:
            self.direct_job(owner)
        self.assertEqual(set(refusal.exception.issues), {"check_inputs_unavailable_in_commit"})
        self.assertIn("docs/changelog.rst", refusal.exception.details[0])
        self.assertFalse((self.state / "jobs").exists() and any((self.state / "jobs").iterdir()))  # no job was made
        # A check that would freeze production source as its own oracle: an exit-status check on a mapped file.
        self.manifest["checks"][0]["inputs"].remove("docs")
        self.manifest["checks"].append({"name": "export-syntax", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-m", "py_compile", "extra.py"]})
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS})
        with self.assertRaises(ReadinessBlocked) as refusal:
            self.direct_job(owner, key="seal")
        self.assertEqual(set(refusal.exception.issues), {"check_freezes_production_source"})
        self.assertIn("extra.py", refusal.exception.details[0])
        self.assertFalse((self.state / "jobs").exists() and any((self.state / "jobs").iterdir()))

    def test_the_freeze_of_a_controller_job_refuses_what_its_submission_refuses(self):
        # The same reading where the freeze audits its plan (create_workspace, and each time the designed
        # tests change it): the original may have changed since the submission.
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["core"], "compare": "exit",
                                        "argv": PASS})
        owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS})
        _, config = self.direct_job(owner)
        from nanolize.capabilities import plan_capabilities
        plan = plan_capabilities(self.root, self.manifest, excluded=[])  # everything selected, as the job has it
        self.assertEqual(freeze._readiness(config, self.root, plan)["status"], "blocked")  # a gap: observed
        # An input that is missing where the freeze audits is observed too: a recipe may build it yet.
        (self.root / "tests/test_core.py").rename(self.root / "tests/moved.py")
        observed = freeze._readiness(config, self.root, plan)
        self.assertIn(("check_inputs_unavailable", "core-contract"),
                      {(issue["code"], issue.get("check")) for issue in observed["issues"]})
        (self.root / "tests/moved.py").rename(self.root / "tests/test_core.py")
        # A link that the commit holds in an input directory and that leads out of it stops every capture.
        (self.root / "docs").mkdir()
        (self.root / "CHANGELOG.rst").write_text("changes\n")
        (self.root / "docs/changelog.rst").symlink_to("../CHANGELOG.rst")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Documents")
        self.manifest["checks"][0]["inputs"].append("docs")
        with self.assertRaises(ReadinessBlocked) as refusal:
            freeze._readiness(config, self.root, plan_capabilities(self.root, self.manifest, excluded=[]))
        self.assertEqual(set(refusal.exception.issues), {"check_inputs_unavailable_in_commit"})


class InterruptedChangeTests(NextJob):
    """P5: a change of contract a kill interrupted before its seal is undone, never half kept."""

    def sealed_files(self):
        return {name: (self.job_dir / name).read_bytes() for name in (
            "plan.json", "authoring/" + rewrite.CONTROL + "/contract.json",
            "authoring/" + rewrite.CONTROL + "/knowledge/contracts.jsonl", "execution-readiness.json")}

    def test_a_contract_saved_but_not_sealed_is_undone_by_recovery_and_by_a_resume(self):
        config = self.frozen()
        before = self.sealed_files()
        with patch.object(contract, "_seal", side_effect=KeyboardInterrupt("killed")), \
                self.assertRaises(KeyboardInterrupt):
            invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        self.assertNotEqual(self.sealed_files(), before)  # the files changed, the seal did not
        self.assertTrue((self.job_dir / contract.CHANGE).is_dir())
        with self.assertRaises(ex.CheckpointInvalid):  # without the undo nothing could resume
            ex._recoverable_checkpoint(config)
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        resumed = self.owner.resume(self.job["job_id"])
        self.assertIn(resumed["status"], {"queued", "running"})
        fixture.ExecutionTests.wait(self, self.owner, self.job, timeout=120)
        self.assertEqual(self.sealed_files(), before)
        self.assertFalse((self.job_dir / contract.CHANGE).exists())
        self.assertFalse((self.job_dir / "plans" / "contract-2.json").exists())  # the unsealed contract's plan
        ex._recover_checkpoint(config)

    def test_recovery_and_a_call_by_hand_undo_an_unsealed_change_first(self):
        for reader in ("recovery", "a call by hand"):
            with self.subTest(reader=reader):
                self.setUp()
                config = self.frozen()
                before = self.sealed_files()
                with patch.object(contract, "_seal", side_effect=KeyboardInterrupt("killed")), \
                        self.assertRaises(KeyboardInterrupt):
                    invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
                if reader == "recovery":
                    ex._recover_checkpoint(config)
                    self.assertEqual(self.sealed_files(), before)
                else:  # whatever tool it calls reads the job as its checkpoint sealed it
                    ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
                    job_debug.call(self.job_dir, "get_run_state", allow_execution=True)
                    self.assertEqual(self.sealed_files(), before)
                self.assertFalse((self.job_dir / contract.CHANGE).exists())

    def test_an_authorization_killed_before_its_seal_is_undone_and_can_be_granted_again(self):
        config = self.frozen()
        before = self.sealed_files()
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        with patch.object(contract, "audit_readiness", side_effect=KeyboardInterrupt("killed")), \
                self.assertRaises(KeyboardInterrupt):
            job_debug.authorize(self.job_dir, self.revision(), expected_revision="initial", allow_execution=True)
        self.assertEqual(ledger.owner_revision(self.job_dir), "initial")
        granted = job_debug.authorize(self.job_dir, self.revision(), expected_revision="initial", allow_execution=True)
        self.assertNotEqual(self.sealed_files(), before)
        self.assertEqual(ledger.owner_revision(self.job_dir), granted["owner_revision"])
        ex._validate_checkpoint(config)

    def test_a_change_sealed_before_its_kill_is_kept(self):
        config = self.frozen()
        seal = contract._seal

        def sealed_then_killed(*args, **kwargs):
            seal(*args, **kwargs)
            raise KeyboardInterrupt("killed")
        with patch.object(contract, "_seal", side_effect=sealed_then_killed), self.assertRaises(KeyboardInterrupt):
            invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        self.assertTrue((self.job_dir / contract.CHANGE).is_dir())
        after = self.sealed_files()
        contract.reconcile(self.job_dir)
        self.assertEqual(self.sealed_files(), after)
        self.assertFalse((self.job_dir / contract.CHANGE).exists())
        ex._recover_checkpoint(config)
        self.assertEqual(ledger.head(read_state(config).progress)["contract"], "contract-2")

    def test_a_fork_of_a_job_with_an_unsealed_change_has_the_sealed_files(self):
        config = self.frozen()
        before = self.sealed_files()
        with patch.object(contract, "_seal", side_effect=KeyboardInterrupt("killed")), \
                self.assertRaises(KeyboardInterrupt):
            invoke(config, "save_contract", {"reason": "Diagnose", "check_names": ["check-2"]})
        ex._update_public(self.job_dir, lambda record: ex._paused(record, "Paused."))
        fork = Path(job_debug.fork(self.job_dir)["fork"])
        self.assertEqual(json.loads((fork / "plan.json").read_text()),
                         json.loads(before["plan.json"].decode().replace(str(self.job_dir), str(fork))))
        self.assertFalse((fork / contract.CHANGE).exists())
        ex._validate_checkpoint(json.loads((fork / "config.json").read_text()))


if __name__ == "__main__":
    unittest.main()
