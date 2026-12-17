# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of implementation workspaces and author calls, second round: a workspace's author
that worked from a superseded contract and self-check, the job's own self-check that an
authorization left as it was, a workspace's frozen inputs changed between its calls, a runner's own
exit status 124 given back as if nanolize's time limit had stopped it, and a workspace reviewer
charged for drafts it could not copy. Each test drives a frozen job tool by tool through
job_tools.invoke, as test_next_candidates does."""
import json
import os
import sys
import unittest
from unittest.mock import patch

import test_next_candidates as candidates
import test_regressions_candidates as first
from nanolize import execution
from nanolize.job_tools import authoring, contract, ledger, workspaces

read = candidates.read
CONTROL = ".nanolize-rewrite"


class Job(first.Job):
    def create(self):
        created = self.call("create_implementation_workspace", reason="An independent implementation")
        self.assertEqual(created["outcome"], "created", created)
        return created["workspace_id"]

    def control(self, identity=None):
        """The control directory of workspace ``identity``, or of the job's own authoring workspace."""
        root = self.job_dir if identity is None else self.job_dir / "implementation-workspaces" / identity
        return root / "authoring" / CONTROL

    def batch(self, identity, **request):
        return self.call("run_workspace_agents", requests=[{"workspace_id": identity, **request}])


def knowledge(control):
    return {path.name: path.read_bytes() for path in (control / "knowledge").iterdir()}


class ContractInForceTests(Job, unittest.TestCase):
    # Each call keeps what its author found: the contract and whether the self-check was there.
    RUNNER = first.author(
        "(control / ('contract-' + str(n) + '.json')).write_text((control / 'contract.json').read_text())",
        "(control / ('selfcheck-' + str(n))).write_text(str((control / 'selfcheck.py').is_file()))")

    def test_a_workspace_author_works_from_the_contract_in_force(self):
        # Before: the workspace kept the contract it was made with, while its feedback told of the later one.
        self.start(max_attempts=4)
        identity = self.create()
        self.assertEqual([item["id"] for item in read(self.control(identity) / "contract.json")["behavior_obligations"]],
                         ["check-1"])
        saved = self.call("save_contract", reason="Diagnose without the check", check_names=[])
        self.assertEqual(saved["outcome"], "saved", saved)
        ran = self.batch(identity)
        self.assertEqual(ran["calls"][0]["status"], "completed", ran)
        control, job = self.control(identity), self.control()
        seen = read(control / "contract-1.json")  # what its author read as its contract
        self.assertEqual((seen, seen["behavior_obligations"]), (read(job / "contract.json"), []))
        self.assertEqual(read(control / "seen-1.json")["contract_refinement"]["reason"], "Diagnose without the check")
        self.assertEqual(knowledge(control), knowledge(job))
        # As installed, so sealed: the job's own inputs are the same files, and the workspace can be saved.
        state = self.job_state()
        sealed = state.checkpoint["progress"][workspaces.INPUTS][identity]
        self.assertEqual(sealed, workspaces._inputs(control.parent.parent))
        self.assertEqual(sealed, workspaces._installed(state))
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=identity, reason="Keep")["outcome"], "saved")

    def test_the_self_check_is_installed_again_before_each_workspace_call(self):
        # Before: what an author left in place of the self-check and its list was what the next one found.
        self.start(max_attempts=4)
        identity = self.create()
        control = self.control(identity)
        installed = {name: (control / name).read_bytes() for name in ("selfcheck.py", "required-imports.json")}
        elsewhere = self.base / "not-the-job-s"
        elsewhere.write_text("left as it is\n")
        (control / "selfcheck.py").unlink()
        (control / "required-imports.json").unlink()
        (control / "required-imports.json").symlink_to(elsewhere)  # replaced, never written through
        self.assertEqual(self.batch(identity)["calls"][0]["status"], "completed")
        self.assertEqual((control / "selfcheck-1").read_text(), "True")
        self.assertFalse((control / "required-imports.json").is_symlink())
        self.assertEqual({name: (control / name).read_bytes() for name in installed}, installed)
        self.assertEqual(elsewhere.read_text(), "left as it is\n")


class RequirementsSelfCheckTests(Job, unittest.TestCase):
    def authorized_check(self):
        """A behavior check the owner authorizes later, of a test file of the original that imports the
        core's ``read``; the frozen checks import nothing of the project (their scope is not inspected)."""
        (self.root / "tests" / "test_reader.py").write_text("from core import read\nassert read({}, 'x', 1) == 1\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A test the owner authorizes later")
        return {"reason": "Pin the reader", "checks": [{
            "name": "reader-contract", "capabilities": ["core"], "compare": "exit", "inputs": ["tests/test_reader.py"],
            "test_nodes": ["tests/test_reader.py"], "argv": [sys.executable, "-B", "-c", "pass"]}]}

    def test_an_authorization_gives_the_job_and_its_workspaces_the_self_check_of_its_new_requirements(self):
        # Before: job-authorize left the job's required-imports.json as the freeze wrote it, and a workspace
        # kept the one it was made with.
        revision = self.authorized_check()
        self.start(max_attempts=4)
        identity = self.create()
        self.assertEqual([read(self.control(where) / "required-imports.json") for where in (None, identity)], [[], []])
        granted = contract.grant(self.config, revision, expected_revision="initial")  # job-authorize's records
        self.assertEqual(granted["outcome"], "authorized", granted)
        required = [{"module": "core", "names": ["read"]}]
        self.assertEqual(read(self.control() / "required-imports.json"), required)
        self.assertEqual(self.batch(identity)["calls"][0]["status"], "completed")
        self.assertEqual(read(self.control(identity) / "required-imports.json"), required)

    def test_a_diagnostic_contract_keeps_the_self_check_of_the_requirements(self):
        # What a candidate has to pass stays the requirements' while a contract selects fewer of their checks.
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py"]
        self.start(max_attempts=4)
        identity = self.create()
        required = [{"module": "core", "names": ["read"]}]
        self.assertEqual(read(self.control() / "required-imports.json"), required)
        self.assertEqual(self.call("save_contract", reason="Diagnose without the check", check_names=[])["outcome"],
                         "saved")
        self.assertEqual(read(self.control() / "contract.json")["behavior_obligations"], [])
        self.assertEqual(self.batch(identity)["calls"][0]["status"], "completed")
        self.assertEqual([read(self.control(where) / "required-imports.json") for where in (None, identity)],
                         [required, required])


class SealedInputTests(Job, unittest.TestCase):
    def test_a_workspace_whose_inputs_changed_between_calls_takes_no_call_and_is_never_saved(self):
        # Before: only a change during a call counted; one made between two calls was accepted as frozen.
        self.start(max_attempts=4)
        ids = [self.create(), self.create()]
        self.assertEqual(self.call("run_workspace_agents", requests=[{"workspace_id": ids[0], "instructions": "good"}])[
            "calls"][0]["status"], "completed")
        overview = self.control(ids[0]) / "knowledge" / "overview.md"
        overview.write_text(overview.read_text() + "\nA note someone added between calls.\n")
        (self.control(ids[1]) / "contract.json").write_text(json.dumps({"rewritten": True}))  # before its first call
        spent, sealed = self.progress()["author_attempts"], self.sealed()
        for identity in ids:
            for refused in (self.batch(identity, instructions="good"),
                            self.call("save_workspace_candidate", workspace_id=identity, reason="Keep")):
                self.assertEqual(refused["outcome"], "blocked")
                self.assertEqual(refused["reason"], identity + " had its frozen inputs changed")
        self.assertEqual([(item["usable"], item["problem"]) for item in self.call("get_workspace_status")["workspaces"]],
                         [(False, "had its frozen inputs changed")] * 2)
        self.assertEqual([item["usable"] for item in workspaces.workspaces(self.job_state())["items"]], [False, False])
        self.assertEqual((self.progress()["author_attempts"], self.sealed()), (spent, sealed))  # nothing charged
        self.assertEqual(ledger.candidates(self.job_state()), [])

    def test_a_stop_between_a_workspace_s_new_inputs_and_their_seal_changes_none_of_them(self):
        # The contract in force is installed, and the stop comes before the batch seals it: what the
        # workspace holds then is that contract's, not a change.
        self.start(max_attempts=4)
        identity = self.create()
        self.call("save_contract", reason="Diagnose without the check", check_names=[])
        with patch.object(workspaces, "reseal", side_effect=execution.JobCancelled("Owner requested cancellation")), \
                self.assertRaises(execution.JobCancelled):
            self.batch(identity)
        execution._recover_checkpoint(self.config)
        self.assertNotEqual(self.sealed()["progress"][workspaces.INPUTS][identity],
                            workspaces._inputs(self.control(identity).parent.parent))
        self.assertEqual(self.call("get_workspace_status")["workspaces"][0]["usable"], True)
        self.assertEqual(self.batch(identity)["calls"][0]["status"], "completed")
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 1)


class OwnExitStatusTests(Job, unittest.TestCase):
    RUNNER = first.author(
        "if 'own124' in actions: sys.exit(124)",  # a wrapper such as timeout that stopped it at a limit of its own
        # A runner that ends its session for the time nanolize gave it, a little before, as the Claude Code adapter does.
        "if 'deadline' in actions: import os; "
        "time.sleep(max(0, float(os.environ['NANOLIZE_RUNNER_DEADLINE']) - time.time() - 0.5)); sys.exit(124)")

    def test_a_runner_s_own_exit_status_124_is_an_ordinary_failed_call(self):
        # Before: every exit status 124 was taken for nanolize's time limit, and the call was given back.
        self.start(max_attempts=3, runner_timeout=30)
        called = self.call("run_agent", instructions="good own124")
        self.assertEqual((called["outcome"], called["exit_code"], "counted" in called), ("failed", 124, False))
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 1)
        identity = self.create()
        call, = self.batch(identity, instructions="util own124")["calls"]
        self.assertEqual((call["status"], call["exit_code"], "time_limited" in call), ("failed", 124, False))
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 2)
        receipts = [line for line in execution.author_usage(self.job_dir)]
        self.assertEqual([line["exit_code"] for line in receipts], [124, 124])

    def test_a_runner_that_ends_its_session_for_the_time_it_was_given_was_stopped_at_nanolize_s_limit(self):
        self.start(max_attempts=2, runner_timeout=4)
        called = self.call("run_agent", instructions="good deadline")
        self.assertEqual((called["outcome"], called["exit_code"], called.get("counted")), ("failed", 124, False))
        self.assertEqual(self.sealed()["progress"]["author_attempts"], 0)
        self.assertEqual((self.job_dir / "authoring" / "core.py").read_text(), candidates.GOOD)  # the drafts stay

    def test_the_time_a_runner_may_take_to_report_is_the_claude_code_adapter_s(self):
        from nanolize.runners import _claude_session, claude_author
        self.assertGreaterEqual(execution.REPORTING_SECONDS, claude_author.EARLY)
        for limit in (60, 300, 1500, 3600, 14400):
            self.assertLessEqual(_claude_session.reserve(limit, claude_author.EARLY), execution.reporting_time(limit))
        self.assertTrue(authoring.uncounted(execution.TimeLimited(execution.TIME_LIMITED), True))
        self.assertFalse(authoring.uncounted(execution.TIME_LIMITED, True))


@unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root reads every file")
class UnreadableWorkspaceDraftTests(Job, unittest.TestCase):
    RUNNER = first.author(
        "if 'lock' in actions: import os; (root / 'secret.py').write_text('X = 1\\n'); os.chmod(root / 'secret.py', 0)",
        "if 'unlock' in actions: (root / 'secret.py').unlink(missing_ok=True)")

    def test_a_workspace_reviewer_is_refused_before_it_is_charged_when_the_drafts_cannot_be_read(self):
        # Before: the call was charged, and then copying the drafts raised PermissionError.
        self.start(max_attempts=5)
        identity = self.create()
        call, = self.batch(identity, instructions="good lock")["calls"]
        self.assertEqual((call["status"], call["problem"]), ("rejected", "left links or unreadable generated files"))
        sealed = self.sealed()
        refused = self.batch(identity, role="reviewer")
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn(identity + " holds drafts that cannot be read", refused["reason"])
        self.assertIn("an author call of another role", refused["reason"])
        self.assertEqual(self.sealed(), sealed)  # nothing was charged
        # The way out it names: an author call of another role there removes the file, and a reviewer can start.
        self.assertEqual(self.batch(identity, instructions="unlock")["calls"][0]["status"], "completed")
        self.assertEqual(self.batch(identity, role="reviewer", instructions="read")["calls"][0]["status"], "completed")
        self.assertEqual(self.progress()["author_attempts"], 3)


if __name__ == "__main__":
    unittest.main()
