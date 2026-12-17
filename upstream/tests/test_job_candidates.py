# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A controller job's candidates and state head: the archive, each candidate's record, the binding
evidence is found by, and the rule that the progress on disk is the progress a checkpoint sealed."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_auto_repair as repair
import test_job_tools as tools
from nanolize import execution, job_debug, job_runner, records
from nanolize import rewrite_stages as stages
from nanolize.job_tools import _append, invoke, ledger, read_journal, read_state

SAVED = "The drafts of the %s author call"  # the reason of a save the advice makes
HEAD = {"candidate": None, "selected": None, "delivered": False, "contract": "initial",
        "requirements_contract": "initial", "owner_revision": "initial", "awaiting": None}


def read(path):
    return json.loads(Path(path).read_text())


def shown(run):
    """A state head without the digests of the candidate records it names until the journal does,
    and without the sealed original's tree (the freeze's, track B2)."""
    return run and {key: value for key, value in run.items() if key not in ("records", "original")}


class BindingTests(unittest.TestCase):
    """The binding and the lookup by it, on a bare controller job."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-binding-")
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        self.config = {"job_id": "a" * 32, "job_dir": str(self.job), "strategy": {"name": "controller"},
                       "candidate_checks": [{"name": "unit", "argv": [sys.executable, "-c", "pass"]}]}

    def state(self, candidate="candidate-2", **changes):
        job = tools.state("edited", 2, config={**self.config, **changes},
                          progress={"run": {**HEAD, "candidate": candidate}})
        history = tuple(entry for entry in read_journal(self.job) if entry["kind"] == "op")
        return tools.JobState(job.config, job.checkpoint, job.progress, history, history, 1)

    def observe(self, kind, value, binding):
        _append(self.job, {**tools.op("compare_behavior"), "started_at": "t", "candidate": binding["candidate"],
                           "artifacts": [ledger.put(self.job, kind, value)], "binding": binding})

    def test_the_binding_names_the_candidate_the_contract_the_revisions_and_the_check_environment(self):
        bound = ledger.binding(self.state())
        self.assertEqual(set(bound), {"candidate", "commit", "tree_sha256", "content_sha256", "contract",
                                      "owner_revision", "environment_revision", "original_environment_revision",
                                      "environment"})
        # The contract and the revisions cannot change yet; the candidate is the state head's.
        self.assertEqual({key: bound[key] for key in ("candidate", "commit", "contract", "owner_revision",
                                                      "environment_revision")},
                         {"candidate": "candidate-2", "commit": "0" * 40, "contract": "initial",
                          "owner_revision": "initial", "environment_revision": 0})
        self.assertEqual(ledger.binding(self.state()), bound)
        self.assertEqual(ledger.binding(self.state("candidate-3")), {**bound, "candidate": "candidate-3"})
        self.assertIsNone(ledger.binding(self.state(None))["candidate"])
        # Checks that run in another environment, or through another executable, observe something else.
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "7"}):
            self.assertNotEqual(ledger.binding(self.state())["environment"], bound["environment"])
        other = [{"name": "unit", "argv": ["/bin/sh", "-c", "true"]}]
        self.assertNotEqual(ledger.binding(self.state(candidate_checks=other))["environment"], bound["environment"])
        self.assertRegex(bound["environment"], "^[0-9a-f]{64}$")  # a digest: no check name or path
        # The content is the sealed tree's files without its commit: the same bytes under another commit (a
        # restore) are the same content; no files sealed, no content.
        self.assertIsNone(bound["content_sha256"])
        files = {"core.py": {"sha256": "1" * 64, "mode": 0o644}}

        def sealed(head, files):
            job = self.state()
            tree = {**job.checkpoint["candidate_tree"], "head": head, "files": files}
            return tools.JobState(job.config, {**job.checkpoint, "candidate_tree": tree}, job.progress, job.ops,
                                  job.history, 1)
        first, again = ledger.binding(sealed("1" * 40, files)), ledger.binding(sealed("2" * 40, files))
        self.assertEqual(first["content_sha256"], records.digest(files))
        self.assertEqual((again["content_sha256"], again["commit"] != first["commit"],
                          again["tree_sha256"] != first["tree_sha256"]), (first["content_sha256"], True, True))
        self.assertNotEqual(ledger.binding(sealed("1" * 40, {**files, "util.py": files["core.py"]}))["content_sha256"],
                            first["content_sha256"])
        # A fixed job keeps the binding it had.
        self.assertFalse({"environment", "content_sha256"} & set(ledger.binding(self.state(strategy={"name": "fixed"}))))

    def test_latest_is_the_newest_artifact_of_a_kind_observed_under_the_current_binding(self):
        current = ledger.binding(self.state())
        earlier = {**current, "candidate": "candidate-1"}
        self.assertEqual(ledger.latest(self.state(), "verification"), (None, None))
        self.observe("verification", {"round": 1}, earlier)
        self.assertEqual(ledger.latest(self.state(), "verification"), (None, None))  # another candidate's
        self.observe("verification", {"round": 2}, current)
        self.observe("verification", {"round": 3}, current)
        self.observe("checks", {"round": 4}, current)
        self.observe("verification", {"round": 5}, earlier)  # newer in the journal, but not of this binding
        self.observe("verification", {"round": 6}, {**current, "environment": "0" * 64})
        self.observe("verification", {"round": 7}, {**current, "contract": "contract-2"})
        entry, content = ledger.latest(self.state(), "verification")
        self.assertEqual((entry["id"], entry["kind"], entry["seq"], entry["candidate"], content),
                         ("verification-3", "verification", 3, "candidate-2", {"round": 3}))
        self.assertEqual(ledger.latest(self.state(), "checks")[1], {"round": 4})
        self.assertEqual(ledger.latest(self.state(), "installation"), (None, None))
        self.assertEqual(ledger.latest(self.state("candidate-1"), "verification")[1], {"round": 5})
        (self.job / "artifacts" / "verification-3.json").write_text('{"round": 9}')
        with self.assertRaisesRegex(execution.CheckpointInvalid, "artifact changed: verification-3"):
            ledger.latest(self.state(), "verification")  # changed evidence supports nothing

    def test_a_candidates_record_takes_the_candidates_id_and_the_other_artifacts_keep_counting(self):
        record = {"id": "candidate-5", "attempt": 5}
        self.assertEqual(ledger.put(self.job, "candidate", record)["id"], "candidate-5")
        self.assertEqual([ledger.put(self.job, kind, {})["id"] for kind in ("checks", "agent")], ["checks-1", "agent-2"])
        self.assertEqual(ledger.put(self.job, "candidate", {"id": "candidate-6"})["kind"], "candidate")
        self.assertEqual(ledger.put(self.job, "verification", {})["id"], "verification-3")
        _append(self.job, {**tools.op("save_candidate"), "started_at": "t", "artifacts": [
            {"id": "candidate-5", "kind": "candidate", "sha256": ledger.put(self.job, "candidate", record)["sha256"]}]})
        self.assertEqual(ledger.candidates(self.state()), [record])

    def test_only_a_controller_job_with_a_sealed_checkpoint_is_checked(self):
        sealed = {"phase": "initial", "author_attempts": 1, "run": {**HEAD, "candidate": "candidate-1"}}

        def job(strategy, on_disk, ops=(), seal=True):
            made = tools.state("edited", 1, ops, config={**self.config, "strategy": {"name": strategy}},
                               progress={**sealed, **on_disk})
            checkpoint = {**made.checkpoint, **({"progress": sealed} if seal else {})}
            return tools.JobState(made.config, checkpoint, made.progress, made.ops, made.history, 1)
        changed = {"author_attempts": 999}
        ledger.check_progress(job("controller", {}))
        ledger.check_progress(job("fixed", changed))  # fixed jobs are as they were
        ledger.check_progress(job("controller", changed, seal=False))  # nothing sealed to compare with
        ledger.check_progress(tools.state(config=self.config, progress=changed))  # before the first checkpoint
        with self.assertRaisesRegex(execution.CheckpointInvalid, "differs from the progress its last checkpoint sealed"):
            ledger.check_progress(job("controller", changed))
        with self.assertRaises(execution.CheckpointInvalid):
            ledger.check_progress(job("controller", {"run": {**HEAD, "candidate": "candidate-2"}}))
        # Whatever ran last: a controller job's tools seal what they change (test_next_advice.LedgerRuleTests).
        for ops in ([tools.op("run_agent")], [tools.op("save_candidate", "rejected", attempt=2)],
                    [tools.op("deliver", "succeeded"), tools.op("get_run_state", "ok")]):
            with self.assertRaises(execution.CheckpointInvalid):
                ledger.check_progress(job("controller", changed, ops))


class CandidateTests(unittest.TestCase):
    """Real controller jobs driven by a scripted controller (see test_job_tools.JobToolTests)."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    parts_contract = tools.JobToolTests.parts_contract
    body_runner = tools.JobToolTests.body_runner
    scripted_runner = tools.JobToolTests.scripted_runner
    drive = tools.JobToolTests.drive
    follow = staticmethod(tools.JobToolTests.follow)
    jobs = tools.JobToolTests.jobs

    # The head of repaired()'s job once it is delivered.
    DELIVERED = {**HEAD, "candidate": "candidate-2", "selected": {"id": "candidate-2", "reason": "attempt_limit_reached"},
                 "delivered": True}

    def repaired(self):
        """A delivered job with two candidates: the first regresses, the repair still fails a test."""
        job, result, _ = self.drive(self.follow, [repair.B4, repair.B3], max_attempts=2)
        self.assertEqual(result["status"], "delivered_with_failures", result)
        job_dir = self.private(job, "")
        return job_dir, read(job_dir / "config.json")

    def held(self):
        """A job whose controller waits for the owner right after the first candidate was made."""
        def ask(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in tools.FREEZE]
            return [("run_agent", {}), ("save_candidate", {"reason": "Its drafts"}),
                    ("request_clarification", {"question": "Is zero a value?", "wait": True})]
        with self.assertRaises(execution.AwaitingOwner):
            self.drive(ask, policy=tools.ATTENDED)
        job_dir = self.jobs("clarifications.json")
        return job_dir, read(job_dir / "config.json")

    def test_each_candidate_is_archived_and_recorded_with_how_it_was_made(self):
        job_dir, config = self.repaired()
        state = read_state(config)
        first, second = ledger.candidates(state)
        self.assertEqual([(item["id"], item["attempt"], item["made"], item["contract"]) for item in (first, second)],
                         [("candidate-1", 1, {"by": "author", "mode": "initial", "reason": SAVED % "initial"}, "initial"),
                          ("candidate-2", 2, {"by": "author", "mode": "behavior_repair",
                                              "reason": SAVED % "behavior_repair"}, "initial")])
        for record, body in ((first, repair.B4), (second, repair.B3)):
            archive = job_dir / "candidates" / record["id"]
            self.assertEqual((archive / "core.py").read_text(), body)
            self.assertEqual(record["archive"], {"attempt": record["id"], "files": stages.generated_files(archive),
                                                 "modes": {name: (archive / name).stat().st_mode & 0o777
                                                           for name in record["archive"]["files"]}})
            self.assertEqual(record["commit"], read(job_dir / "attempts" / str(record["attempt"]) / "candidate.json")["git_head"])
            # One id names the candidate, its archive and its record in the ledger.
            self.assertEqual(ledger.get(job_dir, state.history, record["id"]), record)
            self.assertEqual(ledger.archived(job_dir, state.history, record["id"]), (record, archive))
        self.assertFalse(any(".nanolize-rewrite" in path.parts for path in (job_dir / "candidates").rglob("*")))
        made = [[item["id"] for item in entry["artifacts"]] for entry in state.history
                if entry["tool"] in {"run_agent", "save_candidate"}]
        self.assertEqual(made, [["agent-2"], ["candidate-1"], ["agent-4"], ["candidate-2"]])  # other ids still count
        # The state head names the current candidate (here selected and delivered), and so does every binding.
        self.assertEqual(shown(read(job_dir / "rewrite-progress.json")["run"]), self.DELIVERED)
        self.assertEqual((ledger.candidate(state), ledger.binding(state)["candidate"], ledger.binding(state)["commit"]),
                         ("candidate-2", "candidate-2", second["commit"]))
        # What was observed on the current candidate is found by the current binding, and only that.
        entry, report = ledger.latest(state, "verification")
        self.assertEqual((entry["candidate"], entry["tool"], report["candidate_git_head"]),
                         ("candidate-2", "compare_behavior", second["commit"]))
        self.assertEqual(entry["id"], [item["id"] for item in ledger.index(state.history) if item["kind"] == "verification"][-1])
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "7"}):
            self.assertEqual(ledger.latest(read_state(config), "verification"), (None, None))

    def test_the_state_head_is_sealed_with_every_checkpoint_and_recovery_restores_it(self):
        job_dir, config = self.repaired()
        sealed = {path.name: shown(read(path)["progress"].get("run"))
                  for path in sorted((job_dir / "checkpoints").glob("*.json"))}
        self.assertEqual(sealed, {"0-frozen.json": HEAD,  # no candidate yet: the freeze's head
                                  "1-edited.json": {**HEAD, "candidate": "candidate-1"},
                                  "1-frozen.json": {**HEAD, "candidate": "candidate-1"},  # before the repair call
                                  "2-edited.json": self.DELIVERED})  # resealed by the selection and the delivery
        self.assertEqual(ledger.head({}), HEAD)
        path = job_dir / "rewrite-progress.json"
        path.write_text(json.dumps({**read(path), "run": {**HEAD, "candidate": "candidate-9", "delivered": False}}))
        execution._recover_checkpoint(config)
        self.assertEqual(read(path), read(job_dir / "checkpoint.json")["progress"])
        self.assertEqual(shown(ledger.head(read(path))), self.DELIVERED)

    def test_a_fixed_job_keeps_its_state_head_and_candidate_archive_as_internal_details(self):
        self.parts_contract()
        self.body_runner([repair.B4, repair.B3])
        job, config = self.direct_job(self.controller(max_attempts=2))
        execution._pipeline(config)
        job_dir = self.private(job, "")
        self.assertEqual(read(job_dir / "public.json")["status"], "delivered_with_failures")
        # Since phase 5 a fixed job runs on the final tools, which keep the ledger (plan.md 6, phase 5).
        self.assertEqual(ledger.head(read(job_dir / "rewrite-progress.json"))["candidate"], "candidate-2")
        self.assertEqual(sorted(path.name for path in (job_dir / "candidates").iterdir()), ["candidate-1", "candidate-2"])
        self.assertEqual(ledger.candidate(read_state(config)), "candidate-2")

    def test_an_archived_candidate_is_restored_only_while_its_files_and_modes_are_unchanged(self):
        job_dir, config = self.repaired()
        history = read_state(config).history
        progress = read(job_dir / "rewrite-progress.json")
        self.assertEqual((job_dir / "authoring" / "core.py").read_text(), repair.B3)
        record = ledger.restore(job_dir, history, progress, "candidate-1")
        self.assertEqual((record["id"], (job_dir / "authoring" / "core.py").read_text()), ("candidate-1", repair.B4))
        self.assertEqual(stages.generated_files(job_dir / "authoring"), record["archive"]["files"])
        self.assertEqual(progress["restorations"], 1)
        self.assertTrue((job_dir / "authoring" / ".nanolize-rewrite" / "contract.json").is_file())  # controls stay
        for unknown in ("candidate-3", "agent-1", "verification-3"):  # only a candidate's record names an archive
            with self.assertRaises(KeyError) as caught:
                ledger.restore(job_dir, history, progress, unknown)
            self.assertEqual(caught.exception.args, (unknown,))
        archive = job_dir / "candidates" / "candidate-2"

        def refused(reason):
            with self.assertRaisesRegex(execution.CheckpointInvalid, "Candidate archive changed: candidate-2.*" + reason):
                ledger.archived(job_dir, history, "candidate-2")
            with self.assertRaises(execution.CheckpointInvalid):
                ledger.restore(job_dir, history, progress, "candidate-2")
            self.assertEqual((job_dir / "authoring" / "core.py").read_text(), repair.B4)  # the drafts were not touched
        (archive / "core.py").write_text(repair.B2)
        refused("snapshot changed")
        (archive / "core.py").write_text(repair.B3)
        (archive / "added.py").write_text("x = 1\n")
        refused("snapshot changed")
        (archive / "added.py").unlink()
        (archive / "core.py").chmod(0o755)
        refused("permissions changed")
        (archive / "core.py").chmod(record["archive"]["modes"]["core.py"])
        self.assertEqual(ledger.restore(job_dir, history, progress, "candidate-2")["id"], "candidate-2")
        self.assertEqual(((job_dir / "authoring" / "core.py").read_text(), progress["restorations"]), (repair.B3, 2))
        (job_dir / "artifacts" / "candidate-2.json").write_text("{}")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "artifact changed: candidate-2"):
            ledger.archived(job_dir, history, "candidate-2")

    def test_a_restored_candidate_records_the_candidate_it_came_from(self):
        def answer(context):
            advised = context["advice"]
            if advised["step"]["tool"] == "run_agent" and context["job"]["author_attempts"] >= 2:
                # The agent stops repairing: it restores the best candidate with the stop as its reason.
                return [("restore_candidate", {"candidate_id": advised["best"], "reason": "controller_stopped"})]
            return self.follow(context)
        job, result, _ = self.drive(answer, [repair.B4, repair.B4 + "\n# no better\n"], max_attempts=9)
        self.assertEqual((result["status"], result["result"]["rewrite_progress"]["stop_reason"]),
                         ("delivered_with_failures", "controller_stopped"))
        job_dir = self.private(job, "")
        state = read_state(read(job_dir / "config.json"))
        records = ledger.candidates(state)
        self.assertEqual([(item["id"], item["made"]) for item in records],
                         [("candidate-1", {"by": "author", "mode": "initial", "reason": SAVED % "initial"}),
                          ("candidate-2", {"by": "author", "mode": "behavior_repair", "reason": SAVED % "behavior_repair"}),
                          ("candidate-3", {"by": "restore", "mode": "restore", "restored_from": "candidate-1",
                                           "reason": "controller_stopped"})])
        self.assertEqual(records[2]["archive"]["files"], records[0]["archive"]["files"])
        self.assertNotEqual(records[2]["archive"]["files"], records[1]["archive"]["files"])
        self.assertEqual(ledger.head(state.progress)["candidate"], "candidate-3")

    def test_rejected_output_makes_no_candidate(self):
        self.scripted_runner(["tests", "good"])  # a verifier-owned test file, then correct code without it
        saves = []

        def answer(context):
            last = (context["last_results"] or [{}])[-1]
            if last.get("tool") == "save_candidate":  # the state head the round after each save shows
                saves.append((last["result"]["outcome"], context["head"]["candidate"]))
            return self.follow(context)
        job, result, _ = self.drive(answer)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        job_dir = self.private(job, "")
        state = read_state(read(job_dir / "config.json"))
        self.assertEqual(saves, [("rejected", None), ("done", "candidate-2")])  # after the rejection: still none
        self.assertEqual([item["id"] for item in ledger.candidates(state)], ["candidate-2"])  # the attempt's number
        self.assertEqual(sorted(path.name for path in (job_dir / "candidates").iterdir()), ["candidate-2"])
        self.assertEqual(sorted(path.name for path in (job_dir / "artifacts").glob("candidate-*")), ["candidate-2.json"])
        self.assertEqual(ledger.head(state.progress)["candidate"], "candidate-2")

    def test_a_fork_copies_the_candidate_archive_and_starts_from_the_sealed_progress(self):
        job_dir, config = self.repaired()
        self.assertEqual(read(job_dir / "rewrite-progress.json"), read(job_dir / "checkpoint.json")["progress"])
        fork = Path(job_debug.fork(job_dir, self.base / "fork")["fork"])
        forked = read(fork / "config.json")
        self.assertEqual(read(fork / "rewrite-progress.json"), read(fork / "checkpoint.json")["progress"])
        state = read_state(forked)
        self.assertEqual([item["id"] for item in ledger.candidates(state)], ["candidate-1", "candidate-2"])
        for record in ledger.candidates(state):
            archive = ledger.archived(fork, state.history, record["id"])[1]
            self.assertEqual(archive, fork / "candidates" / record["id"])
            self.assertEqual({path.name: path.read_bytes() for path in archive.iterdir()},
                             {path.name: path.read_bytes() for path in (job_dir / "candidates" / record["id"]).iterdir()})
        shown = job_debug.call(fork, "get_run_state", allow_execution=True)  # a new session: nothing explains a difference
        self.assertEqual((shown["outcome"], shown["candidate"]), ("ok", "candidate-2"))
        self.assertEqual(ledger.restore(fork, state.history, dict(state.progress), "candidate-1")["id"], "candidate-1")
        self.assertEqual((job_dir / "authoring" / "core.py").read_text(), repair.B3)  # the original job's drafts stay

    def test_state_tampering_is_not_converted_into_a_tool_error(self):
        job_dir, config = self.held()
        path = job_dir / "rewrite-progress.json"
        sealed = read(path)
        self.assertEqual((sealed["run"]["candidate"], invoke(config, "get_run_state")["outcome"]), ("candidate-1", "ok"))
        before = read_journal(job_dir)
        for change in ({"author_attempts": 999}, {"run": {**sealed["run"], "candidate": "candidate-7"}},
                       {"run": {**sealed["run"], "delivered": True}}):
            path.write_text(json.dumps({**sealed, **change}))
            for query, params in (("get_operation_history", {}), ("get_run_state", {}), ("get_feedback_history", {}),
                                  ("get_operation_status", {"operation_id": "op-3"}), ("run_checks", {})):
                with self.assertRaisesRegex(execution.CheckpointInvalid, "rewrite progress differs"):
                    invoke(config, query, params)
            # Between two steps the job refuses before its strategy decides anything from the changed state.
            with patch("nanolize.effort_runner.run_agent") as agent, self.assertRaises(execution.CheckpointInvalid):
                job_runner.step(config)
            agent.assert_not_called()
        path.unlink()  # a removed file is changed progress too
        with self.assertRaises(execution.CheckpointInvalid):
            invoke(config, "get_run_state")
        self.assertEqual(read_journal(job_dir), before)  # raised: no call left a result, a refusal or an error line
        execution._recover_checkpoint(config)  # what a resume does first: back to the sealed progress
        self.assertEqual(read(path), sealed)
        self.assertEqual(invoke(config, "get_run_state")["candidate"], "candidate-1")

    def test_progress_changed_during_a_round_stops_the_job_instead_of_failing_a_call(self):
        def answer(context):
            if context["round"] == 1:
                return [(tool, {}) for tool in tools.FREEZE]
            if context["round"] == 2:
                return [("run_agent", {}), ("save_candidate", {"reason": "Its drafts"})]
            path = self.jobs("rewrite-progress.json") / "rewrite-progress.json"
            path.write_text(json.dumps({**read(path), "author_attempts": 0}))  # an attempt handed back from outside
            return [("get_knowledge", {"limit": 1}), ("run_checks", {})]  # a query first (plan S8: no get_run_state)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "rewrite progress differs"):
            self.drive(answer)
        job_dir = self.jobs("rewrite-progress.json")
        ops = [entry for entry in read_journal(job_dir) if entry["kind"] == "op"]
        self.assertEqual(ops[-1]["tool"], "save_candidate")  # the batch's calls never ran and left no failed result

    def test_a_controller_job_leaves_no_progress_unsealed_between_its_steps(self):
        unsealed = []

        def answer(context):
            job_dir = next((self.state / "jobs").glob("*/checkpoint.json"), None)
            if job_dir and read(job_dir.parent / "rewrite-progress.json") != read(job_dir)["progress"]:
                unsealed.append(context["advice"]["step"]["tool"])
            return [("get_knowledge", {"limit": 1}), *self.follow(context)]  # a query (plan S8: no get_run_state)
        self.scripted_runner(["tests", "bad", "good"])  # rejected output, a regression, then its repair
        job, result, contexts = self.drive(answer, max_attempts=3)
        self.assertEqual(result["status"], "completed_with_gaps", result)
        # Not after the refused save, nor after an author call: the job went on, queries included.
        self.assertEqual(unsealed, [])
        ops = [entry for entry in read_journal(self.private(job, "")) if entry.get("kind") == "op"]
        self.assertEqual([entry["outcome"] for entry in ops if entry["tool"] == "save_candidate"],
                         ["rejected", "done", "done"])
        # The query ran in every round: refused until the seal wrote the knowledge, then answered.
        unsealed = sum(context["contract"] is None for context in contexts)
        self.assertEqual([entry["status"] for entry in ops if entry["tool"] == "get_knowledge"],
                         ["blocked"] * unsealed + ["ok"] * (len(contexts) - unsealed))


if __name__ == "__main__":
    unittest.main()
