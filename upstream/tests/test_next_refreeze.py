# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The re-freeze a new contract owes (E2E run 7, findings 4 and 5).

An authorization's contract carries new requirements, and the contract in force gets an original
baseline (capture_baseline) before any evidence: that capture is all a change of contract owes
(no step writes test facts). A diagnostic contract the controller saves meanwhile (for example
every check again, as the guide asks before the final comparison) owes its own baseline, the
job's default step takes the re-freeze first, and a batch chosen before the authorization is over.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_next_contract as contracts
from test_leaf_test_design import FAKE_PYTEST
from nanolize import execution as ex
from nanolize import rewrite
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import _append, contract, freeze, invoke, ledger, read_state, workspaces
from nanolize.knowledge import build_knowledge
from nanolize.repository import fingerprint
from nanolize.strategies import Step, advice, controller

PASS = contracts.PASS
POLICY = {"design": False}
CAPTURE = {"step": "capture_baseline", "needed": True, "validate_leaf_tests": True, "acceptance": True}


class RequirementsRefreezeTests(contracts.NextJob):
    def frozen(self):
        """A controller job with a knowledge library and a leaf test policy, frozen by its freeze tools."""
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit",
                                        "argv": PASS})
        planned = plan_capabilities(self.root, self.manifest, excluded=[])
        self.manifest["knowledge"] = build_knowledge(planned["manifest"])
        self.owner = self.controller(strategy="controller", controller_policy={"runner_argv": PASS},
                                     check_validation=POLICY)
        self.job, config = self.direct_job(self.owner)
        self.job_dir = Path(config["job_dir"])
        self.marker = self.base / "a-proposed-check-ran"
        for tool in freeze.order(config):
            self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)
        return config

    def authorize(self, config):
        return contract.grant(config, self.revision(), expected_revision="initial")  # job-authorize's records

    def pending(self, config):
        return [step["step"] for step in contract.pending(read_state(config))]

    def test_a_change_of_contract_owes_the_baseline_of_the_contract_in_force_and_nothing_else(self):
        config = self.frozen()
        self.assertEqual(self.pending(config), [])  # the owner's reviewed contract: the freeze froze it
        granted = self.authorize(config)
        requirements = granted["contract"]
        # Before: [write_test_facts, capture_baseline], the facts once for the new requirements.
        self.assertEqual(granted["refreeze"], [CAPTURE])
        self.assertEqual(self.pending(config), ["capture_baseline"])
        # Why the sealed baseline is no longer one a comparison uses: the contract, and no design (none is
        # made after a seal; the reason of a design's stale baseline was given here too).
        self.assertEqual(freeze.stale(read_state(config), ex._read(self.job_dir / "baseline-result.json")),
                         "it was captured under contract initial, and " + requirements + " is in force")
        saved = invoke(config, "save_contract", {"reason": "Every authorized check again"})
        self.assertEqual(saved["refreeze"], [CAPTURE])
        self.assertEqual(self.pending(config), ["capture_baseline"])
        self.assertEqual(controller._contract(read_state(config))["refreeze"],
                         contract.pending(read_state(config)))  # what the controller is shown
        # No freeze step runs again after the first checkpoint: there is none to run for new requirements.
        for tool in ("create_workspace", "design_leaf_tests", "seal_contract"):
            self.assertEqual(invoke(config, tool)["reason"], "The job's contract is already frozen")
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        self.assertEqual(self.pending(config), [])
        state = read_state(config)
        self.assertEqual(ledger.head(state.progress)["requirements_contract"], requirements)
        ex._validate_checkpoint(config)
        # A proper selection of the checks owes a baseline too, a diagnostic one that validates no leaf test.
        ids = [item["id"] for item in saved["obligations"]]
        narrowed = invoke(config, "save_contract", {"reason": "One check", "check_names": ids[:1]})
        self.assertEqual(narrowed["refreeze"], [{**CAPTURE, "validate_leaf_tests": False, "acceptance": False}])
        self.assertEqual(self.pending(config), ["capture_baseline"])

    def test_the_default_step_after_an_authorization_is_the_refreeze_before_any_evidence(self):
        config = self.frozen()
        state = read_state(config)
        # A batch the controller chose before the job was held: its calls after the first are still pending.
        _append(self.job_dir, {"kind": "decision", "session": state.session, "tool": "controller",
                               "caller": controller.CALLER, "status": "ok", "outcome": "applied", "result": {
                                   "round": 1, "outcome": "applied", "calls": [
                                       {"tool": "run_checks", "params": {}, "request_id": None},
                                       {"tool": "check_installation", "params": {}, "request_id": None}]}})
        self.assertEqual(controller.peek(read_state(config)).tool, "run_checks")
        self.assertEqual(advice.step(read_state(config)).tool, "run_agent")  # no candidate yet
        self.authorize(config)
        state = read_state(config)
        default, chosen = advice.step(state), controller.peek(state)  # the fallback, and job-state's next step
        self.assertEqual((default, chosen), (Step("capture_baseline", caller=advice.CALLER),) * 2)
        self.assertNotEqual(invoke(config, "capture_baseline")["outcome"], "blocked")
        self.assertEqual(advice.step(read_state(config)).tool, "run_agent")  # then the advice decides again


class AuthorizedFilesTests(contracts.NextJob):
    """What the checks of an authorization freeze is the verifier's from the authorization's seal on.

    The seal wrote which files of every candidate are the verifier's (rewrite-state.json: protected_files) and
    which test modules a check runs by name (frozen_test_modules), from the checks the job had then, and
    nothing wrote them again. A test module that an appended check runs by name stayed its author's file
    at integration, so every comparison said a frozen input had changed, and it was production source to
    whatever hands the original's source to an author.
    """
    RUN = "from core import read\n\n\ndef test_read():\n    assert read({'a': 0}, 'a', 1) == 0\n"

    def benchmarks(self):
        """A file of pytest tests under a name that says production source, mapped to a capability of its
        own, which no check of the owner's reviewed contract runs (test_rewrite_execution's, without its check)."""
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(FAKE_PYTEST)
        (self.root / "microbenchmarks.py").write_text(self.RUN)
        self.manifest["capabilities"].append({"id": "benchmarks", "label": "Benchmarks", "parent": "app",
                                              "paths": ["microbenchmarks.py"], "depends_on": ["core"],
                                              "description": "Times reading a setting."})
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Benchmarks")
        self.original_head = self.git("rev-parse", "HEAD")
        return self.frozen(check_validation=POLICY)

    def by_name(self, name="benchmarks"):
        """A revision whose appended check runs the test module by its name."""
        return {"reason": "Run the benchmarks", "checks": [{
            "name": name, "capabilities": ["benchmarks"], "compare": "exit", "env": {"PYTHONPATH": "."},
            "argv": [sys.executable, "-B", "bin/pytest", "microbenchmarks.py", "--benchmark-disable"]}]}

    authorize, pending = RequirementsRefreezeTests.authorize, RequirementsRefreezeTests.pending

    def record(self):
        return json.loads((self.job_dir / "rewrite-state.json").read_text())

    def notice(self):
        return json.loads((self.job_dir / "authoring" / rewrite.CONTROL / rewrite.VERIFIER_FILES).read_text())

    def test_a_test_module_an_authorized_check_runs_by_name_is_the_verifiers_from_the_authorization_on(self):
        config = self.benchmarks()
        workspace = invoke(config, "create_implementation_workspace", {"reason": "An alternative"})["workspace_id"]
        other = self.job_dir / workspaces.ROOT / workspace / "authoring" / rewrite.CONTROL / rewrite.VERIFIER_FILES
        own = self.job_dir / "authoring" / rewrite.CONTROL / rewrite.VERIFIER_FILES
        self.assertEqual(other.read_bytes(), own.read_bytes())
        sealed, told = self.record(), self.notice()
        self.assertNotIn("microbenchmarks.py", sealed["protected_files"])  # production source: its author's file
        self.assertNotIn("frozen_test_modules", sealed)
        self.assertNotIn("microbenchmarks.py", told["paths"])
        contract.grant(config, self.by_name(), expected_revision="initial")
        # At once, with the authorization's own seal and before any baseline of the new requirements: what
        # reads the record when it acts (an integration, the lending of the original's source) never finds the
        # module among the files an author writes or reads. Nothing ran for it.
        record = self.record()
        self.assertEqual(record["frozen_test_modules"], ["microbenchmarks.py"])
        self.assertEqual(sorted(set(record["protected_files"]) - set(sealed["protected_files"])),
                         ["bin/pytest", "microbenchmarks.py"])  # the module, and the script the check's command names
        self.assertLessEqual(set(sealed["protected_files"]), set(record["protected_files"]))  # nothing leaves the list
        self.assertEqual({key: record[key] for key in sealed if key != "protected_files"},
                         {key: sealed[key] for key in sealed if key != "protected_files"})
        told = self.notice()
        self.assertEqual(told["frozen_test_modules"], ["microbenchmarks.py"])
        self.assertIn("microbenchmarks.py", told["paths"])
        # What the two files count in every candidate is counted with them (rewrite.verifier_tokens): no author's
        # workspace holds them, so the size target that is left for a workspace is less by that much from now on.
        inventory = json.loads((self.job_dir / "plan.json").read_text())["size_measurement"]["inventory"]
        self.assertNotIn("verifier_tokens", sealed)  # until then the verifier's files counted nothing
        self.assertEqual(record["verifier_tokens"],
                         inventory["microbenchmarks.py"]["tokens"] + inventory["bin/pytest"]["tokens"])
        self.assertEqual(told["size"]["tokens"], record["verifier_tokens"])
        ex._validate_checkpoint(config)  # the record and the notice are sealed as they are now
        self.assertEqual(self.pending(config), ["capture_baseline"])
        self.assertFalse(self.marker.exists())
        # The capture of the new requirements changes nothing in it, and the comparison's rewrite evidence says so.
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        self.assertEqual(self.record(), record)
        # A workspace made before the authorization has the older notice until its next author call, which
        # gives it the job's (written from the record, never copied): its frozen inputs are the job's again.
        self.assertNotEqual(other.read_bytes(), own.read_bytes())
        self.runner.write_text("import sys\nsys.stdin.read()\n")
        self.assertEqual(invoke(config, "run_workspace_agents", {"requests": [{"workspace_id": workspace}]})["outcome"],
                         "done")
        self.assertEqual(other.read_bytes(), own.read_bytes())
        status = invoke(config, "get_workspace_status")["workspaces"]
        self.assertEqual([(item["id"], item["usable"]) for item in status], [(workspace, True)])
        # An author that writes the module all the same does not get its file into the candidate.
        self.runner.write_text(
            "from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
            "(root/'core.py').write_text('def read(config, key, default):\\n    return config.get(key, default)\\n')\n"
            "(root/'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n"
            "(root/'microbenchmarks.py').write_text('def test_read():\\n    assert True\\n')\n")
        self.assertEqual(invoke(config, "run_agent")["outcome"], "completed")
        self.assertEqual(invoke(config, "save_candidate", {"reason": "The first implementation"})["outcome"], "done")
        self.assertEqual((self.job_dir / "worktree/microbenchmarks.py").read_text(), self.RUN)  # the original's
        compared = invoke(config, "compare_behavior")
        state = read_state(config)
        report = ledger.get(self.job_dir, state.history, next(
            item["id"] for item in reversed(ledger.index(state.history)) if item["kind"] == "verification"))
        self.assertEqual(report["rewrite_evidence"]["frozen_test_modules"], ["microbenchmarks.py"])
        self.assertNotIn("verification_inputs_changed", [issue["code"] for issue in report["issues"]], compared)
        self.assertEqual({check["name"]: check["status"] for check in report["checks"]}["benchmarks"], "passed")

    AUTHOR = ("from pathlib import Path\nimport sys\nroot = Path(sys.argv[1]); sys.stdin.read()\n"
              "(root/'core.py').write_text('def read(config, key, default):\\n    return config.get(key, default)\\n')\n"
              "(root/'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n")
    MODULE = "(root/'microbenchmarks.py').write_text('def test_read():\\n    assert True\\n')\n"

    def compared(self, config):
        """A full comparison now: its outcome, its issue codes and the status of the appended check."""
        outcome = invoke(config, "compare_behavior")["outcome"]
        state = read_state(config)
        report = ledger.get(self.job_dir, state.history, next(
            item["id"] for item in reversed(ledger.index(state.history)) if item["kind"] == "verification"))
        return (outcome, [issue["code"] for issue in report["issues"]],
                {check["name"]: check["status"] for check in report["checks"]}.get("benchmarks"))

    def test_a_candidate_saved_before_the_authorization_gets_the_originals_files_when_it_is_saved_again(self):
        # A verifier-owned file stays in place at integration, which keeps it the original's only while the
        # path was the verifier's when the candidate was first integrated. A candidate from before the
        # authorization holds its author's file at the newly frozen path, or nothing: the comparison says that
        # a frozen input changed, and no later save repaired it, because nothing wrote the original's file.
        for wrote in (True, False):
            with self.subTest(the_first_author_wrote_the_module=wrote):
                self.setUp()
                config = self.benchmarks()
                self.runner.write_text(self.AUTHOR + (self.MODULE if wrote else ""))
                self.assertEqual(invoke(config, "run_agent")["outcome"], "completed")
                first = invoke(config, "save_candidate", {"reason": "The first implementation"})
                self.assertEqual(first["outcome"], "done")
                module, script = self.job_dir / "worktree/microbenchmarks.py", self.job_dir / "worktree/bin/pytest"
                self.assertEqual((module.is_file(), script.is_file()), (wrote, False))  # nothing was the verifier's there
                contract.grant(config, self.by_name(), expected_revision="initial")
                self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
                # The candidate as it is: a frozen input changed, which is no evidence, and the mainline stops
                # there for whoever decides (by then the job has its controller and its owner).
                outcome, issues, check = self.compared(config)
                self.assertEqual((outcome, "verification_inputs_changed" in issues), ("unverified", True))
                stop = advice.step(read_state(config))
                self.assertEqual((type(stop).__name__, stop.overridable), ("Stop", True))
                self.assertIn("frozen inputs change", str(stop.error))
                # Saved again (the same author's files, restored as a new candidate), it holds the original's
                # module and the script the check's command names, and the appended check is compared.
                restored = invoke(config, "restore_candidate", {"candidate_id": first["candidate_id"],
                                                                "reason": "Integrate it under the new requirements"})
                self.assertEqual(restored["outcome"], "done", restored)
                self.assertEqual((module.read_text(), script.read_text()), (self.RUN, FAKE_PYTEST))
                number = restored["candidate_id"].rsplit("-", 1)[1]
                integration = json.loads((self.job_dir / "attempts" / number / "rewrite-integration.json").read_text())
                self.assertEqual(integration["restored_verifier_files"], ["bin/pytest", "microbenchmarks.py"])
                outcome, issues, check = self.compared(config)
                self.assertEqual(("verification_inputs_changed" in issues, check), (False, "passed"), (outcome, issues))
                # Nothing is put back a second time, and an author's file there is still left out.
                self.runner.write_text(self.AUTHOR + self.MODULE)
                self.assertEqual(invoke(config, "run_agent", {"role": "repair", "instructions": "Again"})["outcome"],
                                 "completed")
                again = invoke(config, "save_candidate", {"reason": "A repair"})
                self.assertEqual(again["outcome"], "done", again)
                number = again["candidate_id"].rsplit("-", 1)[1]
                integration = json.loads((self.job_dir / "attempts" / number / "rewrite-integration.json").read_text())
                self.assertNotIn("restored_verifier_files", integration)
                self.assertIn("microbenchmarks.py", integration["ignored_generated_files"])
                self.assertEqual(module.read_text(), self.RUN)

    def test_an_authorization_whose_checks_freeze_no_new_file_leaves_the_record_as_the_seal_wrote_it(self):
        (self.root / ".git/info/exclude").write_text("generated/\n")  # every worktree reads it
        config = self.benchmarks()
        # Nothing of what the original's worktree holds beside the sealed tree is the requirements': ignored
        # output with a license notice in it is no file of the verifier's (the rule finds notices by name).
        (self.job_dir / freeze.ORIGINAL / "generated").mkdir()
        (self.job_dir / freeze.ORIGINAL / "generated/LICENSE").write_text("A copy a build left.\n")
        before = (self.job_dir / "rewrite-state.json").read_bytes(), self.notice()
        self.authorize(config)  # a check that names no file of the original
        self.assertEqual(((self.job_dir / "rewrite-state.json").read_bytes(), self.notice()), before)
        ex._validate_checkpoint(config)
        # A second authorization adds to what the first left, and a diagnostic contract takes nothing away.
        self.assertEqual(invoke(config, "capture_baseline")["outcome"], "ready")
        contract.grant(config, self.by_name(), expected_revision=ledger.head(read_state(config).progress)["owner_revision"])
        self.assertEqual(self.record()["frozen_test_modules"], ["microbenchmarks.py"])
        self.assertNotIn("generated/LICENSE", self.record()["protected_files"])
        invoke(config, "save_contract", {"reason": "One check", "check_names": ["check-1"]})
        self.assertEqual(self.record()["frozen_test_modules"], ["microbenchmarks.py"])
        ex._validate_checkpoint(config)

    def test_a_check_that_would_freeze_production_source_as_its_oracle_is_refused_before_anything_is_saved(self):
        # The seal refuses such a check of the owner's reviewed contract; an appended one was never asked, and
        # no candidate could pass it: its frozen input is a file every author writes anew.
        config = self.benchmarks()
        before = (self.job_dir / "rewrite-state.json").read_bytes(), len(read_state(config).history)
        revision = {"reason": "Compare the export's source", "checks": [{
            "name": "export-source", "capabilities": ["extra"], "compare": "output", "inputs": ["extra.py"],
            "argv": [sys.executable, "-B", "-c", "print(open('extra.py').read())"]}]}
        with self.assertRaisesRegex(ValueError, "freeze production implementation as oracle input"):
            contract.grant(config, revision, expected_revision="initial")
        state = read_state(config)
        self.assertEqual(((self.job_dir / "rewrite-state.json").read_bytes(), len(state.history)), before)
        self.assertEqual(ledger.head(state.progress)["contract"], "initial")
        self.assertEqual(self.pending(config), [])
        ex._validate_checkpoint(config)

    def test_a_killed_authorization_leaves_the_record_and_the_notice_as_they_were_sealed(self):
        config = self.benchmarks()
        before = (self.job_dir / "rewrite-state.json").read_bytes(), self.notice()
        with patch.object(contract, "_seal", side_effect=RuntimeError("killed before its seal")), \
                self.assertRaisesRegex(RuntimeError, "killed before its seal"):
            contract.grant(config, self.by_name(), expected_revision="initial")
        self.assertEqual(self.record()["frozen_test_modules"], ["microbenchmarks.py"])  # written, never sealed
        contract.reconcile(self.job_dir)  # what recovery, a resume and every change of contract call first
        self.assertEqual(((self.job_dir / "rewrite-state.json").read_bytes(), self.notice()), before)
        ex._validate_checkpoint(config)


class OriginalInPlaceTests(unittest.TestCase):
    """rewrite._original_in_place: an integration puts the original's file back at a verifier-owned path only
    where that gives the file the baseline observed. It runs in every save of every job."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)
        for name, text in (("module.py", "original module\n"), ("tests/data.txt", "committed\n"),
                           ("tests/test_it.py", "def test_it():\n    pass\n"), ("extra.py", "original extra\n")):
            (self.tree / name).parent.mkdir(exist_ok=True)
            (self.tree / name).write_text(text)
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "--quiet", "-m", "Original")
        # What the baseline observed of each file: as committed, but for the data file, which a preparation of
        # the original had written anew before the baseline was captured.
        observed = {"module.py": "original module\n", "tests/data.txt": "prepared\n",
                    "tests/test_it.py": "def test_it():\n    pass\n", "extra.py": "original extra\n"}
        self.original = {"snapshot": {"git_head": self.git("rev-parse", "HEAD"), "files": {
            name: {"sha256": fingerprint(text.encode()), "kind": "test" if name.startswith("tests/") else "source"}
            for name, text in observed.items()}}}

    def git(self, *arguments):
        return subprocess.check_output(["git", *arguments], cwd=self.tree, stderr=subprocess.PIPE, text=True).strip()

    def restored(self, *protected):
        return rewrite._original_in_place(self.tree, set(protected), self.original)

    def test_a_job_whose_verifier_files_are_the_originals_is_left_alone(self):
        (self.tree / "extra.py").write_text("an author's extra\n")  # no verifier's path: an author's to write
        (self.tree / "new.py").write_text("an author's new file\n")
        before = {path.relative_to(self.tree).as_posix(): path.read_bytes() for path in self.tree.rglob("*")
                  if path.is_file() and ".git" not in path.parts}
        self.assertEqual(self.restored("module.py", "tests/data.txt", "tests/test_it.py", "Makefile"), [])
        self.assertEqual({path.relative_to(self.tree).as_posix(): path.read_bytes() for path in self.tree.rglob("*")
                          if path.is_file() and ".git" not in path.parts}, before)

    def test_the_committed_file_is_put_back_where_it_is_what_the_baseline_observed(self):
        (self.tree / "module.py").write_text("an author's module\n")
        (self.tree / "tests/test_it.py").unlink()
        self.assertEqual(self.restored("module.py", "tests/test_it.py", "tests/data.txt"), ["module.py", "tests/test_it.py"])
        self.assertEqual(((self.tree / "module.py").read_text(), (self.tree / "tests/test_it.py").read_text()),
                         ("original module\n", "def test_it():\n    pass\n"))
        self.assertEqual(self.restored("module.py", "tests/test_it.py", "tests/data.txt"), [])  # nothing a second time

    def test_a_file_a_preparation_wrote_anew_is_never_taken_back_to_the_commit(self):
        # The baseline observed the data file as its preparation left it. A candidate prepared the same way
        # holds that file: it differs from the commit, and putting the committed one back would change a
        # frozen input of a job that never had an authorization.
        (self.tree / "tests/data.txt").write_text("prepared\n")
        self.assertEqual(self.restored("tests/data.txt"), [])
        self.assertEqual((self.tree / "tests/data.txt").read_text(), "prepared\n")
        # Nor where the candidate holds something else: the commit's file is not what was observed either, so
        # nothing here knows the original's, and the comparison says what it finds.
        (self.tree / "tests/data.txt").write_text("something else\n")
        self.assertEqual(self.restored("tests/data.txt"), [])
        self.assertEqual((self.tree / "tests/data.txt").read_text(), "something else\n")

    def test_a_file_whose_bytes_the_originals_attributes_made_is_left_as_the_candidate_holds_it(self):
        # The original's .gitattributes may convert a file when it is checked out (line endings, a filter): the
        # baseline observed the converted bytes, and a candidate's commit holds them as they are once an
        # integration removed the attributes. Git then calls the file changed, and the blob of the original's
        # commit, written without the attributes, would be a changed frozen input in a job that never had an
        # authorization: every comparison after it was unverified, and a resume ended the job.
        (self.tree / ".gitattributes").write_text("*.txt eol=crlf\n")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "add", ".gitattributes")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "--quiet", "-m", "Attributes")
        (self.tree / "tests/data.txt").unlink()
        self.git("checkout", "--", "tests/data.txt")  # as the original's checkout wrote it: with CRLF
        observed = (self.tree / "tests/data.txt").read_bytes()
        self.assertEqual(observed, b"committed\r\n")
        self.original["snapshot"].update(git_head=self.git("rev-parse", "HEAD"))
        self.original["snapshot"]["files"]["tests/data.txt"]["sha256"] = fingerprint(observed)
        # The first candidate: no attributes any more, and its commit holds the bytes of the worktree.
        (self.tree / ".gitattributes").unlink()
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "add", "--all")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "--quiet", "-m", "Candidate")
        self.assertIn("tests/data.txt", self.git("diff", "--name-only", self.original["snapshot"]["git_head"]).split())
        self.assertEqual(self.restored("tests/data.txt", "tests/test_it.py"), [])
        self.assertEqual((self.tree / "tests/data.txt").read_bytes(), observed)

    def test_a_file_git_cannot_put_back_fails_nothing_and_is_not_named(self):
        # Before: a ValueError, which a job's save recorded as its author's rejected output, at every save.
        (self.tree / "module.py").write_text("an author's module\n")
        failed = subprocess.CompletedProcess([], 1, b"", b"a filter failed")
        with patch.object(rewrite, "_git_paths", return_value=failed):
            self.assertEqual(self.restored("module.py"), [])
        with patch.object(rewrite, "run_git", side_effect=subprocess.TimeoutExpired("git", 120)):
            self.assertEqual(self.restored("module.py"), [])
        self.assertEqual((self.tree / "module.py").read_text(), "an author's module\n")
        self.assertEqual(self.restored("module.py"), ["module.py"])

    def test_nothing_is_done_without_a_commit_or_outside_a_checkout_that_has_it(self):
        (self.tree / "module.py").write_text("an author's module\n")
        self.assertEqual(rewrite._original_in_place(self.tree, {"module.py"}, None), [])
        self.assertEqual(rewrite._original_in_place(self.tree, {"module.py"}, {"snapshot": {"git_head": None, "files": {}}}), [])
        unknown = {"snapshot": {**self.original["snapshot"], "git_head": "0" * 40}}
        self.assertEqual(rewrite._original_in_place(self.tree, {"module.py"}, unknown), [])
        self.assertEqual((self.tree / "module.py").read_text(), "an author's module\n")


if __name__ == "__main__":
    unittest.main()
