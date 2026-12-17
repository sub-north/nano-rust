# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone repair uses frozen contracts and real, offline generated candidates."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
import test_auto_repair as automatic_fixture
from nanolize import capability_verification as scoped
from nanolize import standalone_repair as repair
from nanolize import workflow
from nanolize.capabilities import plan_capabilities
from check_scenes import beside_the_tree


class StandaloneRepairTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    two_capabilities = automatic_fixture.AutomaticRepairTests.two_capabilities

    def prepare(self):
        self.two_capabilities()
        plan = plan_capabilities(self.root, self.manifest, retain_percent=50,
                                 mode="rewrite", scope_policy="explicit", scope_preset="all")
        baseline = scoped.capture_capability_baseline(self.root, plan,
                        output=self.base / "frozen.json", allow_execution=True)
        self.baseline = Path(baseline["baseline_path"])
        self.original_baseline = Path(baseline["original_baseline_path"])
        self.frozen = {p: p.read_bytes() for p in [self.baseline, self.original_baseline]}
        (self.root / "core.py").write_text("def read(config, key, default):\n    return config.get(key) or default\n")
        self.failed_code = (self.root / "core.py").read_bytes()
        self.failed_status = self.git("status", "--porcelain")
        self.saved = self.base / "failed.json"
        self.failed = scoped.verify_capability_scope(self.root, self.baseline, allow_execution=True)
        self.saved.write_text(json.dumps(self.failed))

    def writer(self, *, regress_second=False, never_fixed=False, delay=0):
        good = "def read(config, key, default):\n    return config.get(key, default)\n"
        bad = "def read(config, key, default):\n    return config.get(key) or default\n"
        export_good = "def export(value):\n    return str(value)\n"
        export_bad = 'def export(value):\n    return "wrong"\n'
        self.runner.write_text(
            "from pathlib import Path\nimport json,sys,time\n"
            "root,control=map(Path,sys.argv[1:3]); prompt=sys.stdin.read()\n"
            "counter=control/'count'; n=int(counter.read_text())+1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "assert not (root/'tests').exists()\n"
            "assert not (root/'.git/objects/info/alternates').exists()\n"
            "if n==1: assert not (root/'core.py').exists()\n"
            "feedback=json.loads((control/'feedback.json').read_text())\n"
            "assert feedback['failed_obligations']\n"
            "assert 'argv' not in json.dumps(feedback)\n"
            "(control/('feedback-seen-'+str(n)+'.json')).write_text(json.dumps(feedback))\n"
            f"time.sleep({delay!r})\n"
            f"(root/'core.py').write_text({bad!r} if {never_fixed!r} else {good!r})\n"
            f"(root/'extra.py').write_text({export_bad!r} if n==1 and {regress_second!r} else {export_good!r})\n"
        )

    def options(self, **extra):
        return {"runner_argv": [sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"],
                "repair_state_root": self.state, **extra}

    def assert_untouched(self):
        self.assertEqual((self.root / "core.py").read_bytes(), self.failed_code)
        self.assertEqual(self.git("status", "--porcelain"), self.failed_status)
        self.assertEqual(self.git("symbolic-ref", "--short", "HEAD"), "main")
        for path, value in self.frozen.items():
            self.assertEqual(path.read_bytes(), value)
        self.assertEqual(json.loads(self.saved.read_text()), self.failed)

    def test_saved_failure_repairs_and_retests_previously_passing_behavior(self):
        self.prepare()
        self.writer(regress_second=True)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        state = result["repair"]
        self.assertEqual(state["status"], "completed", state)
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(state["completed_repairs"], 2)
        self.assertFalse(state["failed_checks"])
        self.assertNotEqual(state["candidate_path"], str(self.root))
        self.assertEqual({c["name"]: c["status"] for c in result["checks"]},
                         {"core-contract": "passed", "export-contract": "passed"})
        first = json.loads(Path(state["attempt_results"][0]["verification_path"]).read_text())
        self.assertEqual({c["name"]: c["status"] for c in first["checks"]},
                         {"core-contract": "passed", "export-contract": "regressed"})
        report = workflow.create_run_report(state["candidate_path"], state["verification_path"])
        self.assertEqual(report["candidate_source_sha256"], result["candidate_source_sha256"])
        first_candidate = Path(state["attempt_results"][0]["verification_path"]).parent / "worktree"
        self.assertIn('"wrong"', (first_candidate / "extra.py").read_text())
        self.assert_untouched()

    def test_repaired_checks_preserve_owner_pythonpath_environment(self):
        beside_the_tree(self)
        external = self.base / "owner-dependencies"
        external.mkdir()
        (external / "external_helper.py").write_text("VALUE = 1\n")
        test = self.root / "tests/test_core.py"
        test.write_text("from external_helper import VALUE\nassert VALUE == 1\n" + test.read_text())
        self.manifest["checks"][0]["env_allowlist"] = ["PATH", "PYTHONPATH", "PYTHONNOUSERSITE"]
        with patch.dict(os.environ, {"PYTHONPATH": str(external), "PYTHONNOUSERSITE": "0"}):
            self.prepare()
            self.writer()
            result = repair.repair_saved_verification(self.root, self.saved,
                                                     **self.options(max_attempts=1))
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertEqual(result["checks"][0]["status"], "passed")
        self.assertFalse(result["repair"]["failed_checks"])
        self.assert_untouched()

    def test_an_original_with_a_link_that_leads_nowhere_among_its_documents_is_repaired_like_any_other(self):
        # A committed link to a document that is not there is a finding of every snapshot and a file of none.
        # No selection uses it, so the original is frozen; the saved comparison of the candidate could then
        # not be bound to it ("incomplete current source inventory"), and the copy a repair works in lost the
        # link and was no longer the caller's tree. The candidate holds the link as the original has it.
        (self.root / "docs").mkdir()
        os.symlink("../MISSING.md", self.root / "docs" / "ref.md")
        self.prepare()
        self.assertEqual(self.failed["status"], "regressed", self.failed["issues"])
        self.writer()
        result = repair.repair_saved_verification(self.root, self.saved, **self.options(max_attempts=1))
        state = result["repair"]
        self.assertEqual((state["status"], result["status"]), ("completed", "checks_passed"), state)
        self.assertTrue(result["actual_size"]["complete"])
        # The copy the repair starts from holds the link with the text the caller's tree has.
        self.assertEqual(os.readlink(Path(state["state_path"]) / "worktree" / "docs" / "ref.md"), "../MISSING.md")
        self.assert_untouched()

    def test_ignored_frozen_oracle_inputs_are_preserved_only_for_verifier(self):
        (self.root / ".gitignore").write_text("fixtures/\n")
        (self.root / "fixtures").mkdir()
        (self.root / "fixtures/value.txt").write_text("expected")
        test = self.root / "tests/test_core.py"
        test.write_text(test.read_text() + "from pathlib import Path\nassert Path('fixtures/value.txt').read_text()=='expected'\n")
        self.manifest["checks"][0]["inputs"].append("fixtures/value.txt")
        self.prepare()
        self.writer()
        self.runner.write_text(self.runner.read_text() + "assert not (root/'fixtures').exists()\n")
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertEqual(result["checks"][0]["status"], "passed")
        fixture_path = Path(result["repair"]["candidate_path"]) / "fixtures/value.txt"
        self.assertEqual(fixture_path.read_text(), "expected")
        self.assert_untouched()

    def test_standalone_scope_verifier_defaults_to_repair_without_prior_job(self):
        self.prepare()
        self.writer()
        result = repair.verify_and_repair("scope", self.root, self.baseline,
                                         allow_execution=True, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertEqual(result["repair"]["attempts"], 1)
        self.assert_untouched()

    def test_public_report_defaults_to_real_repair_and_updates_candidate_binding(self):
        self.prepare()
        self.writer()
        output = self.base / "repaired-report.json"
        report = workflow.create_run_report(self.root, self.saved, output=output, **self.options())
        self.assertEqual(report["repair"]["status"], "completed", report["repair"])
        self.assertEqual(report["verification"]["checks"][0]["status"], "passed")
        candidate = Path(report["repair"]["candidate_path"])
        self.assertEqual(report["candidate_source_sha256"], workflow._identity(candidate)["candidate_source_sha256"])
        self.assertNotEqual(report["candidate_source_sha256"], self.failed["candidate_source_sha256"])
        self.assertEqual(json.loads(output.read_text())["repair"], report["repair"])
        self.assert_untouched()

    def test_explicit_no_repair_never_invokes_author(self):
        self.prepare()
        with patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
            result = repair.repair_saved_verification(self.root, self.saved,
                                                     auto_repair=False, **self.options())
        self.assertEqual(result["repair"]["status"], "disabled")
        self.assertEqual(result["repair"]["candidate_path"], str(self.root))
        self.assertFalse(self.state.exists())
        self.assert_untouched()

    def test_unknown_only_and_timeout_near_the_original_do_not_invoke_author(self):
        self.prepare()
        for status in ["not_run", "timed_out"]:
            report = copy.deepcopy(self.failed)
            report["checks"][0]["current"] = {"status": status, "exit_code": None}
            # A timeout repairs only when the original met the limit in under half of it.
            report["checks"][0]["baseline"]["duration_seconds"] = 30
            with patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
                result = repair._repair_report(self.root, report, allow_execution=True, **self.options())
            self.assertEqual(result["repair"]["status"], "not_needed")
            self.assertEqual(result["repair"]["attempts"], 0)
        self.assertFalse(self.state.exists())

    def test_missing_frozen_baseline_is_blocked_without_losing_saved_failure(self):
        self.prepare()
        self.baseline.unlink()
        with patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
            result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["reason"], "missing_frozen_capability_baseline")
        self.assertEqual(result["repair"]["status"], "blocked")
        self.assertEqual(result["checks"], self.failed["checks"])
        self.assertFalse(self.state.exists())

    def test_non_git_candidate_is_blocked_before_creating_repair_state(self):
        import shutil
        shutil.rmtree(self.root / ".git")
        plan = plan_capabilities(self.root, self.manifest, retain_percent=50, excluded=["extra"],
                                 mode="rewrite", scope_policy="explicit", scope_preset="all")
        baseline = scoped.capture_capability_baseline(self.root, plan,
                        output=self.base / "frozen.json", allow_execution=True)
        (self.root / "core.py").write_text("def read(config,key,default):\n    return None\n")
        with patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
            result = repair.verify_and_repair("scope", self.root, baseline["baseline_path"],
                                             allow_execution=True, **self.options())
        self.assertEqual(result["repair"]["reason"], "missing_git_candidate")
        self.assertEqual(result["repair"]["status"], "blocked")
        self.assertFalse(self.state.exists())

    def test_mutated_baseline_and_stale_candidate_refused_before_runner(self):
        self.prepare()
        original = self.baseline.read_text()
        self.baseline.write_text(original.replace('"name": "Tiny application"', '"name": "Changed application"'))
        with patch("nanolize.execution._run_runner", side_effect=AssertionError("must not run")):
            with self.assertRaisesRegex(ValueError, "integrity"):
                repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.baseline.write_text(original)
        (self.root / "core.py").write_text("def read(*args):\n    return None\n")
        with self.assertRaisesRegex(ValueError, "changed candidate"):
            repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertFalse(self.state.exists())

    def test_attempt_limit_stops_real_failures_without_changing_scope(self):
        self.prepare()
        self.writer(never_fixed=True)
        result = repair.repair_saved_verification(self.root, self.saved,
                                                 **self.options(max_attempts=2))
        self.assertEqual(result["repair"]["status"], "exhausted", result["repair"])
        self.assertEqual(result["repair"]["reason"], "attempt_limit")
        self.assertEqual(result["repair"]["attempts"], 2)
        self.assertEqual(result["plan"], self.failed["plan"])
        self.assert_untouched()

    def test_repair_without_fewer_failures_stops_and_returns_the_best_candidate(self):
        # Before: standalone repair had no stall stop and kept calling the author until a limit,
        # then returned the last candidate rather than the one with the fewest failures.
        self.prepare()
        self.writer(never_fixed=True)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual((result["repair"]["status"], result["repair"]["reason"]), ("exhausted", "repair_stalled"))
        self.assertEqual((result["repair"]["attempts"], result["repair"]["best_attempt"]), (3, 0))
        self.assertEqual(result["repair"]["candidate_path"], str(self.root))  # No attempt had fewer failures.
        self.assertEqual(result["candidate_git_head"], self.failed["candidate_git_head"])
        self.assert_untouched()

    def test_runner_deadline_keeps_failed_candidate_binding(self):
        self.prepare()
        self.writer(delay=1)
        result = repair.repair_saved_verification(self.root, self.saved,
                                                 **self.options(runner_timeout=0.05))
        self.assertEqual(result["repair"]["status"], "blocked", result["repair"])
        self.assertEqual(result["repair"]["reason"], "runner_timed_out")
        self.assertEqual(result["repair"]["candidate_path"], str(self.root))
        self.assertEqual(result["repair"]["verification_path"], str(self.saved))
        self.assert_untouched()

    def test_a_failing_runner_exit_status_does_not_discard_its_repair(self):
        # Before: any non-zero exit blocked repair, even after the runner wrote correct code.
        self.prepare()
        self.writer()
        with open(self.runner, "a") as stream:
            stream.write("sys.exit(1)\n")
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        state = result["repair"]
        self.assertEqual((state["status"], state["reason"], state["attempts"]),
                         ("completed", "no_executed_failures", 1), state)
        self.assertEqual(state["attempt_results"][0]["warnings"], {"runner_exit_code": 1})
        self.assertEqual({check["name"]: check["status"] for check in result["checks"]},
                         {"core-contract": "passed", "export-contract": "passed"})
        self.assert_untouched()

    def test_bundle_output_contains_the_final_repair_diagnosis(self):
        failed = {"operation": "capability_verification", "status": "regressed",
            "plan": {"mode": "rewrite", "selection": {"kept": ["core"]},
                "manifest": {"checks": [{"name": "core", "capabilities": ["core"]}]}},
            "checks": [{"name": "core", "status": "regressed",
                "baseline": {"status": "passed", "exit_code": 0},
                "current": {"status": "failed", "exit_code": 1}}]}
        output = self.base / "bundle-result.json"
        with patch("nanolize.verification_bundle.verify_verification_bundle", return_value=failed):
            result = repair.verify_and_repair("bundle", self.root, "bundle.json",
                expected_sha256="0" * 64, allow_execution=True, output=output)
        self.assertEqual(result["repair"]["reason"], "missing_frozen_capability_baseline")
        self.assertEqual(json.loads(output.read_text())["repair"], result["repair"])

    def test_module_bundle_cli_uses_default_repair_and_explicit_opt_out(self):
        from nanolize.verification_bundle import main
        passed = {"status": "checks_passed", "budget_status": "met",
                  "obligation_ledger": {"summary": {"complete": True}}}
        for arguments, enabled in [([], True), (["--no-repair"], False)]:
            with patch.object(repair, "verify_and_repair", return_value=passed) as call:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(["verify", str(self.root), "bundle.json", "--sha256", "0" * 64,
                                 "--allow-execution", *arguments])
            self.assertEqual(code, 0)
            self.assertEqual(call.call_args.kwargs["auto_repair"], enabled)

    def test_plain_verification_has_explicit_missing_semantic_contract(self):
        failed = {"operation": "verification", "status": "failed", "checks": [
            {"name": "plain", "compare": "exit", "status": "regressed",
             "baseline": {"status": "passed", "exit_code": 0},
             "current": {"status": "failed", "exit_code": 1}}]}
        result = repair._repair_report(self.root, failed, allow_execution=True)
        self.assertEqual(result["repair"]["status"], "blocked")
        self.assertEqual(result["repair"]["reason"], "missing_semantic_contract")
        failed["checks"][0].update(status="passed", current={"status": "passed", "exit_code": 0})
        result = repair._repair_report(self.root, failed, allow_execution=True)
        self.assertEqual(result["repair"]["status"], "not_needed")

    def test_later_verifier_deadline_preserves_last_bound_candidate(self):
        self.prepare()
        self.writer(regress_second=True)
        action = repair._bounded_action
        calls = []
        def bounded(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise TimeoutError("total deadline")
            return action(*args, **kwargs)
        with patch.object(repair, "_bounded_action", side_effect=bounded):
            result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        state = result["repair"]
        self.assertEqual(state["status"], "exhausted")
        self.assertEqual(state["reason"], "job_time_budget")
        self.assertEqual(state["attempts"], 2)
        self.assertEqual(state["completed_repairs"], 1)
        workflow.bound_identity(Path(state["candidate_path"]), result, require_inputs=True)
        self.assertIn('"wrong"', (Path(state["candidate_path"]) / "extra.py").read_text())
        self.assert_untouched()

    def test_verifier_cannot_replace_frozen_inputs(self):
        self.prepare()
        self.writer()
        self.runner.write_text(self.runner.read_text() +
            "(root/'tests').mkdir(); (root/'tests/test_core.py').write_text('pass')\n")
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["status"], "blocked", result["repair"])
        self.assertEqual(result["repair"]["completed_repairs"], 0)
        self.assertIn("verifier-owned", result["repair"]["detail"])
        self.assert_untouched()

    def test_generated_mapping_is_bound_to_new_candidate(self):
        self.prepare()
        self.writer()
        self.runner.write_text(self.runner.read_text() +
            "(root/'nanolize-report-mapping.json').write_text(json.dumps({'schema_version':1,'capabilities':{'core':['core.py'],'extra':['extra.py']}}))\n")
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertEqual(result["repair"]["mapping_status"], "provided")
        self.assertEqual(result["repair_mapping"]["capabilities"]["core"], ["core.py"])
        self.assertTrue(Path(result["repair"]["mapping_path"]).is_file())
        self.assert_untouched()

    def test_installation_is_refreshed_for_repaired_candidate(self):
        self.prepare()
        self.writer()
        previous = self.base / "installation.json"
        checks = [{"name": "isolated-smoke", "argv": ["{python}", "-B", "-c",
            "import sys;sys.path.insert(0,'{repo}');from core import read;assert read({'x':0},'x',9)==0"]}]
        old = workflow.check_installation(self.root, checks, output=previous, allow_execution=True)
        self.assertEqual(old["status"], "failed")
        old_bytes = previous.read_bytes()
        result = repair.repair_saved_verification(self.root, self.saved,
            installation_path=previous, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        current = result["repair_installation"]
        self.assertEqual(current["status"], "passed", current)
        self.assertEqual(current["candidate_source_sha256"], result["candidate_source_sha256"])
        self.assertNotEqual(old["candidate_source_sha256"], current["candidate_source_sha256"])
        self.assertNotEqual(result["repair"]["installation_path"], str(previous))
        self.assertEqual(previous.read_bytes(), old_bytes)
        self.assert_untouched()

    def repaired_with_weights(self):
        """A repair of the fixture whose manifest declares an asset directory under the temporary directory and
        whose one installation step reads a file of it: (the repair's result, the directory)."""
        weights = Path(os.path.realpath(self.base)) / "weights"
        weights.mkdir()
        (weights / "model.bin").write_text("weights")
        self.manifest["asset_directories"] = [str(weights)]
        self.prepare()
        self.writer()
        steps = [{"name": "reads-weights", "argv": ["{python}", "-B", "-c", "import pathlib; assert pathlib.Path("
                  f"{str(weights / 'model.bin')!r}).read_text() == 'weights'"]}]
        result = repair.repair_saved_verification(self.root, self.saved, installation_checks=steps, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        return result, weights

    def test_an_installation_step_of_a_repair_carries_the_directories_the_manifest_declares(self):
        # Before: the repair asked for the installation of a repaired candidate without the plan's manifest, so
        # its steps ran without the asset and cache directories that the same steps have in a job and in a trial.
        # On any machine: what the repair's own action hands to what runs a step. The request the repair wrote is
        # answered once more here, where the step can be seen as it is started.
        result, weights = self.repaired_with_weights()
        request = Path(result["repair"]["installation_path"]).with_name("installation-request.json")
        again = self.base / "again-request.json"
        again.write_text(json.dumps({**json.loads(request.read_text()), "output": str(self.base / "again.json")}))
        started, run = [], workflow.checks_api._run_check
        with patch.object(workflow.checks_api, "_run_check", lambda scratch, check: started.append(check) or run(scratch, check)):
            repair._action_worker(again)
        self.assertEqual([check.get("assets") for check in started if check["name"] == "reads-weights"], [[str(weights)]])
        self.assert_untouched()

    def test_an_installation_step_of_a_repair_reads_a_declared_asset_directory_in_the_sandbox(self):
        # What the directories are for, where a sandbox program is usable: a sandbox replaces the temporary
        # directory, so the step reads the weights only where it carries the directory the manifest declares.
        # Before: the installation of the repaired candidate failed for it.
        from nanolize import check_sandbox
        if check_sandbox.program() is None:
            self.skipTest("no sandbox program on this machine: a step reads a directory under the temporary directory as it lies")
        result, _ = self.repaired_with_weights()
        self.assertEqual(result["repair_installation"]["status"], "passed", result["repair_installation"]["results"])
        self.assert_untouched()

    def test_without_a_sandbox_program_a_step_of_a_repair_with_a_declared_cache_directory_says_why_it_is_not_started(self):
        # Where no sandbox program can put a directory of a check's side in a declared cache directory's place,
        # a check that carries one is not started (check_sandbox): the rule of every check of a job, which the
        # steps of a repair's installation follow since they carry the manifest's directories. What the repair's
        # own action then returns is a report that can be read: it failed, the step was not started and says
        # why, the steps after it did not run. Before: the steps carried no directory, ran, and wrote the cache
        # directory itself, which the original's side and every candidate's read.
        beside_the_tree(self)  # the checks of this test run without a sandbox program
        kernels = Path(os.path.realpath(self.base)) / "kernels"
        kernels.mkdir()
        steps = [{"name": "builds", "argv": ["{python}", "-c", f"open({str(kernels / 'built.bin')!r}, 'w').close()"]},
                 {"name": "after", "argv": ["{python}", "-c", "pass"]}]
        request = self.base / "installation-request.json"
        request.write_text(json.dumps({"action": "installation", "output": str(self.base / "installation.json"),
                                       "path": str(self.root), "checks": steps, "python": None,
                                       "manifest": {"cache_directories": [str(kernels)]}}))
        repair._action_worker(request)
        report = json.loads((self.base / "installation.json").read_text())
        self.assertEqual((report["status"], [(row["name"], row["status"], row.get("reason")) for row in report["results"]]),
                         ("failed", [("builds", "execution_failed", None), ("after", "not_run", "previous_installation_step_failed")]))
        self.assertIn("it is not started with a cache both sides would write", report["results"][0]["error"])
        self.assertEqual(list(kernels.iterdir()), [])


    def rejecting_writer(self, rejected_calls):
        """A runner whose first ``rejected_calls`` outputs include an unmeasured vendor/ file."""
        good = "def read(config, key, default):\n    return config.get(key, default)\n"
        export = "def export(value):\n    return str(value)\n"
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root,control=map(Path,sys.argv[1:3]); sys.stdin.read()\n"
            "counter=control/'count'; n=int(counter.read_text())+1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "(control/('feedback-seen-'+str(n)+'.json')).write_text((control/'feedback.json').read_text())\n"
            "(control/('vendor-seen-'+str(n))).write_text(str((root/'vendor').exists()))\n"
            f"(root/'core.py').write_text({good!r})\n"
            f"(root/'extra.py').write_text({export!r})\n"
            f"if n <= {rejected_calls}:\n"
            "    (root/'vendor').mkdir(exist_ok=True); (root/'vendor/helper.py').write_text('X = 1\\n')\n")

    def test_rejected_output_is_fed_back_and_retried(self):
        self.prepare()
        self.rejecting_writer(1)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options(max_attempts=3))
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        self.assertEqual(result["repair"]["attempts"], 2)
        self.assertEqual(result["repair"]["attempt_results"][0],
                         {"attempt": 1, "rejected_output": "integration_rejected", "categories": ["unmeasured"]})
        state = Path(result["repair"]["state_path"])
        rejection = json.loads((state / "attempts/1/rejection.json").read_text())
        self.assertEqual(rejection["categories"], {"unmeasured": ["vendor/helper.py"]})
        control = state / "authoring" / ".nanolize-rewrite"
        seen = json.loads((control / "feedback-seen-2.json").read_text())
        self.assertEqual(seen["rejected_output"]["categories"], {"unmeasured": ["vendor/helper.py"]})
        self.assertIn("vendor/helper.py", seen["rejected_output"]["message"])
        # The rejected drafts were moved aside before the next call.
        self.assertEqual((control / "vendor-seen-2").read_text(), "False")
        self.assertTrue((state / "attempts/1/rejected-output/vendor/helper.py").is_file())
        self.assert_untouched()

    def test_rejected_output_counts_against_the_attempt_limit(self):
        self.prepare()
        self.rejecting_writer(5)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options(max_attempts=2))
        self.assertEqual((result["repair"]["status"], result["repair"]["reason"]), ("exhausted", "attempt_limit"))
        self.assertEqual(result["repair"]["attempts"], 2)
        self.assertEqual(result["repair"]["completed_repairs"], 0)
        self.assert_untouched()

    def test_original_files_in_unmeasured_directories_stay_in_repaired_candidates(self):
        (self.root / "vendor").mkdir()
        (self.root / "vendor/helper.py").write_text("ORIGINAL = True\n")
        self.prepare()  # Commits the vendored file with the fixture.
        self.writer()
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        candidate = Path(result["repair"]["candidate_path"])
        self.assertEqual((candidate / "vendor/helper.py").read_text(), "ORIGINAL = True\n")
        self.assert_untouched()

    def test_a_candidates_own_change_to_a_verifier_owned_file_stays_in_the_repaired_candidate(self):
        # A job's integration puts the original's file back at a verifier-owned path where its candidate does
        # not hold it (rewrite._original_in_place). A repair outside a job works on its owner's own tree, whose
        # verifier-owned files the owner may have changed: nothing of it is taken back to the original's commit.
        (self.root / ".gitignore").write_text("*.log\n")
        self.two_capabilities()  # commits the ignore rules with the fixture
        plan = plan_capabilities(self.root, self.manifest, retain_percent=50,
                                 mode="rewrite", scope_policy="explicit", scope_preset="all")
        baseline = scoped.capture_capability_baseline(self.root, plan, output=self.base / "frozen.json",
                                                      allow_execution=True)
        (self.root / "core.py").write_text("def read(config, key, default):\n    return config.get(key) or default\n")
        (self.root / ".gitignore").write_text("*.log\nbuild/\n")
        self.saved = self.base / "failed.json"
        self.saved.write_text(json.dumps(scoped.verify_capability_scope(self.root, Path(baseline["baseline_path"]),
                                                                        allow_execution=True)))
        self.writer()
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual(result["repair"]["status"], "completed", result["repair"])
        candidate = Path(result["repair"]["candidate_path"])
        self.assertEqual((candidate / ".gitignore").read_text(), "*.log\nbuild/\n")

    def test_a_repair_keeps_the_lists_the_restored_configuration_names_and_reports_what_else_it_names(self):
        # The tox settings of setup.cfg are the verifier's in a repaired candidate too. The requirement list they
        # name stays; the data file they name is the author's to write, and the report and the next feedback say
        # that the candidate does not hold it.
        (self.root / "setup.cfg").write_text("[metadata]\nname = fixture\n\n[testenv:bench]\ndeps = -rbench/requirements.txt\n"
                                             "commands = python -m pyperf timeit -s 'import core' bench/cases.json\n")
        (self.root / "bench").mkdir()
        (self.root / "bench/requirements.txt").write_text("pyperf\n")
        (self.root / "bench/cases.json").write_text("[1]\n")
        self.prepare()  # Commits them with the fixture.
        self.writer(regress_second=True)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        state = result["repair"]
        self.assertEqual((state["status"], state["attempts"]), ("completed", 2), state)
        candidate = Path(state["candidate_path"])
        self.assertEqual((candidate / "bench/requirements.txt").read_text(), "pyperf\n")
        self.assertFalse((candidate / "bench/cases.json").exists())
        missing = {"setup.cfg": ["bench/cases.json"]}
        self.assertEqual(state["unresolved_configuration_references"], missing)
        control = Path(state["state_path"]) / "authoring/.nanolize-rewrite"
        self.assertNotIn("unresolved_configuration_references", json.loads((control / "feedback-seen-1.json").read_text()))
        seen = json.loads((control / "feedback-seen-2.json").read_text())["unresolved_configuration_references"]
        self.assertEqual(seen["files"], missing)
        self.assert_untouched()

    def test_repeated_rejections_stop_an_unbounded_repair(self):
        self.prepare()
        self.rejecting_writer(5)
        result = repair.repair_saved_verification(self.root, self.saved, **self.options())
        self.assertEqual((result["repair"]["status"], result["repair"]["reason"]),
                         ("blocked", "runner_output_rejected"))
        self.assertEqual(result["repair"]["attempts"], 3)
        self.assertIn("vendor/helper.py", result["repair"]["detail"])
        self.assert_untouched()


if __name__ == "__main__":
    unittest.main()
