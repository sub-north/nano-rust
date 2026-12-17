# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline Git jobs with real isolated installation environments and recovery."""

import hashlib
import json
import subprocess
import sys
import unittest

import test_execution as fixture
from nanolize import execution


class ExecutionInstallationTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    cancel = fixture.ExecutionTests.cancel
    private = fixture.ExecutionTests.private
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged
    await_file = fixture.ExecutionTests.await_file
    await_job_exit = fixture.ExecutionTests.await_job_exit

    def installation_checks(self):
        return [
            {"name": "install-local-module", "argv": ["{python}", "-I", "-c",
             "import shutil,sysconfig; from pathlib import Path; "
             "shutil.copy2(Path('{repo}')/'core.py', Path(sysconfig.get_path('purelib'))/'core.py')"]},
            {"name": "exercise-installed-module", "argv": ["{python}", "-I", "-c",
             "import core,json,sys; from pathlib import Path; "
             "assert Path(core.__file__).is_relative_to(Path(sys.prefix)); "
             "assert core.read({'x':False},'x',9) is False; "
             "assert core.read({},'x',9)==9; print(json.dumps({'prefix':sys.prefix}))"],
             "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["{environment}"]}},
        ]

    def remote(self):
        path = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(path)], check=True)
        self.git("remote", "add", "authorized", str(path))
        return path

    def assert_not_published(self, remote):
        self.assertEqual(subprocess.check_output(
            ["git", "--git-dir", str(remote), "for-each-ref"], text=True), "")

    def installation(self, job, attempt=1):
        return json.loads(self.private(job, f"attempts/{attempt}/installation.json").read_text())

    def test_installation_is_owner_only_explicit_fresh_python_configuration(self):
        for checks in ({}, False, "pip install .", [{"name": "wrong", "argv": [sys.executable, "-c", "pass"]}]):
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                self.controller(installation_checks=checks)
        for interpreter in (False, "", "python\x00bad"):
            with self.subTest(interpreter=interpreter), self.assertRaises(ValueError):
                self.controller(installation_python=interpreter)
        controller = self.controller(installation_checks=self.installation_checks())
        decision = {**self.selection(controller), "installation_checks": self.installation_checks()}
        with self.assertRaises(ValueError):
            controller.submit(decision, "public-cannot-authorize-install")
        self.assertFalse(self.state.exists())

    def test_unconfigured_installation_is_explicit_and_blocks_success(self):
        controller = self.controller()
        job = self.wait(controller, controller.submit(self.selection(controller), "unconfigured"))
        self.assertEqual(job["status"], "completed_with_gaps", job)
        self.assertEqual(job["result"]["installation"], {
            "status": "not_configured", "checks_passed": 0, "checks_total": 0,
            "environment_metadata_complete": False,
        })
        self.assertEqual(self.installation(job)["status"], "not_configured")
        # Pre-existing owner configurations omit both installation options.
        config = json.loads(self.private(job, "config.json").read_text())
        for key in ("installation_checks", "installation_python"):
            config.pop(key)
        self.assertEqual(execution._load_installation(config, 1)["status"], "not_configured")

    def test_strict_behavior_readiness_blocks_job_before_baseline_or_runner(self):
        self.manifest["checks"][0].pop("compare")
        controller = self.controller()  # the behavior audit is always on
        with self.assertRaisesRegex(ValueError, "behavior_output_contract_missing"):
            controller.submit(self.selection(controller), "strict-behavior")
        self.assertFalse(list((self.state / "jobs").glob("*/config.json")))
        self.assertEqual(self.git("branch", "--list", "codex/nanolize-*"), "")

    def test_strict_failed_behavior_baseline_never_starts_runner_or_publishes(self):
        self.manifest["checks"][0]["compare"] = "output"
        self.manifest["checks"][0]["argv"][-1] += "; raise SystemExit(7)"
        remote = self.remote()
        controller = self.controller(publish_remote="authorized")
        job = self.wait(controller, controller.submit(self.selection(controller), "failed-behavior-baseline"))
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("Behavior baseline did not pass", json.loads(self.private(job, "failure.json").read_text())["message"])
        self.assertFalse(self.private(job, "runner-entered").exists())
        # The job stops at freeze: the baseline is never recaptured, so no checkpoint
        # is written and no resume is offered.
        self.assertFalse(execution._has_checkpoint(self.private(job, ".")))
        self.assertFalse(job["resume_available"], job)
        baseline = self.private(job, "baseline.json").read_bytes()
        self.await_job_exit(controller, job)
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        with self.assertRaises(execution.ResumeUnavailable):
            loaded.resume(job["job_id"])
        self.assertEqual(self.private(job, "baseline.json").read_bytes(), baseline)
        self.assert_not_published(remote)
        self.assert_original_unchanged()

    def test_success_is_bound_to_candidate_and_public_output_contains_only_summary(self):
        controller = self.controller(installation_checks=self.installation_checks(), installation_python=sys.executable)
        job = self.wait(controller, controller.submit(self.selection(controller), "installed"))
        self.assertEqual(job["status"], "succeeded", job)
        installation = self.installation(job)
        self.assertEqual(installation["status"], "passed")
        self.assertEqual(installation["git_head"], self.git("rev-parse", job["branch"]))
        self.assertTrue(installation["isolation"]["new_venv"])
        self.assertFalse(installation["isolation"]["system_site_packages"])
        self.assertEqual(job["result"]["installation"]["checks_passed"], 2)
        self.assertEqual(job["result"]["installation"]["checks_total"], 2)
        for private in (str(self.base), "argv", "install-local-module", "candidate_sha256"):
            self.assertNotIn(private, json.dumps(job))
        html = self.private(job, "result.html").read_text()
        self.assertIn('"installation_evidence"', html)
        self.assertNotIn("install-local-module", html)
        self.assert_original_unchanged()

    def test_build_output_stays_out_of_a_candidate_without_gitignore(self):
        # setuptools writes build/ and *.egg-info into the source it builds. Written into
        # the candidate (which has no .gitignore here), it used to fail every installation.
        build = {"name": "in-tree-build", "argv": ["{python}", "-I", "-c",
            "from pathlib import Path; import subprocess; root=Path('{repo}'); "
            "subprocess.run(['git','-C',str(root),'rev-parse','--verify','HEAD'],check=True,capture_output=True); "
            "[((root/n).parent.mkdir(parents=True,exist_ok=True), (root/n).write_text('generated')) "
            "for n in ('build/lib/core.py','core.egg-info/PKG-INFO')]"]}
        controller = self.controller(installation_checks=[build] + self.installation_checks())
        job = self.wait(controller, controller.submit(self.selection(controller), "in-tree-build"))
        self.assertEqual(job["status"], "succeeded", job)
        self.assertEqual(self.installation(job)["installation_copy"]["git_metadata"], True)
        for name in ("build", "core.egg-info"):
            self.assertFalse((self.private(job, "worktree") / name).exists(), name)
        self.assertNotIn("build/lib/core.py", self.git("ls-tree", "-r", "--name-only", job["branch"]))
        self.assert_original_unchanged()

    def test_installation_failure_prevents_publication_and_preserves_feedback(self):
        remote = self.remote()
        checks = [{"name": "broken-install", "argv": ["{python}", "-c", "raise SystemExit(7)"]}]
        controller = self.controller(installation_checks=checks, publish_remote="authorized")
        job = self.wait(controller, controller.submit(self.selection(controller), "failed-install"))
        self.assertEqual(job["status"], "failed", job)
        self.assertEqual(job["result"]["verification_status"], "checks_passed")
        self.assertEqual(job["result"]["installation"]["status"], "failed")
        self.assertEqual(self.installation(job)["results"][0]["exit_code"], 7)
        feedback = json.loads(self.private(job, "attempts/1/feedback.json").read_text())
        self.assertEqual(feedback["installation"]["status"], "failed")
        self.assert_not_published(remote)
        self.assert_original_unchanged()

    def test_checkout_import_cannot_substitute_for_installed_package_provenance(self):
        remote = self.remote()
        checks = [{"name": "forbidden-checkout-fallback", "argv": ["{python}", "-I", "-c",
            "import sys; sys.path.insert(0, '{repo}'); import core; "
            "assert core.read({'x':False},'x',9) is False"],
            "runtime": {"python": True, "modules": ["core"], "allowed_roots": ["{environment}"]}}]
        controller = self.controller(installation_checks=checks, publish_remote="authorized")
        job = self.wait(controller, controller.submit(self.selection(controller), "wrong-install-origin"))
        self.assertEqual(job["status"], "failed", job)
        self.assertEqual(job["result"]["installation"]["status"], "failed")
        self.assertEqual(self.installation(job)["results"][0]["status"], "runtime_violation")
        self.assert_not_published(remote)
        self.assert_original_unchanged()

    def test_installation_cannot_rewrite_failed_candidate_delivery_gate_as_passing(self):
        remote = self.remote()
        candidate = [{"name": "failed-delivery", "argv": [sys.executable, "-c", "raise SystemExit(7)"]}]
        # As the account ("sandbox": "none"): a check's sandbox keeps the job's state out of reach, and this
        # is what holds behind it, where there is no sandbox.
        checks = [{"name": "forge-delivery-pass", "sandbox": "none", "argv": ["{python}", "-I", "-c",
            "from pathlib import Path; import json; "
            "(next(Path(" + repr(str(self.state)) + ").glob('jobs/*/candidate-checks.json')))"
            ".write_text(json.dumps({'results':[], 'all_passed':True}))"]}]
        controller = self.controller(candidate_checks=candidate, installation_checks=checks, publish_remote="authorized")
        job = self.wait(controller, controller.submit(self.selection(controller), "forged-delivery-gate"))
        self.assertEqual(job["status"], "failed", job)
        self.assertIn("Frozen evidence", json.loads(self.private(job, "failure.json").read_text())["message"])
        self.assertEqual(self.installation(job)["status"], "passed", "A passing installation cannot replace failed delivery checks")
        self.assert_not_published(remote)
        self.assert_original_unchanged()

    def repair_job(self):
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root,job=map(Path,sys.argv[1:3]); sys.stdin.read()\n"
            "counter=job/'count'; n=int(counter.read_text())+1 if counter.exists() else 1; counter.write_text(str(n))\n"
            "body='def read(config, key, default):\\n    return config.get(key, default)\\n'\n"
            "(root/'core.py').write_text(body+('# install-ready\\n' if n>1 else ''))\n"
            "(root/'extra.py').unlink(missing_ok=True)\n"
        )
        checks = [{"name": "candidate-installability", "argv": ["{python}", "-I", "-c",
            "from pathlib import Path; import sys; print(sys.prefix, flush=True); "
            "assert 'install-ready' in (Path('{repo}')/'core.py').read_text()"]}]
        controller = self.controller(installation_checks=checks, max_attempts=2)
        job = self.wait(controller, controller.submit(self.selection(controller), "repair-install"))
        self.assertEqual(job["status"], "succeeded", job)
        return controller, job

    def test_failed_installation_repairs_against_same_baseline_in_a_new_environment(self):
        controller, job = self.repair_job()
        first, second = self.installation(job, 1), self.installation(job, 2)
        self.assertEqual((first["status"], second["status"]), ("failed", "passed"))
        self.assertNotEqual(first["git_head"], second["git_head"])
        self.assertNotEqual(first["results"][0]["stdout"], second["results"][0]["stdout"])
        self.assertEqual(job["result"]["attempts"], 2)
        checkpoints = [json.loads(p.read_text()) for p in self.private(job, "checkpoints").glob("*.json")]
        frozen = [p for p in checkpoints if p["phase"] == "frozen"]
        self.assertEqual(sorted(checkpoint["attempt"] for checkpoint in frozen), [0, 1])
        self.assertTrue(all(p["frozen_hashes"] == frozen[0]["frozen_hashes"] for p in checkpoints))
        self.assert_original_unchanged()

    def test_installation_mutation_of_source_resources_head_or_frozen_records_blocks_publish(self):
        # One independent repository/job per case, without running target code
        # beyond the explicitly authorized fixture commands.
        for mutation in ("source", "resource", "head", "baseline", "candidate"):
            with self.subTest(mutation=mutation):
                if mutation != "source":
                    self.setUp()
                (self.root / "payload.json").write_text('{"value":1}\n')
                self.git("add", "payload.json"); self.git("commit", "-qm", "Runtime resource")
                self.original_head = self.git("rev-parse", "HEAD")
                # The rewrite keeps the resource, so the candidate and its build copy hold it.
                self.runner.write_text(self.runner.read_text() + "(root/'payload.json').write_text('{\"value\":1}\\n')\n")
                remote = self.remote()
                code = {
                    "source": "(root/'core.py').write_text('value=1\\n')",
                    "resource": "(root/'payload.json').write_text('{}\\n')",
                    "head": "subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.test','commit','--allow-empty','-qm','Forbidden head change'],cwd=root,check=True)",
                    "baseline": "(job/'baseline.json').write_text('{}\\n')",
                    "candidate": "(job/'worktree'/'core.py').write_text('value=1\\n')",
                }[mutation]
                # {repo} is the private build copy; the job directory is reached by its path, which only
                # a check that runs as the account can do ("sandbox": "none").
                checks = [{"name": "mutating-install", "sandbox": "none", "argv": ["{python}", "-I", "-c",
                    "from pathlib import Path; import subprocess; root=Path('{repo}'); "
                    "job=next(Path(" + repr(str(self.state)) + ").glob('jobs/*/worktree')).parent; " + code]}]
                controller = self.controller(installation_checks=checks, publish_remote="authorized", max_attempts=2)
                job = self.wait(controller, controller.submit(self.selection(controller), "mutates-" + mutation))
                self.assertEqual(job["status"], "failed", job)
                error = json.loads(self.private(job, "failure.json").read_text())["message"]
                self.assertIn("Frozen evidence" if mutation == "baseline" else "Installation checks changed", error)
                self.assertEqual(job["attempt"], 1, "Evidence mutation is not an authorized repair")
                self.assert_not_published(remote)
                self.assert_original_unchanged()

    def test_verified_resume_reuses_only_the_same_bound_candidate(self):
        controller, job = self.repair_job()
        self.await_job_exit(controller, job)
        public = self.private(job, "public.json")
        # As if the worker was killed while delivering: such a record offers a resume.
        data = json.loads(public.read_text())
        data.update(status="failed", phase="failed", resume_available=True)
        public.write_text(json.dumps(data))
        before = self.private(job, "attempts/2/installation.json").read_bytes()
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(self.private(job, "attempts/2/installation.json").read_bytes(), before)
        self.await_job_exit(loaded, job)
        data = json.loads(public.read_text())
        data.update(status="failed", phase="failed", resume_available=True)
        public.write_text(json.dumps(data))
        stale = self.installation(job, 1)
        stale["status"] = "passed"
        path = self.private(job, "attempts/2/installation.json")
        path.write_text(json.dumps(stale))
        # Even a newly sealed checkpoint cannot make an older candidate's
        # installation receipt apply to the current candidate.
        checkpoint_path = self.private(job, "checkpoint.json")
        checkpoint = json.loads(checkpoint_path.read_text())
        checkpoint["artifact_hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        execution._save(checkpoint_path, checkpoint)
        execution._save(self.private(job, "checkpoint-seal.json"), {"sha256": execution.checks_api._digest(checkpoint)})
        # The resumed worker validates the checkpoint fully before delivering anything.
        failed = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(failed["status"], "failed", failed)
        self.assertIn("different candidate", json.loads(self.private(job, "failure.json").read_text())["message"])
        self.assertEqual(path.read_text(), json.dumps(stale))

    def test_edited_resume_restarts_installation_with_fresh_environment(self):
        # The check notes its runs in the job directory, which only one that runs as the account reaches.
        checks = [{"name": "interrupt-once", "sandbox": "none", "argv": ["{python}", "-I", "-c",
            "from pathlib import Path; import json,sys,time; "
            "p=next(Path(" + repr(str(self.state)) + ").glob('jobs/*/worktree')).parent/'installation-prefixes.json'; "
            "prefixes=json.loads(p.read_text()) if p.exists() else []; prefixes.append(sys.prefix); "
            "p.write_text(json.dumps(prefixes)); time.sleep(20 if len(prefixes)==1 else 0)"]}]
        controller = self.controller(installation_checks=checks)
        job = controller.submit(self.selection(controller), "interrupt-install")
        self.await_file(self.private(job, "installation-prefixes.json"))
        baseline = self.private(job, "baseline.json").read_bytes()
        runner = self.private(job, "runner-result.json").read_bytes()
        self.assertEqual(json.loads(self.private(job, "checkpoint.json").read_text())["phase"], "edited")
        self.assertEqual(self.cancel(controller, job)["status"], "cancelled")
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        result = self.wait(loaded, loaded.resume(job["job_id"]))
        self.assertEqual(result["status"], "succeeded", result)
        prefixes = json.loads(self.private(job, "installation-prefixes.json").read_text())
        self.assertEqual(len(prefixes), 2)
        self.assertNotEqual(*prefixes)
        self.assertEqual(self.private(job, "baseline.json").read_bytes(), baseline)
        self.assertEqual(self.private(job, "runner-result.json").read_bytes(), runner)
        self.assert_original_unchanged()


if __name__ == "__main__":
    unittest.main()
