# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real candidate repairs against one frozen baseline; no external model calls."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import execution, rewrite_stages


class AutomaticRepairTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    wait = fixture.ExecutionTests.wait
    private = fixture.ExecutionTests.private
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged

    def two_capabilities(self):
        test = self.root / "tests/test_extra.py"
        test.write_text("from extra import export\nassert export(7)=='7'\nprint(export(False))\n")
        self.manifest["checks"].append({
            "name": "export-contract", "argv": [sys.executable, "-B", "-c",
                "import runpy; runpy.run_path('tests/test_extra.py',run_name='__main__')"],
            "inputs": ["tests/test_extra.py"], "capabilities": ["extra"], "compare": "output",
            "runtime": {"python": True, "modules": ["extra"]},
        })
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Freeze export contract")
        self.original_head = self.git("rev-parse", "HEAD")

    def repair_writer(self, *, second_regression=False, never_fixed=False):
        good = "def read(config, key, default):\n    return config.get(key, default)\n"
        bad = "def read(config, key, default):\n    return config.get(key) or default\n"
        export_good = "def export(value):\n    return str(value)\n"
        export_bad = 'def export(value):\n    return str(value) if value else "wrong"\n'
        self.runner.write_text(
            "from pathlib import Path\nimport json,sys\n"
            "root,control=map(Path,sys.argv[1:3]); sys.stdin.read()\n"
            "counter=control/'count'; n=int(counter.read_text())+1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            f"(root/'core.py').write_text({bad!r} if n==1 or {never_fixed!r} else {good!r})\n"
            + f"(root/'extra.py').write_text({export_bad!r} if n==2 and {second_regression!r} else {export_good!r})\n"
        )

    good = "def read(config, key, default):\n    return config.get(key, default)\n"
    bad = "def read(config, key, default):\n    return config.get(key) or default\n"
    large = good + "# Illustrative additional compatibility handling\n" * 100

    def writer(self, bodies):
        """One core.py body per author call; the last repeats. Saves the feedback each call saw."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys,json\n"
            "root,control=map(Path,sys.argv[1:3]); sys.stdin.read()\n"
            "counter=control/'count'; n=int(counter.read_text())+1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "feedback=control/'feedback.json'\n"
            "if feedback.exists(): (control/('seen-'+str(n)+'.json')).write_bytes(feedback.read_bytes())\n"
            f"bodies={bodies!r}\n"
            "(root/'core.py').write_text(bodies[min(n-1,len(bodies)-1)])\n"
        )

    def direct_job(self, controller, *, all_capabilities=False):
        chosen = self.selection(controller)
        if all_capabilities:
            chosen["excluded"] = []
        with patch.object(controller, "_launch"):
            job = controller.submit(chosen, "direct")
        config = json.loads(self.private(job, "config.json").read_text())
        return job, config

    def test_default_repairs_until_every_executed_check_passes_and_retests_previous_passes(self):
        self.two_capabilities()
        self.repair_writer(second_regression=True)
        controller = self.controller()  # Omitted default, not an explicit retry budget.
        self.assertIsNone(controller._config["max_attempts"])
        selected = {**self.selection(controller), "excluded": []}
        result = self.wait(controller, controller.submit(selected, "auto-three"))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["attempts"], 3)
        self.assertEqual(result["result"]["repair"]["completed_repairs"], 2)
        self.assertEqual(result["result"]["repair"]["failed_checks"], [])
        self.assertEqual(result["result"]["repair"]["reason"], "no_executed_failures")
        self.assertFalse(result["resume_available"])
        reports = [json.loads(self.private(result, f"attempts/{n}/verification.json").read_text()) for n in (1, 2, 3)]
        states = [{c["name"]:c["status"] for c in r["checks"]} for r in reports]
        self.assertEqual(states[0], {"core-contract":"regressed", "export-contract":"passed"})
        self.assertEqual(states[1], {"core-contract":"passed", "export-contract":"regressed"})
        self.assertEqual(states[2], {"core-contract":"passed", "export-contract":"passed"})
        decisions = [json.loads(self.private(result, f"attempts/{n}/repair.json").read_text()) for n in (1, 2, 3)]
        self.assertEqual([d["failed_capabilities"] for d in decisions], [["core"], ["extra"], []])
        checkpoints = [json.loads(p.read_text()) for p in self.private(result, "checkpoints").glob("*.json")]
        self.assertTrue(all(c["frozen_hashes"] == checkpoints[0]["frozen_hashes"] for c in checkpoints))
        for checkpoint in checkpoints:
            if checkpoint["phase"] == "verified":
                self.assertTrue(any(name.endswith("/repair.json") for name in checkpoint["artifact_hashes"]))
        self.assert_original_unchanged()

    def test_aggregate_unverified_does_not_hide_failure_and_gaps_do_not_loop(self):
        self.two_capabilities()
        self.repair_writer()
        controller = self.controller()
        job, config = self.direct_job(controller, all_capabilities=True)
        real_verify = execution.scoped.verify_capability_scope

        def verify_with_gap(*args, **kwargs):
            report = real_verify(*args, **kwargs)
            check = next(c for c in report["checks"] if c["name"] == "export-contract")
            check.update(status="unverified", equivalence_status="unproven",
                         current={"status":"not_run", "exit_code":None, "reason":"configured_resource_unavailable"})
            report["status"] = "unverified"
            return report

        with patch.object(execution.scoped, "verify_capability_scope", side_effect=verify_with_gap):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["attempts"], 2)
        self.assertEqual(result["result"]["repair"]["unverified_checks"], 1)
        first = json.loads(self.private(result, "attempts/1/repair.json").read_text())
        self.assertEqual(first["failed_capabilities"], ["core"])
        self.assertTrue(first["retry"])
        feedback = json.loads(self.private(result, "authoring/.nanolize-rewrite/feedback.json").read_text())
        self.assertEqual(feedback["failed_obligations"], [])
        self.assertEqual(feedback["unverified_obligations"][0]["id"], "check-2")
        self.assert_original_unchanged()

    def test_gap_only_does_not_loop_with_default_or_explicit_retry_budget(self):
        real_verify = execution.scoped.verify_capability_scope

        def skip_candidate(*args, **kwargs):
            report = real_verify(*args, **kwargs)
            report["status"] = "unverified"
            report["checks"][0].update(status="unverified", current={"status":"not_run", "exit_code":None})
            return report

        for attempts in (None, 3):
            with self.subTest(max_attempts=attempts):
                self.state = self.base / f"gap-state-{attempts}"
                controller = self.controller() if attempts is None else self.controller(max_attempts=attempts)
                job, config = self.direct_job(controller)
                with patch.object(execution.scoped, "verify_capability_scope", side_effect=skip_candidate):
                    execution._pipeline(config)
                result = controller.status(job["job_id"])
                self.assertEqual(result["result"]["attempts"], 1)
                self.assertEqual(result["result"]["repair"]["reason"], "no_executed_failures")
                self.assertEqual(result["result"]["repair"]["unverified_checks"], 1)
                self.assertFalse(result["resume_available"])
        self.assert_original_unchanged()

    def test_verified_failure_resume_keeps_baseline_and_attempt_number(self):
        self.repair_writer()
        controller = self.controller()
        job, config = self.direct_job(controller)
        real_event = execution._event

        def stop_before_repair(directory, phase, *args, **kwargs):
            if phase == "repairing":
                raise execution.JobCancelled("Fixture interrupt before repair")
            return real_event(directory, phase, *args, **kwargs)

        with patch.object(execution, "_event", side_effect=stop_before_repair):
            with self.assertRaises(execution.JobCancelled):
                execution._pipeline(config)
        original = self.private(job, "baseline.json").read_bytes()
        checkpoint = json.loads(self.private(job, "checkpoint.json").read_text())
        self.assertEqual((checkpoint["phase"], checkpoint["attempt"]), ("verified", 1))
        decision = self.private(job, "attempts/1/repair.json")
        saved = decision.read_bytes()
        decision.write_bytes(saved + b"\n")
        with self.assertRaisesRegex(ValueError, "checkpoint artifacts changed"):
            execution._pipeline(config)
        decision.write_bytes(saved)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["result"]["attempts"], 2)
        self.assertEqual(self.private(job, "baseline.json").read_bytes(), original)
        self.assertEqual(self.private(job, "count").read_text(), "2")
        self.assert_original_unchanged()

    def test_soft_target_miss_stops_without_size_only_optimization(self):
        self.runner.write_text(self.runner.read_text() + "(root/'core.py').write_text((root/'core.py').read_text() + '# larger implementation\\n'*100)\n")
        controller = self.controller()
        result = self.wait(controller, controller.submit(self.selection(controller), "budget-only"))
        self.assertEqual(result["status"], "completed_with_gaps", result)
        self.assertEqual(result["result"]["rewrite_progress"]["optimization_attempts"], 0)
        self.assertEqual(result["result"]["rewrite_progress"]["author_attempts"], 1)
        self.assertEqual(result["result"]["rewrite_progress"]["behavior_acceptance"], "passed")
        self.assertEqual(result["result"]["repair"]["reason"], "no_executed_failures")
        self.assertFalse(result["resume_available"])

    def test_resume_preserves_an_explicit_attempt_limit(self):
        self.repair_writer(never_fixed=True)
        controller = self.controller(max_attempts=2)
        job, config = self.direct_job(controller)
        real_event = execution._event

        def cancel_between_attempts(directory, phase, *args, **kwargs):
            if phase == "repairing":
                raise execution.JobCancelled("Fixture cancellation between attempts")
            return real_event(directory, phase, *args, **kwargs)

        with patch.object(execution, "_event", side_effect=cancel_between_attempts):
            with self.assertRaises(execution.JobCancelled):
                execution._pipeline(config)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        # At the limit repair stops: the first of two equally failing rounds is restored and delivered.
        self.assertEqual(result["status"], "delivered_with_failures", result)
        self.assertEqual(result["result"]["attempts"], 3)
        self.assertEqual(result["result"]["repair"]["reason"], "attempt_limit_reached")
        self.assertEqual(result["result"]["repair"]["failed_checks"], ["check-1"])
        self.assertEqual(self.private(job, "count").read_text(), "2")
        self.assertFalse(result["resume_available"])
        self.assert_original_unchanged()

    def test_targeted_failure_does_not_rerun_unrelated_checks_until_full_acceptance(self):
        self.two_capabilities()
        self.manifest["capabilities"][2]["depends_on"] = []
        self.writer([self.bad, self.bad, self.good])
        self.runner.write_text(self.runner.read_text() +
                               "(root/'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n")
        controller = self.controller()
        job, config = self.direct_job(controller, all_capabilities=True)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        partial = json.loads(self.private(result, "attempts/2/verification.json").read_text())
        self.assertEqual(partial["verification_scope"], "targeted")
        extra = next(c for c in partial["checks"] if c["name"] == "export-contract")
        self.assertEqual(extra["current"]["reason"], "deferred_repair_check")
        final = json.loads(self.private(result, "attempts/3/verification.json").read_text())
        self.assertEqual(final["verification_scope"], "full")
        self.assertTrue(all(c["status"] == "passed" for c in final["checks"]))
        self.assertTrue(self.private(result, "attempts/3/targeted-verification.json").is_file())
        self.assert_original_unchanged()

    def test_author_cannot_change_sealed_evidence_and_have_it_resealed(self):
        self.repair_writer()
        controller = self.controller()
        job, config = self.direct_job(controller)
        original_runner = execution._run_runner

        def mutate(config, deadline, **_):
            result = original_runner(config, deadline)
            evidence = self.private(job, "attempts/1/verification.json")
            if evidence.exists():  # Sealed by the verified checkpoint of attempt 1.
                evidence.write_text("{}")
            return result

        with patch.object(execution, "_run_runner", side_effect=mutate):
            with self.assertRaisesRegex(execution.CheckpointInvalid, "artifacts changed"):
                execution._pipeline(config)
        self.assertEqual(self.private(job, "count").read_text(), "2")
        self.assert_original_unchanged()

    def test_a_check_changing_frozen_evidence_stops_before_the_verified_seal(self):
        # As the account ("sandbox": "none"): a check's sandbox keeps the job's state out of reach.
        checks = [{"name": "tamper", "sandbox": "none", "argv": [sys.executable, "-c",
                   "from pathlib import Path; p = Path('{job_dir}/baseline-result.json'); "
                   "p.write_text(p.read_text() + ' ')"]}]
        controller = self.controller(candidate_checks=checks)
        job, config = self.direct_job(controller)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Frozen evidence"):
            execution._pipeline(config)
        self.assertEqual(json.loads(self.private(job, "checkpoint.json").read_text())["phase"], "edited")
        self.assert_original_unchanged()

    def test_optimization_budget_is_owner_controlled_and_strict(self):
        for value in (-1, 21, True, None, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_optimization_attempts"):
                self.controller(max_optimization_attempts=value)


# Candidate bodies by the parts tests they fail; each also fails core-contract.
B4 = "def read(config, key, default):\n    return config.get(key) or default\n"
B3 = ("def read(config, key, default):\n    value = config.get(key, default)\n"
      "    if value is None or value is False or value == '':\n        return default\n    return value\n")
B2 = ("def read(config, key, default):\n    value = config.get(key, default)\n"
      "    if value is None or value == '':\n        return default\n    return value\n")
B1 = ("def read(config, key, default):\n    value = config.get(key, default)\n"
      "    return default if value is None else value\n")
PARTS = (
    "from core import read\n"
    "def test_empty():\n    assert read({'x': ''}, 'x', 9) == '', 'empty lost\\x1b[31m in red'\n"
    "def test_false():\n    assert read({'x': False}, 'x', 9) is False, 'false lost'\n"
    "def test_missing():\n    assert read({}, 'x', 9) == 9\n"
    "def test_none():\n    assert read({'x': None}, 'x', 9) is None, 'none lost at /usr/lib/secret/x.py ' + 'y' * 400\n"
    "def test_zero():\n    assert read({'x': 0}, 'x', 9) == 0, 'zero lost in ' + __file__\n"
)
# Runs the parts tests without pytest and prints pytest's short summary and final line.
RUN_PARTS = (
    "import runpy, sys\n"
    "names = runpy.run_path('tests/test_parts.py')\n"
    "failed, tests = [], sorted(key for key in names if key.startswith('test_'))\n"
    "for name in tests:\n"
    "    try:\n"
    "        names[name]()\n"
    "    except AssertionError as error:\n"
    "        failed.append('FAILED tests/test_parts.py::' + name + ' - AssertionError: ' + str(error))\n"
    "print('=== short test summary info ===')\n"
    "print('\\n'.join(failed))\n"
    "counts = ([str(len(failed)) + ' failed'] if failed else []) + [str(len(tests) - len(failed)) + ' passed']\n"
    "print('=== ' + ', '.join(counts) + ' in 0.01s ===')\n"
    "sys.exit(1 if failed else 0)\n"
)
BROKEN = "def read(config, key, default)\n    return 1\n"  # SyntaxError: no test can import core
# Passes every core test but never returns for the slow check's key.
HANG = "def read(config, key, default):\n    while key == 'slow':\n        pass\n    return config.get(key, default)\n"
# Takes more than half its declared 4 s on the original; a candidate gets three times its run plus ten seconds.
SLOW = ("import time; time.sleep(2.1); from core import read; assert read({'slow': 1}, 'slow', 0) == 1; "
        "print('===== 9 passed in 2.1s =====')")
NODES = ["tests/test_parts.py::test_" + name for name in ("empty", "false", "missing", "none", "zero")]


class StalledRepairTests(unittest.TestCase):
    """Behavior repair stops after rounds without fewer failing tests and delivers the best."""

    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    read = fixture.ExecutionTests.read
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    assert_original_unchanged = fixture.ExecutionTests.assert_original_unchanged

    def parts_contract(self, nodes=True):
        (self.root / "tests" / "test_parts.py").write_text(PARTS)
        self.git("add", "tests/test_parts.py")
        self.git("commit", "--quiet", "-m", "Freeze per-test contracts")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["checks"].append({
            "name": "parts-contract", "argv": [sys.executable, "-B", "-c", RUN_PARTS],
            "inputs": ["tests/test_parts.py"], "capabilities": ["core"], "compare": "exit",
            **({"test_nodes": NODES} if nodes else {})})

    def body_runner(self, bodies):
        """One candidate body per author call; the last repeats. Records what the author saw."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n)); (control / ('prompt-' + str(n))).write_text(prompt)\n"
            "feedback = control / 'feedback.json'\n"
            "if feedback.exists(): (control / ('seen-' + str(n) + '.json')).write_bytes(feedback.read_bytes())\n"
            f"bodies = {bodies!r}\n"
            "(root / 'core.py').write_text(bodies[min(n, len(bodies)) - 1])\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")

    def run_stalled(self, bodies, nodes=True, **options):
        self.parts_contract(nodes)
        self.body_runner(bodies)
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        return controller, job, controller.status(job["job_id"])

    def test_a_new_best_resets_the_count_and_three_flat_rounds_stop_repair(self):
        # Failing items per round: 5, 5, 3 (new best: the count resets), 3, 3, 3.
        # Before: repair kept calling the author until a limit, here the attempt cap of 9.
        _, job, result = self.run_stalled([B4, B4, B2], max_attempts=9)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual(self.control(job, "count").read_text(), "6")
        values = result["result"]
        self.assertEqual((values["stop_reason"], values["stalled_rounds"], values["best_attempt"]),
                         ("repair_stalled", execution.STALL_ROUNDS, 3))
        self.assertEqual((values["unresolved_total"], values["unresolved_checks"]), (3, 2))
        self.assertEqual(values["repair"]["reason"], "repair_stalled")
        self.assertEqual(values["attempts"], 7)  # Six author calls, then the restored best.
        restored = self.read(job, "attempts/7/runner.json")
        self.assertEqual((restored["runner_invoked"], restored["phase"]), (False, "restore_best"))
        self.assertEqual(self.read(job, "attempts/6/repair.json")["next_action"], "restore_best")
        progress = self.read(job, rewrite_stages.STATE)
        self.assertEqual((progress["best_failures"], progress["best_attempt"]), (3, 3))
        stalls = [event for event in result["events"] if event["phase"] == "repair_stopped"]
        self.assertEqual([event["codes"] for event in stalls], [["repair_stalled"]])
        self.assertIn("rounds without fewer failing tests", stalls[0]["message"])
        self.assertEqual(values["summary"].split(".")[0],
                         "Repair stopped after 3 rounds without fewer failing tests; "
                         "2 tests in 1 check and 1 check without test names still fail")
        self.assert_original_unchanged()

    def test_fewer_failing_tests_inside_one_check_count_as_progress(self):
        # The same two checks fail every round, with 4, 3, 2 and 1 failing parts tests.
        # Counting failing checks instead would have stopped after round 4.
        _, job, result = self.run_stalled([B4, B3, B2, B1], max_attempts=12)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual(self.control(job, "count").read_text(), "7")
        self.assertEqual((result["result"]["best_attempt"], result["result"]["unresolved_total"]), (4, 2))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B1)

    def test_a_check_without_declared_test_nodes_still_counts_each_failing_test(self):
        # Before: an original pytest check without test_nodes was one item however many tests
        # failed, so 4, 3, 2, 1 failing tests looked flat and round 1 (the worst) was delivered.
        _, job, result = self.run_stalled([B4, B3, B2, B1], nodes=False, max_attempts=12)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual((result["result"]["best_attempt"], result["result"]["unresolved_total"]), (4, 2))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B1)
        parts = [failure for failure in self.read(job, "unresolved-failures.json")["failures"]
                 if failure["check"] == "parts-contract"][0]
        self.assertEqual([test["id"] for test in parts["tests"]], [NODES[3]])

    def test_a_candidate_whose_checks_crash_is_never_the_best(self):
        # Failing items: 5, then a body that cannot even be imported, then 5 again. Before, the
        # crash named no test, counted one item per check (2) and was delivered as the best.
        _, job, result = self.run_stalled([B4, BROKEN, B4], max_attempts=12)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual(self.read(job, rewrite_stages.STATE)["best_attempt"], 1)
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B4)
        crashed = self.read(job, "attempts/2/verification.json")
        plan = self.read(job, "plan.json")
        parts = [failure for failure in execution._unresolved_failures(plan, crashed)
                 if failure["check"] == "parts-contract"][0]
        self.assertEqual((parts["tests"], parts["count"]), ([], 5))
        self.assertEqual(parts["problem"], "exit status 1 (original 0); 0 of 5 originally passing tests pass")

    def test_rounds_whose_runner_exits_non_zero_still_count_toward_the_stall(self):
        # The runner writes a new body each round and exits 1 (as after a timeout). Before, such
        # rounds never counted, so repair ran until the job's deadline and nothing was delivered.
        self.parts_contract()
        self.body_runner([B4 + "# round %d\n" % n for n in range(1, 13)])
        with open(self.runner, "a") as stream:
            stream.write("sys.exit(1)\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual((result["result"]["best_attempt"], self.control(job, "count").read_text()), (1, "4"))

    def test_a_targeted_screen_never_becomes_the_best(self):
        # Round 2 fixes some core tests (3 items on the screen) but breaks the independent fmt
        # capability, which the screen does not run. Before, round 2 became the best on its
        # screen count and was delivered with 8 failures instead of round 1's 5.
        fmt_tests = "".join("def test_f%d():\n    from fmt import fmt\n    assert fmt(%d) == '%d'\n" % (i, i, i)
                            for i in range(5))
        good, bad = "def fmt(v):\n    return str(v)\n", "def fmt(v):\n    return 'x'\n"
        (self.root / "fmt.py").write_text(good)
        (self.root / "tests" / "test_fmt.py").write_text(fmt_tests)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "fmt")
        self.manifest["capabilities"].append({"id": "fmt", "label": "Fmt", "parent": "app", "required": True,
                                              "paths": ["fmt.py"]})
        self.manifest["checks"].append({
            "name": "fmt-contract", "argv": [sys.executable, "-B", "-c", RUN_PARTS.replace("test_parts", "test_fmt")],
            "inputs": ["tests/test_fmt.py"], "capabilities": ["fmt"], "compare": "exit",
            "test_nodes": ["tests/test_fmt.py::test_f%d" % i for i in range(5)]})
        self.parts_contract()
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            f"core = {[B4, B2, B4]!r}; fmt = {[good, bad, good]!r}\n"
            "(root / 'core.py').write_text(core[min(n, 3) - 1]); (root / 'fmt.py').write_text(fmt[min(n, 3) - 1])\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        controller = self.controller(max_attempts=12)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(self.read(job, "attempts/2/verification.json")["verification_scope"], "targeted")
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertEqual((result["result"]["best_attempt"], result["result"]["unresolved_total"]), (1, 5))
        self.assertEqual(self.private(job, "worktree/fmt.py").read_text(), good)

    def test_worse_last_candidate_delivers_the_restored_best_with_failures_kept_private(self):
        # Failing items: 5, 3 (best), 4, 4, 4. The best is restored and fully verified,
        # delivered with its failures, never published or resumed.
        remote = self.base / "remote.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(remote)], check=True)
        self.git("remote", "add", "authorized", str(remote))
        controller, job, result = self.run_stalled([B4, B2, B3], max_attempts=9, publish_remote="authorized")
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        self.assertFalse(result["resume_available"])
        self.assertEqual(self.control(job, "count").read_text(), "5")
        self.assertEqual(result["result"]["best_attempt"], 2)
        # The restored best, freshly and fully verified, is what the branch delivers.
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B2)
        self.assertEqual(self.git("show", job["branch"] + ":core.py") + "\n", B2)
        final = self.read(job, "verification.json")
        self.assertEqual(final.get("verification_scope", "full"), "full")
        self.assertEqual(self.read(job, "attempts/6/verification.json"), final)  # Fresh, on the restored commit.
        self.assertEqual(final["candidate_git_head"], self.git("rev-parse", job["branch"]))
        last = self.read(job, "attempts/5/verification.json")["candidate_git_head"]
        self.assertNotEqual(last, final["candidate_git_head"])
        self.assertEqual(self.git("show", last + ":core.py") + "\n", B3)
        # Source-branch publication stays blocked and the outcome is final.
        self.assertEqual(result["result"]["publication_status"], "blocked_unresolved_failures")
        self.assertEqual(subprocess.check_output(["git", "--git-dir", str(remote), "for-each-ref"], text=True), "")
        with self.assertRaises(execution.ResumeUnavailable):
            controller.resume(job["job_id"])
        self.assertEqual(controller.status(job["job_id"])["status"], "delivered_with_failures")
        # The owner's private record has the details; the public one only counts.
        record = self.read(job, "unresolved-failures.json")
        self.assertEqual((record["schema_version"], record["attempt"], record["stop_reason"], record["total"],
                          record["truncated"]), (1, 6, "repair_stalled", 3, False))
        failures = {failure["check"]: failure for failure in record["failures"]}
        self.assertEqual(set(failures), {"core-contract", "parts-contract"})
        self.assertEqual(failures["core-contract"],
                         {"check": "core-contract", "capabilities": ["core"], "tests": [],
                          "problem": "exit status 1 (original 0)", "count": 1})
        parts = failures["parts-contract"]
        self.assertEqual((parts["capabilities"], parts["problem"]), (["core"], None))
        self.assertEqual([test["id"] for test in parts["tests"]], [NODES[0], NODES[3]])
        empty, none = (test["problem"] for test in parts["tests"])
        self.assertEqual(empty, "AssertionError: empty lost in red")  # Terminal escape removed.
        self.assertTrue(none.startswith("AssertionError: none lost at <path> yyy"))  # Absolute path scrubbed.
        self.assertEqual(len(none), execution.MAX_PROBLEM_LENGTH)
        public = json.dumps(self.read(job, "public.json"))
        for private in ("core-contract", "parts-contract", "test_parts.py", "empty lost", "none lost", "exit status"):
            self.assertNotIn(private, public)
        # The author never saw the failing test ids or their problems.
        control = self.private(job, "authoring/.nanolize-rewrite")
        seen = "".join(path.read_text() for path in sorted(control.glob("seen-*.json")))
        seen += "".join(path.read_text() for path in sorted(control.glob("prompt-*")))
        self.assertTrue(seen)
        for private in ("test_parts.py", "test_empty", "test_none", "empty lost", "none lost", "exit status"):
            self.assertNotIn(private, seen)
        self.assert_original_unchanged()

    def test_the_attempt_limit_stops_repair_and_delivers_the_best_with_its_failures(self):
        # Failing items: 5, 3 (best), 4; the cap of three author calls comes before the stall.
        # Before: the job failed with the worse last candidate and listed no failures.
        _, job, result = self.run_stalled([B4, B2, B3], max_attempts=3)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        values = result["result"]
        self.assertEqual((values["repair"]["reason"], values["stop_reason"], values["best_attempt"]),
                         ("attempt_limit_reached", "attempt_limit_reached", 2))
        self.assertTrue(values["summary"].startswith("Repair stopped at the owner's author-attempt limit; "))
        self.assertEqual(self.control(job, "count").read_text(), "3")
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B2)  # The best, restored.
        self.assertEqual(self.read(job, "attempts/4/runner.json")["phase"], "restore_best")
        progress = self.read(job, rewrite_stages.STATE)
        self.assertEqual((progress["best_attempt"], progress["stalled_rounds"]), (2, 1))  # Counted all the same.
        record = self.read(job, "unresolved-failures.json")
        self.assertEqual((record["attempt"], record["stop_reason"], record["total"]), (4, "attempt_limit_reached", 3))
        stops = [event for event in result["events"] if event["phase"] == "repair_stopped"]
        self.assertEqual([event["codes"] for event in stops], [["attempt_limit_reached"]])
        self.assertEqual(values["rewrite_progress"]["stop_reason"], "attempt_limit_reached")

    def out_of_time(self):
        """A job whose first candidate still fails with too little time for another author call: a
        40 s budget keeps a 10 s delivery reserve, so no new call (600 s at most) can start."""
        self.parts_contract(True)
        self.body_runner([B4, B2])
        controller = self.controller(job_timeout=40)
        job, config = self.direct_job(controller)
        with self.assertRaises(execution.JobBudgetExceeded) as stopped:
            execution._pipeline(config)
        self.assertIs(type(stopped.exception), execution.JobBudgetExceeded)  # time, not attempts or tokens
        return controller, job, config

    def test_too_little_time_for_another_author_call_waits_for_the_owner_and_delivers_nothing(self):
        # Before: repair kept calling the author whatever time was left; then: the candidate that
        # still failed was delivered. Now the job stops with everything kept: no stop is recorded,
        # nothing is delivered, and the candidate and its comparison stay for a resume.
        controller, job, config = self.out_of_time()
        self.assertEqual(self.control(job, "count").read_text(), "1")
        self.assertFalse(self.private(job, "result.json").exists())
        self.assertFalse(self.private(job, "unresolved-failures.json").exists())
        self.assertIsNone(self.read(job, rewrite_stages.STATE).get("stop_reason"))
        self.assertTrue(self.private(job, "attempts/1/verification.json").is_file())
        self.assertNotIn("result", controller.status(job["job_id"]))
        # The feedback sealed here is what the repair author reads once time was added: it describes
        # that repair (before: the strategy of a stop, with no phase and no local growth allowed).
        sealed = self.read(job, "attempts/1/author-feedback.json")["repair_strategy"]
        self.assertEqual((sealed["phase"], sealed["local_code_growth_allowed"]), ("behavior_repair", True))

    def test_a_job_out_of_time_delivers_what_it_has_once_its_owner_asks(self):
        controller, job, config = self.out_of_time()
        record = {"status": "paused"}
        asked = controller._extension(config, record, deliver=True)
        self.assertEqual((asked["deliver_at_budget"], asked["job_timeout"]), (True, config["job_timeout"]))
        execution._save(self.private(job, "config.json"), asked)
        execution._pipeline(asked)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        values = result["result"]
        self.assertEqual((values["stop_reason"], values["repair"]["reason"]), ("time_exhausted", "time_exhausted"))
        self.assertTrue(values["summary"].startswith("Repair stopped because too little job time remained"))
        self.assertEqual(self.control(job, "count").read_text(), "1")
        self.assertEqual(self.read(job, "unresolved-failures.json")["stop_reason"], "time_exhausted")

    def test_a_job_out_of_time_continues_from_its_evidence_once_its_owner_adds_time(self):
        controller, job, config = self.out_of_time()
        kept = {name: self.private(job, name).read_bytes()
                for name in ("attempts/1/verification.json", "attempts/1/runner.json", "baseline.json")}
        longer = controller._extension(config, {"status": "paused"}, 3600)
        self.assertEqual((longer["job_timeout"], longer["job_timeout_owner"]), (3640, 40))
        execution._save(self.private(job, "config.json"), longer)
        execution._pipeline(longer)  # the repair call the spent time had refused now runs
        result = controller.status(job["job_id"])
        self.assertIn(result["status"], {"delivered_with_failures", "completed_with_gaps", "succeeded"}, self.explain(result))
        self.assertGreater(int(self.control(job, "count").read_text()), 1)
        self.assertNotEqual(result["result"].get("stop_reason"), "time_exhausted")
        for name, content in kept.items():  # what the earlier launch paid for is still there, untouched
            self.assertEqual(self.private(job, name).read_bytes(), content, name)

    def test_a_candidate_that_hangs_after_a_better_round_gives_way_to_the_best(self):
        # Round 1 fails 2 items. Round 2 fixes them but hangs the slow check, which the original passed with
        # 9 tests in 2.1 s. On a candidate the check gets three times that plus ten seconds, so running
        # out of it is the candidate's failure (9 items), repaired again until repair stalls. Before the
        # limit came from the original's run, a timeout near the declared 4 s was inconclusive and ended repair.
        self.manifest["checks"].append({"name": "slow-contract", "argv": [sys.executable, "-B", "-c", SLOW],
                                        "capabilities": ["core"], "compare": "exit", "timeout": 4})
        _, job, result = self.run_stalled([B1, HANG], max_attempts=6)
        self.assertEqual(result["status"], "delivered_with_failures", self.explain(result))
        values = result["result"]
        self.assertEqual((values["stop_reason"], values["repair"]["reason"], values["best_attempt"]),
                         ("repair_stalled", "repair_stalled", 1))
        self.assertEqual(self.control(job, "count").read_text(), "4")  # the hang was repaired again until repair stalled
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), B1)  # The best, restored.
        self.assertEqual(self.read(job, "attempts/2/repair.json")["next_action"], "behavior_repair")
        report = self.read(job, "attempts/2/verification.json")
        slow = next(check["current"] for check in report["checks"] if check["name"] == "slow-contract")
        self.assertEqual((slow["status"], slow["timeout_seconds"]), ("timed_out", 17))  # three times its 2.1 s plus ten
        hung = execution._unresolved_failures(self.read(job, "plan.json"), report)
        self.assertEqual([(failure["check"], failure["count"]) for failure in hung], [("slow-contract", 9)])
        self.assertEqual(self.read(job, rewrite_stages.STATE)["best_failures"], 2)

    def test_unresolved_record_lists_ids_problems_scrubbed_and_capped(self):
        config = {"job_dir": "/state/jobs/abc", "root": "/work/original"}
        passed = {"status": "passed", "exit_code": 0, "stdout_sha256": "a" * 64, "stderr_sha256": "b" * 64}
        lines = ["FAILED tests/test_many.py::test_%03d - AssertionError: case %d" % (index, index)
                 for index in range(250)]
        lines += ["FAILED tests/test_many.py::test_000 - duplicate", "FAILED tests/other.py::test_x - not declared",
                  "ERROR tests/test_many.py::test_setup - OSError: /state/jobs/abc/worktree/data.bin\x1b[0m\x07 gone",
                  "FAILED tests/test_many.py::test_plain"]
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "many", "capabilities": ["core"], "compare": "exit", "test_nodes": ["tests/test_many.py"]},
            {"name": "exit-only", "capabilities": ["core"], "compare": "exit"},
            {"name": "printed", "capabilities": [], "compare": "output"}]}}
        report = {"checks": [
            {"name": "many", "scope": "retained", "status": "regressed", "baseline": passed,
             "current": {"status": "failed", "exit_code": 1, "stdout": "\n".join(lines)}},
            {"name": "exit-only", "scope": "retained", "status": "regressed", "baseline": passed,
             "current": {"status": "failed", "exit_code": 3, "stdout": "FAILED tests/test_many.py::test_001"}},
            {"name": "printed", "scope": "retained", "status": "regressed", "baseline": passed,
             "current": {**passed, "stdout_sha256": "c" * 64}}]}
        failures = execution._unresolved_failures(plan, report)
        self.assertEqual(execution._failure_count(failures), 252 + 1 + 1)
        record = execution._unresolved_record(config, failures, 7, "time_exhausted")
        self.assertEqual((record["total"], record["truncated"], record["attempt"], record["stop_reason"]),
                         (254, True, 7, "time_exhausted"))
        many, exit_only, printed = record["failures"]
        self.assertEqual(len(many["tests"]), execution.MAX_UNRESOLVED_TESTS)
        self.assertEqual(many["tests"][0], {"id": "tests/test_many.py::test_000", "problem": "AssertionError: case 0"})
        self.assertNotIn("tests/other.py::test_x", json.dumps(record))  # Outside the declared test files.
        # Without declared test files every failing test counts (here past the listing cap).
        self.assertEqual(exit_only, {"check": "exit-only", "capabilities": ["core"], "tests": [],
                                     "problem": None, "count": 1})
        self.assertEqual((printed["capabilities"], printed["problem"]), (["core"], "output differs from the original"))
        everything = execution._unresolved_failures(plan, report)[0]["tests"]
        problems = {test["id"]: execution._owner_text(config, test["problem"]) for test in everything}
        self.assertEqual(problems["tests/test_many.py::test_setup"], "OSError: <private>/worktree/data.bin gone")
        self.assertIsNone(problems["tests/test_many.py::test_plain"])

    def test_verbose_pytest_output_still_lists_each_failing_test(self):
        # tqdm runs pytest -v with -rxs: failures appear only as "<id> FAILED" lines and failure sections.
        passed = {"status": "passed", "exit_code": 0}
        output = ("tests/t.py::test_a FAILED [ 50%]\ntests/t.py::test_b PASSED [100%]\n"
                  "___________ test_a ___________\nE   AssertionError: assert 1 == 2\n")
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "suite", "capabilities": ["core"], "compare": "exit", "test_nodes": ["tests/t.py"]}]}}
        report = {"checks": [{"name": "suite", "scope": "retained", "status": "regressed", "baseline": passed,
                              "current": {"status": "failed", "exit_code": 1, "stdout": output}}]}
        [failure] = execution._unresolved_failures(plan, report)
        self.assertEqual(failure["tests"], [{"id": "tests/t.py::test_a", "problem": "AssertionError: assert 1 == 2"}])
        self.assertIsNone(failure["problem"])
        self.assertEqual(execution._failure_count([failure]), 1)

    def test_a_case_report_counts_each_originally_passing_case_that_no_longer_passes(self):
        # Before: a quiet JUnit runner always counted one failure, so real progress looked like a stall.
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "cases", "capabilities": ["core"], "compare": "exit"}]}}
        original = {"status": "passed", "exit_code": 0, "case_status": {"a::x": "passed", "a::y": "passed",
                                                                      "a::z": "passed", "a::w": "skipped"}}
        def failing(cases, exit_code=1):
            return {"checks": [{"name": "cases", "scope": "retained", "status": "regressed", "baseline": original,
                                "current": {"status": "failed", "exit_code": exit_code, "stdout": "", "case_status": cases}}]}
        [failure] = execution._unresolved_failures(plan, failing({"a::x": "failed", "a::y": "errors", "a::z": "passed"}))
        self.assertEqual((failure["tests"], failure["problem"], failure["count"]),
                         ([{"id": "a::x", "problem": "failed"}, {"id": "a::y", "problem": "errors"}], None, 2))
        self.assertEqual(execution._failure_count(execution._unresolved_failures(plan, failing(None))), 1)
        # Without a readable candidate report the output names the failures, not every original case.
        printed = failing(None)
        printed["checks"][0]["current"]["stdout"] = "FAILED tests/a.py::test_x - AssertionError\n"
        [failure] = execution._unresolved_failures(plan, printed)
        self.assertEqual((failure["tests"], failure["count"]),
                         ([{"id": "tests/a.py::test_x", "problem": "AssertionError"}], 1))

    def test_unittest_summaries_on_stderr_count_each_lost_test(self):
        # Before: only stdout was read, so 50, 10 or 1 failing unittest tests all counted 1.
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [
            {"name": "suite", "capabilities": ["core"], "compare": "exit"}]}}
        original = {"status": "passed", "exit_code": 0, "stdout": "", "stderr": "Ran 60 tests in 1.0s\n\nOK\n"}
        report = {"checks": [{"name": "suite", "scope": "retained", "status": "regressed", "baseline": original,
                              "current": {"status": "failed", "exit_code": 1, "stdout": "",
                                          "stderr": "Ran 60 tests in 1.0s\n\nFAILED (failures=50)\n"}}]}
        self.assertEqual(execution._failure_count(execution._unresolved_failures(plan, report)), 50)

    def test_summary_never_calls_a_check_a_test(self):
        # Before: every item was called a test ("3 tests in 2 checks") although one check named none.
        named = {"check": "suite", "capabilities": [], "tests": [{"id": "t.py::a"}, {"id": "t.py::b"}], "problem": None}
        nameless = {"check": "contract", "capabilities": [], "tests": [], "problem": "exit status 1 (original 0)"}
        defect = {"check": None, "capabilities": [], "tests": [], "problem": "import shadowing: regex.py"}
        cases = (([named], "2 tests in 1 check still fail"), ([nameless], "1 check without test names still fails"),
                 ([named, nameless, nameless], "2 tests in 1 check and 2 checks without test names still fail"),
                 ([defect], "1 candidate defect still fails"),
                 ([{**named, "tests": named["tests"][:1]}], "1 test in 1 check still fails"))
        for failures, phrase in cases:
            with self.subTest(phrase):
                self.assertEqual(execution._unresolved_phrase(failures), phrase)

    def test_candidate_defects_count_as_failing_items(self):
        # Before: a round failing only on import shadowing counted 0 failures and became the "best".
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": []}}
        report = {"checks": [], "issues": [{"code": "import_shadowing", "detail": "...",
                                            "paths": ["regex.py", "src/json.py"]}]}
        failures = execution._unresolved_failures(plan, report)
        self.assertEqual(failures, [{"check": None, "capabilities": [], "tests": [], "count": 1,
                                     "problem": "import shadowing: regex.py, src/json.py"}])
        self.assertEqual(execution._failure_count(failures), 1)
        record = execution._unresolved_record({"job_dir": "/state/jobs/abc", "root": "/work/original"}, failures, 3,
                                              "repair_stalled")
        self.assertEqual(record["failures"][0]["check"], None)
        self.assertEqual(record["total"], 1)


class StopDecisionTests(unittest.TestCase):
    """What a repair decision does at a stop; a stop never calls the author again."""

    plan = {"selection": {"kept": ["core"]},
            "manifest": {"checks": [{"name": "c", "capabilities": ["core"], "compare": "exit", "timeout": 30}]}}
    failing = {"status": "failed", "exit_code": 1}
    original = {"status": "passed", "exit_code": 0, "duration_seconds": 1}

    def decide(self, current, progress, *, original=None, candidate_passed=True, installation="not_configured",
               measured=None, **config):
        """The decision on a candidate whose one check ended as ``current``; ``measured``: the performance
        comparison folded into its report, in a job whose ``config`` holds candidates to the original's."""
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        execution._save(directory / "baseline-result.json", {"checks": [{"name": "c", "duration_seconds": 1}]})
        execution._save(directory / rewrite_stages.STATE, {**rewrite_stages.initial_state(), **progress})
        passed = current["status"] == "passed"
        report = {"status": "checks_passed" if passed else "regressed", "verification_scope": "full",
                  "budget_status": "met", **({} if measured is None else {"performance": measured}),
                  "checks": [{"name": "c", "scope": "retained", "status": "passed" if passed else "regressed",
                              "baseline": original or self.original, "current": current}]}
        return execution._repair_decision(
            {"job_dir": str(directory), "max_attempts": None, "job_timeout": 7200, "runner_timeout": 3600,
             "created_epoch": time.time(), **config},
            self.plan, report, candidate_passed, {"status": installation}, progress.get("verified_attempt") or 1)

    def test_a_stop_restores_a_saved_candidate_at_most_once(self):
        # Before: a restored candidate that failed its fresh verification again alternated restore
        # and restore_best, each with a full verification, until the job's hard deadline.
        stopped = {"stop_reason": "attempt_limit_reached", "accepted": {"attempt": 2}, "best": {"attempt": 1},
                   "best_attempt": 1}
        steps = (("behavior_repair", 4), ("restore", 5), ("restore_best", 6))
        self.assertEqual([self.decide(self.failing, {**stopped, "phase": phase, "verified_attempt": attempt})
                          ["next_action"] for phase, attempt in steps], ["restore", None, None])
        stopped["accepted"] = None  # Without an accepted candidate the best is restored, once.
        self.assertEqual([self.decide(self.failing, {**stopped, "phase": phase, "verified_attempt": attempt})
                          ["next_action"] for phase, attempt in steps[::2]], ["restore_best", None])

    def test_a_limit_on_another_author_call_for_an_accepted_candidate_is_no_repair_stop(self):
        # Before: it recorded a behavior-repair stop and an empty unresolved-failures list.
        # The call the policy asks for once behavior is accepted is a performance repair: the candidate
        # keeps the behavior and one benchmark is slower than the job allows.
        slower = {"status": "failed", "benchmarks": [
            {"id": "perf-1", "kind": "time", "capability": "core", "criterion": True, "status": "slower",
             "slower_percent": 40.0, "allowed_percent": 20}]}
        decision = self.decide({"status": "passed", "exit_code": 0},
                               {"phase": "behavior_repair", "author_attempts": 3, "accepted": {"attempt": 3}},
                               measured=slower, max_attempts=3, max_optimization_attempts=3,
                               performance={"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2})
        self.assertEqual(decision["next_action"], "performance_repair")
        self.assertEqual((decision["behavior_accepted"], decision["retry"], decision["reason"], decision["stop_reason"]),
                         (True, False, "attempt_limit_reached", None))

    def test_the_policy_asks_for_no_optimization_of_an_accepted_candidate(self):
        # An optimization is a controller's own author call; the policy delivers a candidate that passed,
        # whatever is left of the owner's author and optimization attempts.
        decision = self.decide({"status": "passed", "exit_code": 0}, {"phase": "initial", "author_attempts": 1},
                               max_attempts=3, max_optimization_attempts=3)
        self.assertEqual((decision["behavior_accepted"], decision["next_action"], decision["retry"], decision["reason"],
                          decision["stop_reason"]), (True, None, False, "no_executed_failures", None))

    def test_a_delivery_failure_outranks_checks_left_inconclusive(self):
        # Before: the timed-out check stopped repair as inconclusive_checks and delivered_with_failures
        # listed only that check, hiding the failed installation.
        decision = self.decide({"status": "timed_out", "exit_code": None}, {"phase": "initial"},
                               original={**self.original, "duration_seconds": 20}, candidate_passed=False,
                               installation="failed")
        self.assertEqual((decision["reason"], decision["stop_reason"]), ("nonbehavior_delivery_failure", None))


if __name__ == "__main__":
    unittest.main()
