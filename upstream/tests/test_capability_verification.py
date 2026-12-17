# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real check processes against frozen capability selections and original tests."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import os
import shutil

import test_auto_repair as automatic_fixture
import test_execution as execution_fixture
from nanolize import capability_verification as scoped
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities as _plan_capabilities
from nanolize.repair_policy import classify_verification_failures

plan_capabilities = _plan_capabilities



class CapabilityVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "extra.py").write_text(
            "def export(value):\n    result = []\n"
            "    for item in value:\n        result.append(str(item))\n"
            "    return ','.join(result)\n"
            + "# Optional formatting implementation.\n" * 12
        )
        (self.root / "tests").mkdir()
        (self.root / "tests/test_core.py").write_text(
            "from core import run\nassert run(0) == 0\nassert run(3) == 6\n"
        )
        (self.root / "tests/test_extra.py").write_text(
            "from extra import export\nassert export([1, 2]) == '1,2'\n"
        )
        self.manifest = {
            "schema_version": 1,
            "name": "A small application",
            "goal": "Keep computation",
            "capabilities": [
                {"id": "app", "label": "Application", "parent": None, "required": True},
                {
                    "id": "core",
                    "label": "Compute",
                    "parent": "app",
                    "required": True,
                    "paths": ["core.py"],
                },
                {
                    "id": "extra",
                    "label": "Export",
                    "parent": "app",
                    "paths": ["extra.py"],
                    "depends_on": ["core"],
                },
            ],
            "checks": [self.check("core"), self.check("extra")],
        }

    def check(self, capability, **kwargs):
        filename = f"tests/test_{capability}.py"
        return {
            "name": capability,
            "argv": [
                sys.executable,
                "-B",
                "-c",
                f"import runpy; runpy.run_path({filename!r}, run_name='__main__')",
            ],
            "inputs": [filename],
            "capabilities": [capability],
            "compare": "output",
            **kwargs,
        }

    def plan(self, **kwargs):
        return plan_capabilities(self.root, self.manifest, **kwargs)

    def baseline(self, **kwargs):
        return scoped.capture_capability_baseline(
            self.root, self.plan(), allow_execution=True, **kwargs
        )

    def verify(self, baseline):
        return scoped.verify_capability_scope(
            self.root, baseline["baseline_path"], allow_execution=True
        )

    def retire(self):
        (self.root / "extra.py").unlink()

    def codes(self, result):
        return {issue["code"] for issue in result["issues"]}

    def badges(self, result):
        return {
            capability["id"]: capability["status"]
            for capability in result["capability_results"]
        }

    def rewrite_wrapper(self, baseline, update):
        path = Path(baseline["baseline_path"])
        wrapper = json.loads(path.read_text())
        update(wrapper)
        wrapper.pop("integrity")
        wrapper["integrity"] = {
            "algorithm": "sha256",
            "digest": legacy._digest(wrapper),
        }
        path.write_text(json.dumps(wrapper))

    def test_retired_file_deletion_passes_without_retiring_original_tests(self):
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(
            self.badges(result),
            {"app": "passed", "core": "passed", "extra": "out_of_scope"},
        )
        self.assertEqual(result["tests"]["passed"], 1)
        self.assertEqual(result["tests"]["retired"], 1)
        self.assertEqual(result["tests"]["not_run"], 1)
        self.assertEqual(result["tests"]["original_total"], 2)
        retired = next(check for check in result["checks"] if check["name"] == "extra")
        self.assertEqual(retired["status"], "out_of_scope")
        self.assertEqual(retired["current"]["status"], "not_run")
        self.assertTrue((self.root / "tests/test_extra.py").is_file())
        self.assertTrue(result["actual_size"]["target_met"])

    def test_a_comparison_holds_a_count_and_a_digest_of_the_modules_a_run_loaded_and_not_their_list(self):
        # A full run of detectron2: 268 audited checks, each run listing some 95 modules with their origins and
        # paths, the original's and the candidate's, made comparisons of 34 MB that the run page could not
        # read. Nothing reads such a list once the run has its status, so a comparison says how many modules
        # there were and gives the digest of their list; the original's list stays in the sealed baseline.
        audited = self.check("core", runtime={"python": True, "modules": ["core"]})
        self.manifest["checks"] = [audited, {**audited, "name": "core again"}, self.check("extra")]
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready", baseline["issues"])
        sealed = {item["name"]: item["runtime"]["modules"]
                  for item in json.loads(Path(baseline["original_baseline_path"]).read_text())["results"] if "runtime" in item}
        self.assertEqual({name: [item["name"] for item in modules] for name, modules in sealed.items()},
                         {"core": ["core"], "core again": ["core"]})
        self.retire()
        # A screen of one check: the other is compared as one that did not run, with the original's run alone.
        result = scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True,
                                                _check_names=["core"])
        compared = {check["name"]: check for check in result["checks"]}
        self.assertEqual((compared["core"]["status"], compared["core again"]["status"]), ("passed", "unverified"))
        for name, side in (("core", "baseline"), ("core", "current"), ("core again", "baseline")):
            audit = compared[name][side]["runtime"]
            self.assertNotIn("modules", audit, (name, side))
            self.assertEqual((audit["module_count"], audit["status"], audit["violations"]), (1, "passed", []), (name, side))
            if side == "baseline":
                self.assertEqual(audit["modules_sha256"], legacy._digest(legacy.module_names(sealed[name])))
        self.assertNotIn("runtime", compared["core again"]["current"])  # it did not run
        self.assertNotIn('"origin"', json.dumps(result["checks"]))

    def test_what_the_originals_snapshot_only_noted_is_among_a_comparisons_limitations(self):
        # A Python 2 file among the tests' data no longer makes the original's snapshot incomplete (issue #64):
        # the baseline is a complete one, no comparison says "incomplete_baseline" for it, and the report that
        # a delivery rests on lists the file among its limitations.
        (self.root / "tests/data").mkdir()
        (self.root / "tests/data/python2.py").write_text("print 'old'\n")
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertNotIn("incomplete_baseline", self.codes(result))
        self.assertEqual(result["limitations"][-1],
                         "Noted when the original was read, and no reason against it: 1 Python file that is no "
                         "production source does not parse (tests/data/python2.py).")

    def test_a_baseline_is_incomplete_only_for_what_its_selection_uses(self):
        # A source file that does not parse, owned by a capability the selection leaves out: the baseline of
        # the selection is ready, its comparison passes and says what was not parsed. Kept in the selection,
        # the same file makes the capture and the comparison say so, as before.
        (self.root / "stubs").mkdir()
        (self.root / "stubs/blocker.py").write_text("def broken(\n")
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        plan = self.plan(excluded=["extra", "stubs"])
        self.assertTrue(plan["complete"])
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True)
        self.assertEqual((baseline["verification_status"], self.codes(baseline)), ("ready", set()))
        self.retire()
        shutil.rmtree(self.root / "stubs")  # the candidate holds what the selection keeps
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        self.assertFalse(self.codes(result) & {"incomplete_baseline", "incomplete_snapshot"})
        self.assertEqual(result["limitations"][-1],
                         "Not read or not parsed when the original was read, and no reason against this selection, "
                         "which does not use it: stubs/blocker.py.")
        # The baseline as an earlier version wrote it: a snapshot without findings is incomplete for everyone.
        wrapper, original_file, original = scoped.load_frozen_baseline(Path(baseline["baseline_path"]))
        for key in ("findings", "notes", "notes_total"):
            del original["snapshot"][key]
        self.assertTrue(legacy.blocking(original["snapshot"], scoped.selection_uses(wrapper["plan"])))

    def test_a_baseline_written_before_findings_were_recorded_still_loads_and_compares(self):
        # A snapshot of an earlier version holds no findings and no notes, and its plan no findings. Both are
        # read as they were written: by ``complete`` and the warnings.
        baseline = self.baseline()
        wrapper_file = Path(baseline["baseline_path"])
        wrapper = json.loads(wrapper_file.read_text())
        self.assertNotIn("findings", wrapper["plan"])  # a plan of a complete snapshot has no such key
        original_file = wrapper_file.parent / wrapper["original_baseline"]["path"]
        original = json.loads(original_file.read_text())
        for key in ("findings", "notes", "notes_total"):
            del original["snapshot"][key]
        original.pop("integrity")
        sealed = legacy.seal(original)
        original_file.write_text(json.dumps(sealed))
        self.rewrite_wrapper(baseline, lambda record: record["original_baseline"].update(
            sha256=sealed["integrity"]["digest"]))
        self.assertNotIn("findings", scoped.load_frozen_baseline(wrapper_file)[2]["snapshot"])
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        self.assertFalse([line for line in result["limitations"] if line.startswith(("Noted when", "Not read"))])

    def test_a_selection_that_keeps_what_could_not_be_parsed_has_no_ready_baseline(self):
        (self.root / "stubs").mkdir()
        (self.root / "stubs/blocker.py").write_text("def broken(\n")
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        self.manifest["checks"].append({**self.check("core"), "name": "stubs", "capabilities": ["stubs"]})
        plan = self.plan(excluded=["extra"])
        self.assertFalse(plan["complete"])
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True)
        self.assertIn("incomplete_snapshot", self.codes(baseline))
        self.assertIn("incomplete_baseline", self.codes(self.verify(baseline)))

    def test_the_capture_counts_the_scope_evidence_and_the_codes_size_beside_the_results(self):
        # What this baseline holds beside its results and what verification.observe_baseline freezes: the scope
        # evidence (12 MiB of a real baseline of 19 MiB) and the code's size. The plan is not in a baseline.
        seen, real = {}, legacy.keep_records_readable

        def measured(results, beside=0, limit=None):
            seen.update(beside=beside(), limit=limit)
            return real(results, beside, limit)
        with patch.object(legacy, "keep_records_readable", measured):
            baseline = self.baseline()
        path = Path(baseline["original_baseline_path"])
        record = json.loads(path.read_text())
        held = sum(legacy._record_bytes(record[key]) for key in (
            "snapshot", "checks", "verification_inputs", "environment", "environment_variables", "scope_evidence", "code_size"))
        self.assertEqual((seen["limit"], seen["beside"]), (legacy.MAX_BASELINE_BYTES, held + legacy._BASELINE_RESERVE))
        self.assertLess(path.stat().st_size, sum(map(legacy._record_bytes, record["results"])) + seen["beside"])

    def test_retained_behavior_regression_fails(self):
        baseline = self.baseline()
        self.retire()
        (self.root / "core.py").write_text("def run(value):\n    return value * 3\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "regressed")
        self.assertEqual(self.badges(result)["core"], "regressed")
        self.assertEqual(result["tests"]["failed"], 1)

    def test_a_hidden_file_the_candidate_lacks_is_named_to_its_author_by_the_originals_own_path(self):
        # tqdm: the README generator reads templates under .meta, and no candidate had them. The report lists
        # what the original holds and the candidate does not (changes.absent); by it alone the error of the
        # check that could not open the file names it.
        from nanolize import rewrite
        from nanolize.repair_policy import classify_verification_failures
        (self.root / ".meta").mkdir()
        (self.root / ".meta/.readme.rst").write_text("Title\n=====\n")
        (self.root / "notes.rst").write_text("as the original has it\n")
        self.manifest["checks"].append({
            "name": "readme", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import pathlib; print(len(pathlib.Path('.meta/.readme.rst').read_text()))"]})
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        (self.root / ".meta/.readme.rst").unlink()
        (self.root / "notes.rst").write_text("changed\n")
        (self.root / "added.rst").write_text("new\n")
        result = self.verify(baseline)
        self.assertEqual(result["changes"]["absent"], [".meta/.readme.rst"])
        self.assertEqual(result["changes"]["files"], [".meta/.readme.rst", "added.rst", "notes.rst"])
        told = {"type": "FileNotFoundError", "origin": "other", "missing_file": ".meta/.readme.rst", "cases": 1}
        failed = classify_verification_failures(result["plan"], result, errors=True)["failed_checks"]
        self.assertEqual([item["errors"] for item in failed], [[told]])
        feedback = rewrite.safe_feedback(result["plan"], result, 0, False, {})
        self.assertEqual(feedback["failed_obligations"][0]["errors"], [told])
        self.assertIn(rewrite.MISSING_FILE, feedback["limitations"])
        # A directory there is no file: the candidate still lacks it, and the error (IsADirectoryError) names it.
        (self.root / ".meta/.readme.rst").mkdir()
        (self.root / ".meta/.readme.rst/part").write_text("no file to read\n")
        other = self.verify(baseline)
        self.assertEqual(other["changes"]["absent"], [".meta/.readme.rst"])
        self.assertEqual(classify_verification_failures(other["plan"], other, errors=True)["failed_checks"][0]["errors"],
                         [{**told, "type": "IsADirectoryError"}])
        # The list holds what an error may name: not the Python source a rewrite leaves out, not a test.
        (self.root / ".meta/.readme.rst/part").unlink()
        (self.root / ".meta/.readme.rst").rmdir()
        (self.root / "extra.py").unlink()
        without = self.verify(baseline)
        self.assertEqual(without["changes"]["absent"], [".meta/.readme.rst"])
        self.assertIn("extra.py", without["changes"]["files"])
        # A candidate that holds a file there, though another one, is not told: its file is not missing.
        (self.root / ".meta/.readme.rst").write_text("")
        held = self.verify(baseline)
        self.assertEqual(held["changes"]["absent"], [])
        self.assertIn(".meta/.readme.rst", held["changes"]["files"])
        self.assertEqual(classify_verification_failures(held["plan"], held, errors=True)["failed_checks"], [])

    def test_changed_retained_test_is_blocked_before_execution(self):
        baseline = self.baseline()
        (self.root / "tests/test_core.py").write_text(
            "from pathlib import Path\nPath('weakened-test-ran').touch()\n"
        )
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        self.assertIn("original_tests_changed", self.codes(result))
        self.assertIn("verification_inputs_changed", self.codes(result))
        check = next(check for check in result["checks"] if check["name"] == "core")
        self.assertEqual(check["current"]["status"], "not_run")
        self.assertFalse((self.root / "weakened-test-ran").exists())

    def test_retired_test_changes_still_invalidate_verification(self):
        baseline = self.baseline()
        self.retire()
        (self.root / "tests/test_extra.py").unlink()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        self.assertIn("original_tests_changed", self.codes(result))
        self.assertEqual(self.badges(result)["core"], "unverified")

    def test_unadapted_mixed_or_uncovered_selections_cannot_be_frozen(self):
        mixed = {"name": "mixed", "argv": [sys.executable, "-B", "-c", "import core, extra"],
                 "capabilities": ["core", "extra"]}
        always = {"name": "always", "argv": [sys.executable, "-B", "-c", "pass"], "capabilities": []}
        for checks, code in (([*self.manifest["checks"], mixed], "mixed_check_needs_adaptation"),
                             ([self.check("extra")], "selected_leaf_checks_missing"),
                             ([always], "selected_leaf_checks_missing"),
                             ([], "selected_leaf_checks_missing")):
            self.manifest["checks"] = checks
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, code):
                self.baseline()
        self.assertFalse((self.root / ".nanolize/baselines").exists())

    def test_rewritten_public_api_is_recorded_for_review_not_blocking(self):
        baseline = self.baseline()
        (self.root / "core.py").write_text(
            "def run(value, extra=None):\n    return value * 2\n"
        )
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["contract_validation"]["static_signature_changes"], ["core.py:run"])

    def test_plan_forgery_is_rejected_before_any_process_runs(self):
        plan = copy.deepcopy(self.plan())
        plan["selection"]["kept"] = ["app"]
        with patch.object(
            legacy, "_run_check", side_effect=AssertionError("must not execute")
        ):
            with self.assertRaisesRegex(ValueError, "stale|selection"):
                scoped.capture_capability_baseline(
                    self.root, plan, allow_execution=True
                )

    def test_plan_stale_after_source_edit_is_rejected(self):
        plan = self.plan()
        (self.root / "core.py").write_text(
            "def run(value):\n    return value + value\n"
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            scoped.capture_capability_baseline(self.root, plan, allow_execution=True)

    def test_plan_stale_after_git_head_change_is_rejected(self):
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        command = [
            "git",
            "-C",
            str(self.root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--allow-empty",
            "-qm",
        ]
        subprocess.run([*command, "original"], check=True)
        plan = self.plan()
        subprocess.run([*command, "new head"], check=True)
        with self.assertRaisesRegex(ValueError, "stale"):
            scoped.capture_capability_baseline(self.root, plan, allow_execution=True)

    def test_corrupted_wrapper_is_rejected(self):
        baseline = self.baseline()
        path = Path(baseline["baseline_path"])
        wrapper = json.loads(path.read_text())
        wrapper["plan"]["retain_percent"] = 100
        path.write_text(json.dumps(wrapper))
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.verify(baseline)

    def test_resigned_wrapper_cannot_change_the_frozen_selection(self):
        baseline = self.baseline()
        replacement = self.plan(retain_percent=100)

        def replace(wrapper):
            wrapper["plan"] = replacement
            wrapper["plan_sha256"] = legacy._digest(replacement)

        self.rewrite_wrapper(baseline, replace)
        with self.assertRaisesRegex(ValueError, "reference"):
            self.verify(baseline)

    def test_corrupted_original_baseline_is_rejected(self):
        baseline = self.baseline()
        original = Path(baseline["original_baseline_path"])
        record = json.loads(original.read_text())
        record["results"][0]["status"] = "failed"
        original.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.verify(baseline)

    def test_added_candidate_source_counts_against_actual_budget(self):
        baseline = self.baseline()
        self.retire()
        (self.root / "replacement.py").write_text("value = 1\n" * 80)
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["actual_size"]["added_files"], ["replacement.py"])
        self.assertFalse(result["actual_size"]["target_met"])
        self.assertEqual(result["budget_status"], "unmet")

    def test_adapted_and_contract_checks_have_separate_counts(self):
        self.manifest["checks"].extend(
            [
                {
                    **self.check("core", role="adapted"), "name": "adapted-core",
                    "test_nodes": ["tests/test_core.py"], "adapts": "core",
                },
                {**self.check("core", role="contract"), "name": "contract-core"},
            ]
        )
        baseline = self.baseline()
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["tests"]["original_total"], 2)
        self.assertEqual(result["tests"]["adapted"], 1)
        self.assertEqual(result["tests"]["contract"], 1)
        self.assertEqual(result["tests"]["passed"], 3)

    def test_execution_requires_explicit_authorization(self):
        with self.assertRaises(PermissionError):
            scoped.capture_capability_baseline(self.root, self.plan())
        baseline = self.baseline()
        with self.assertRaises(PermissionError):
            scoped.verify_capability_scope(self.root, baseline["baseline_path"])

    def test_existing_output_is_preserved_before_execution(self):
        output = self.root / "baseline.json"
        output.write_text("original data")
        with patch.object(
            legacy, "_run_check", side_effect=AssertionError("must not execute")
        ):
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.baseline(output=output)
        self.assertEqual(output.read_text(), "original data")

    def test_nested_test_named_production_module_stays_editable_but_api_is_protected(
        self,
    ):
        package = self.root / "pkg"
        package.mkdir()
        production = package / "test_time_augmentation.py"
        production.write_text("def augment(value):\n    return value + value\n")
        self.manifest["capabilities"][1]["paths"].append("pkg")
        baseline = self.baseline()
        self.retire()
        production.write_text("def augment(value):\n    return value * 2\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertNotIn("original_tests_changed", self.codes(result))
        production.write_text("def augment(value, mode=None):\n    return value * 2\n")
        result = self.verify(baseline)
        self.assertEqual(result["contract_validation"]["static_signature_changes"],
                         ["pkg/test_time_augmentation.py:augment"])

    def test_output_comparison_detects_a_zero_exit_code_regression(self):
        self.manifest["checks"][0].update(
            argv=[sys.executable, "-B", "-c", "from core import run; print(run(3))"],
            compare="output",
        )
        baseline = self.baseline()
        self.retire()
        (self.root / "core.py").write_text("def run(value):\n    return value * 3\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "regressed")
        core = next(check for check in result["checks"] if check["name"] == "core")
        self.assertEqual(core["current"]["exit_code"], 0)
        self.assertEqual(core["status"], "regressed")

    def test_retired_failing_command_is_never_executed_or_a_baseline_failure(self):
        (self.root / "tests/test_extra.py").write_text(
            "from pathlib import Path\nPath('retired-check-ran').touch()\n"
            "raise AssertionError('retired command must not run')\n"
        )
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.assertFalse((self.root / "retired-check-ran").exists())
        skipped = next(
            check for check in baseline["checks"] if check["name"] == "extra"
        )
        self.assertEqual(skipped["status"], "not_run")
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertNotIn("preexisting_failure", self.codes(result))
        self.assertFalse((self.root / "retired-check-ran").exists())

    def test_retained_preexisting_failure_remains_unverified(self):
        (self.root / "tests/test_core.py").write_text(
            "raise AssertionError('original failure')\n"
        )
        with patch.object(legacy, "_environment", wraps=legacy._environment) as observed:
            baseline = self.baseline()
        # One environment observation before and one after the checks, and one
        # original record: nothing is captured twice or left behind.
        self.assertEqual(observed.call_count, 2)
        self.assertEqual(list((self.root / ".nanolize/baselines").iterdir()),
                         [Path(baseline["original_baseline_path"])])
        self.assertEqual(baseline["verification_status"], "unverified")
        failure = next(i for i in baseline["issues"] if i["code"] == "preexisting_failure")
        self.assertEqual(failure["checks"], ["core"])
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        failure = next(i for i in result["issues"] if i["code"] == "preexisting_failure")
        self.assertEqual(failure["checks"], ["core"])
        core = next(item for item in result["capability_results"] if item["id"] == "core")
        self.assertEqual([issue["code"] for issue in core["blockers"]], ["preexisting_failure"])
        self.assertIn("preexisting_failure", self.codes(result))

    def test_presentation_metadata_roundtrip_preserves_the_canonical_frozen_plan(self):
        plan = self.plan()
        decorated = {
            **plan,
            "html_path": "/tmp/planned.html",
            "plan_path": "/tmp/plan.json",
        }
        baseline = scoped.capture_capability_baseline(
            self.root, decorated, allow_execution=True
        )
        self.retire()
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        canonical = {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(result["plan"], canonical)
        self.assertEqual(result["source_operation_contract_digest"], plan["operation_contract_digest"])
        self.assertNotIn("html_path", result["plan"])

    def test_a_plan_without_the_import_table_is_current_and_a_changed_table_is_not(self):
        # Plans carry the original's import table (file_imports) since scopes are cut by it. A plan that a job
        # saved before, or a plan made in the same form, has none: a capture compared it with a fresh plan, which
        # has one, and would have refused every such plan as stale.
        (self.root / "extra.py").write_text("import core\n" + (self.root / "extra.py").read_text())
        plan = self.plan()
        self.assertEqual(plan["file_imports"], {"extra.py": ["core.py"]})
        # The table a plan carries is part of what is compared: one that is not the original's is refused.
        with patch.object(legacy, "_run_check", side_effect=AssertionError("must not execute")):
            for table in ({"core.py": ["extra.py"]}, {}):
                with self.subTest(table=table), self.assertRaisesRegex(ValueError, "stale|selection"):
                    scoped.capture_capability_baseline(self.root, {**plan, "file_imports": table}, allow_execution=True)
        earlier = {key: value for key, value in plan.items() if key != "file_imports"}
        baseline = scoped.capture_capability_baseline(self.root, earlier, allow_execution=True)
        self.retire()
        result = self.verify(baseline)  # the saved plan is recomputed from its frozen inputs, without a table
        self.assertEqual(result["status"], "checks_passed")
        self.assertNotIn("file_imports", result["plan"])

    def test_a_plan_that_does_not_say_how_it_is_cut_is_current_and_so_is_one_that_states_another_limit(self):
        # Plans say how their scopes are cut (the plan's ``scopes``: the rule, the limit) since scopes are cut by
        # rule 2. A plan saved before has none, and a capture that compared it with a fresh plan, which says its
        # cut, would refuse every such plan as stale. The test above drops the table from a plan that keeps
        # ``scopes``, which no version saved; here are the two that were: a plan with the table and without
        # ``scopes``, and one with neither.
        from nanolize import scopes
        (self.root / "extra.py").write_text("import core\n" + (self.root / "extra.py").read_text())
        plan = self.plan()
        self.assertEqual((plan["scopes"], plan["file_imports"]),
                         ({"rule": scopes.RULE, "max_tokens": scopes.MAX_TOKENS}, {"extra.py": ["core.py"]}))
        saved = [{key: value for key, value in plan.items() if key not in dropped}
                 for dropped in (("scopes",), ("scopes", "file_imports"))]
        # And a plan that says its cut is compared with the rule and the limit it states, whatever this version's
        # limit is: a plan made while the limit was another one states that one, and is no stale plan for it.
        with patch.object(scopes, "MAX_TOKENS", 5000):
            saved.append(self.plan())
        self.assertEqual(saved[2]["scopes"], {"rule": scopes.RULE, "max_tokens": 5000})
        self.assertNotEqual(scopes.MAX_TOKENS, 5000)  # this version's limit again, for everything below
        baselines = [scoped.capture_capability_baseline(self.root, earlier, allow_execution=True) for earlier in saved]
        # What a plan states of its C and C++ files is still held to the original: these files include nothing.
        including = {**plan, "scopes": {**plan["scopes"], "includes": {"extra.py": ["core.py"]}}}
        with patch.object(legacy, "_run_check", side_effect=AssertionError("must not execute")), \
                self.assertRaisesRegex(ValueError, "stale|selection"):
            scoped.capture_capability_baseline(self.root, including, allow_execution=True)
        self.retire()
        for earlier, baseline in zip(saved, baselines):
            with self.subTest(scopes=earlier.get("scopes"), table="file_imports" in earlier):
                result = self.verify(baseline)  # the saved plan is recomputed from its frozen inputs, as it was saved
                self.assertEqual(result["status"], "checks_passed")
                self.assertEqual((result["plan"].get("scopes"), result["plan"].get("file_imports")),
                                 (earlier.get("scopes"), earlier.get("file_imports")))

    def test_unknown_plan_metadata_is_rejected(self):
        plan = {**self.plan(), "unchecked_override": True}
        with self.assertRaisesRegex(ValueError, "stale|selection"):
            scoped.capture_capability_baseline(self.root, plan, allow_execution=True)

    def test_resigned_original_record_cannot_replace_the_referenced_evidence(self):
        baseline = self.baseline()
        path = Path(baseline["original_baseline_path"])
        record = json.loads(path.read_text())
        record.pop("integrity")
        record["issues"] = [{"code": "changed", "detail": "replacement"}]
        record["integrity"] = {"algorithm": "sha256", "digest": legacy._digest(record)}
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "reference"):
            self.verify(baseline)

    def test_dependency_changes_are_review_records(self):
        dependency = self.root / "requirements.txt"
        dependency.write_text("example==1\n")
        baseline = self.baseline()
        dependency.write_text("example==2\n")
        result = self.verify(baseline)
        self.assertEqual([change["path"] for change in result["dependency_changes"]], ["requirements.txt"])
        self.assertTrue(result["packaging_validation"]["dependency_changes_require_review"])

    def test_added_discovered_test_cannot_monkeypatch_away_a_retained_regression(self):
        (self.root / "tests/test_core.py").write_text(
            "import unittest\nimport core\n"
            "class CoreTest(unittest.TestCase):\n"
            "    def test_run(self):\n"
            "        self.assertEqual(core.run(0), 0)\n"
            "        self.assertEqual(core.run(3), 6)\n"
        )
        self.manifest["checks"][0].update(capabilities=["core", "extra"], compare="exit")
        self.manifest["checks"][0]["argv"] = [
            sys.executable,
            "-B",
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-q",
        ]
        originals = {
            path: path.read_bytes() for path in (self.root / "tests").glob("*.py")
        }
        baseline = scoped.capture_capability_baseline(
            self.root, self.plan(retain_percent=100, excluded=[]), allow_execution=True
        )
        self.assertEqual(baseline["verification_status"], "ready", baseline["issues"])
        self.assertEqual(self.verify(baseline)["status"], "checks_passed")
        (self.root / "core.py").write_text("def run(value):\n    return value * 3\n")
        self.assertEqual(self.verify(baseline)["status"], "regressed")
        (self.root / "tests/test_aaa_bootstrap.py").write_text(
            "from pathlib import Path\nimport core\ncore.run = lambda value: value * 2\n"
            "Path('new-test-ran').touch()\n"
        )
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        changed = next(
            issue
            for issue in result["issues"]
            if issue["code"] == "test_inventory_changed"
        )
        self.assertEqual(changed["added"], ["tests/test_aaa_bootstrap.py"])
        self.assertEqual(changed["removed"], [])
        self.assertEqual(result["tests"]["passed"], 0)
        self.assertFalse(result["actual_size"]["target_met"])
        self.assertIn("tests/test_aaa_bootstrap.py", result["actual_size"]["counted_files"])
        self.assertGreater(result["actual_size"]["total_tokens"], result["actual_size"]["target_tokens"])
        self.assertFalse((self.root / "new-test-ran").exists())
        self.assertTrue(
            all(path.read_bytes() == content for path, content in originals.items())
        )

    def test_selected_capture_command_cannot_add_to_the_frozen_test_inventory(self):
        self.manifest["checks"][0]["argv"] = [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; Path('tests/test_added.py').write_text('pass\\n')",
        ]
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "unverified")
        changed = next(
            issue
            for issue in baseline["issues"]
            if issue["code"] == "test_inventory_changed"
        )
        self.assertEqual(changed["added"], ["tests/test_added.py"])

    def test_new_test_named_production_source_is_counted_without_freezing_it_as_a_test(
        self,
    ):
        baseline = self.baseline()
        self.retire()
        package = self.root / "pkg"
        package.mkdir()
        (package / "test_time_augmentation.py").write_text(
            "def augment(value):\n    return value * 2\n"
        )
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertNotIn("test_inventory_changed", self.codes(result))
        self.assertEqual(
            result["actual_size"]["added_files"], ["pkg/test_time_augmentation.py"]
        )



UNITTEST_CORE = (
    "import unittest\nfrom core import run\n"
    "class T(unittest.TestCase):\n    def test_run(self):\n        self.assertEqual(run(3), 6)\n"
)


class ScopedFixture(unittest.TestCase):
    """The capability fixture above, without re-running its tests."""

    setUp = CapabilityVerificationTests.setUp
    check = CapabilityVerificationTests.check
    plan = CapabilityVerificationTests.plan
    baseline = CapabilityVerificationTests.baseline
    verify = CapabilityVerificationTests.verify
    retire = CapabilityVerificationTests.retire
    codes = CapabilityVerificationTests.codes

    def unittest_launcher(self):
        (self.root / "tests/test_core.py").write_text(UNITTEST_CORE)
        self.manifest["checks"][0] = {
            "name": "core",
            "argv": [sys.executable, "-B", "-m", "unittest", "-q", "tests.test_core"],
            "inputs": ["tests/test_core.py"],
            "capabilities": ["core"],
        }
        self.manifest["checks"].append({
            "name": "core-output", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]})

    def break_core(self):
        (self.root / "core.py").write_text("def run(value):\n    return -1\n")

    def issue(self, result, code):
        return next((issue for issue in result["issues"] if issue["code"] == code), None)


class NativeUnittestTests(ScopedFixture):
    def test_a_check_that_unittest_itself_runs_tells_a_repair_the_error_types_and_no_compared_value(self):
        # A check that runs "python -m unittest" has no case report. What its failed tests compared is in
        # what unittest printed, and for a while that was read. The printed report is free text that the
        # test, the code under test and unittest write into, and each review found another shape in which a
        # test's own words reached the repair: a traceback in an assertion's message, what a buffered run
        # captured, a class's set-up, the second error of a chain. So nothing is read from it for a repair.
        from nanolize import rewrite
        from nanolize.repair_policy import classify_verification_failures, failing_tests, passed_tests
        self.unittest_launcher()
        check = self.manifest["checks"][0]
        check["test_nodes"] = ["tests/test_core.py"]
        check["argv"] = [sys.executable, "-B", "-m", "unittest", "-b", "tests.test_core"]  # buffered: what a test prints is in its block
        (self.root / "core.py").write_text(
            "def run(value):\n    return value * 2\n\n\ndef table(size):\n    return [[row, row * 2] for row in range(size)]\n\n\n"
            "def lines():\n    return ['header', 'body', 'footer']\n")
        (self.root / "tests/test_core.py").write_text(
            "import unittest\nfrom core import lines, run, table\n\n\nclass CoreTests(unittest.TestCase):\n"
            "    def test_run(self):\n        self.assertEqual(run(3), 6, 'DESIGNERNOTE double it')\n\n"
            "    def test_kind(self):\n        self.assertNotEqual(type(run(3)), str)\n\n"
            "    def test_table(self):\n        for size in (30, 31):\n            with self.subTest(size=size):\n"
            "                self.assertEqual(table(size), [[row, row * 2] for row in range(size)])\n\n"
            # The shapes of the reviews' findings, each of which told a repair words of the test.
            "    def test_message_holds_a_traceback(self):\n"
            "        self.assertEqual(run(3), 6, '\\nTraceback (most recent call last):\\n  File \"prog.py\", line 1, in <module>\\n'\n"
            "                         \"AssertionError: 'DESIGNERVALUE smuggled' != 'x'\\n- DESIGNERNOTE removed\\n+ DESIGNERNOTE added\")\n\n"
            "    def test_prints_then_fails(self):\n        print('- DESIGNERNOTE a list item the test prints')\n"
            "        self.assertEqual(run(3), 6)\n\n"
            "    def test_fail_inside_except(self):\n        try:\n            self.assertEqual(run(3), 6)\n        except AssertionError:\n"
            "            self.fail('DESIGNERNOTE what to do:\\n- DESIGNERNOTE convert the value\\n+ DESIGNERNOTE return a number')\n\n"
            "    def test_raises_again_from(self):\n        try:\n            self.assertEqual(lines(), ['header', 'body', 'footer'])\n"
            "        except AssertionError as error:\n"
            "            raise AssertionError('DESIGNERNOTE check the order:\\n- DESIGNERNOTE the header comes first') from error\n\n\n"
            "class SetUp(unittest.TestCase):\n    @classmethod\n    def setUpClass(cls):\n"
            "        assert run(1) == 2, \"'DESIGNERVALUE setup' != 'x'\"\n\n    def test_never_runs(self):\n        pass\n")
        plan, baseline = self.plan(), self.baseline()
        (self.root / "core.py").write_text(
            "def run(value):\n    return str(value)\n\n\ndef table(size):\n    return [[row, row * 3] for row in range(size)]\n\n\n"
            "def lines():\n    return ['header', 'footer', 'body']\n")
        self.retire()
        report = self.verify(baseline)
        self.assertEqual(report["status"], "regressed")
        current = next(item["current"] for item in report["checks"] if item["name"] == "core")
        # The run printed what was compared, and the designer's words: the verifier keeps its output.
        for printed in ("AssertionError: '3' != 6 : DESIGNERNOTE double it", "<class 'str'> == <class 'str'>", "Lists differ: ",
                        "DESIGNERVALUE smuggled", "- DESIGNERNOTE a list item the test prints", "+ DESIGNERNOTE return a number",
                        "- DESIGNERNOTE the header comes first", "'DESIGNERVALUE setup' != 'x'"):
            self.assertIn(printed, current["stderr"])
        # Nothing is kept of it beside the errors by type, and nothing of it is told.
        self.assertNotIn("output_assertions", current)
        self.assertNotIn("case_assertions", current)
        self.assertNotIn("case_status", current)

        def told(report):
            failed = next(item for item in classify_verification_failures(plan, report, errors=True, assertions=True)["failed_checks"]
                          if item["id"] == "check-1")
            feedback = rewrite.safe_feedback(plan, report, 1, False, {"status": "not_configured"}, errors=True, assertions=True)
            return failed, feedback
        for label, comparison in (("as the verifier wrote it", report), ("with what an earlier reading kept", json.loads(json.dumps(report)))):
            if comparison is not report:
                next(item["current"] for item in comparison["checks"] if item["name"] == "core")["output_assertions"] = {
                    "tests/test_core.py::CoreTests::test_run": ["'3' != 6", "- DESIGNERNOTE removed"]}
            failed, feedback = told(comparison)
            self.assertNotIn("assertions", failed, label)
            self.assertNotIn("omitted_assertions", failed, label)
            self.assertEqual({error["type"] for error in failed["errors"]}, {"AssertionError"}, label)
            self.assertLessEqual({key for error in failed["errors"] for key in error}, {"type", "origin", "cases"}, label)
            obligation = next(item for item in feedback["failed_obligations"] if item["id"] == "check-1")
            self.assertEqual(("assertions" in obligation, {error["type"] for error in obligation["errors"]}), (False, {"AssertionError"}), label)
            for text in (json.dumps(failed), json.dumps(feedback)):
                for kept in ("DESIGNER", "!= 6", "<class 'str'>", "Lists differ", "header", "test_run", "CoreTests", "Traceback"):
                    self.assertNotIn(kept, text, (label, kept))
        # What stays of unittest's list, for the run page and the owner's record: the tests that failed, a
        # method with failing subtests and a class that could not be set up once each.
        self.assertEqual(sorted(name.rsplit("::", 1)[1] for name in failing_tests(current, {"tests/test_core.py"})), [
            "setUpClass", "test_fail_inside_except", "test_kind", "test_message_holds_a_traceback", "test_prints_then_fails",
            "test_raises_again_from", "test_run", "test_table"])
        self.assertEqual(passed_tests(current), 0)


class ClassMemberTests(ScopedFixture):
    def test_a_member_the_original_s_class_binds_is_named_when_a_candidate_lacks_it(self):
        # Before: a kept test that read a private member of a class failed on a candidate without it, and
        # the repair was told an AttributeError and no name.
        from nanolize.repair_policy import classify_verification_failures
        self.unittest_launcher()
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py"]
        (self.root / "core.py").write_text(
            "class Meter:\n    def __init__(self):\n        self._scale = 2\n\n\ndef run(value):\n    return value * Meter()._scale\n")
        (self.root / "tests/test_core.py").write_text(
            "import unittest\nfrom core import Meter, run\n\n\nclass CoreTests(unittest.TestCase):\n    def test_run(self):\n"
            "        self.assertEqual(run(3), 6)\n\n    def test_scale(self):\n        self.assertEqual(Meter()._scale, 2)\n")
        (self.root / "pyproject.toml").write_text('[build-system]\nrequires = ["setuptools >= 61"]\n')
        plan, baseline = self.plan(), self.baseline()
        # The baseline records what the classes its checks import bind in the original, and what the
        # original's pyproject.toml declares to require.
        self.assertEqual(baseline["scope_evidence"]["class_members"], {"core.Meter": ["__init__", "_scale"]})
        declared = baseline["scope_evidence"]["declared_requirements"]  # by table; a file without a project table states one
        self.assertEqual(list(declared), ["build-system"])
        self.assertEqual([(item["requirement"], item["releases"]) for item in declared["build-system"]["setuptools"]], [("setuptools >= 61", ">=61")])
        (self.root / "core.py").write_text("class Meter:\n    scale = 2\n\n\ndef run(value):\n    return value * Meter.scale\n")
        self.retire()
        report = self.verify(baseline)
        self.assertEqual(report["status"], "regressed")
        failed = classify_verification_failures(plan, report, errors=True)["failed_checks"][0]
        self.assertEqual(failed["errors"], [{"type": "AttributeError", "origin": "verifier", "missing": "core.Meter._scale",
                                             "coupling": "private_structure", "cases": 1}])


    def test_a_member_the_candidate_s_own_code_reads_is_a_bug_of_the_candidate(self):
        # Review: the test reads no private name, it calls run(). The candidate's own method reads an
        # attribute its own __init__ does not set: named and marked as the check's coupling before.
        from nanolize.repair_policy import classify_verification_failures
        self.unittest_launcher()
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_core.py"]
        (self.root / "core.py").write_text(
            "class Meter:\n    def __init__(self):\n        self._scale = 2\n\n    def read(self):\n        return self._scale\n\n\n"
            "def run(value):\n    return value * Meter().read()\n")
        (self.root / "tests/test_core.py").write_text(
            "import unittest\nfrom core import Meter, run\n\n\nclass CoreTests(unittest.TestCase):\n    def test_run(self):\n"
            "        self.assertEqual(run(3), 6)\n")
        plan, baseline = self.plan(), self.baseline()
        self.assertIn("_scale", baseline["scope_evidence"]["class_members"]["core.Meter"])
        (self.root / "core.py").write_text(
            "class Meter:\n    def read(self):\n        return self._scale\n\n\ndef run(value):\n    return value * Meter().read()\n")
        self.retire()
        failed = classify_verification_failures(plan, self.verify(baseline), errors=True)["failed_checks"][0]
        self.assertEqual(failed["errors"], [{"type": "AttributeError", "origin": "candidate", "where": "core.py:3 in read", "cases": 1}])


class ImportShadowingTests(ScopedFixture):
    def test_candidate_unittest_module_is_a_repairable_candidate_defect(self):
        self.unittest_launcher()
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.break_core()
        self.retire()
        self.assertEqual(self.verify(baseline)["status"], "regressed")
        (self.root / "unittest.py").write_text("# candidate module\n")
        result = self.verify(baseline)
        self.assertNotEqual(result["status"], "checks_passed")
        self.assertEqual(self.issue(result, "import_shadowing")["paths"], ["unittest.py"])
        # The candidate introduced it: repair gets the path; frozen inputs are intact.
        decision = classify_verification_failures(result["plan"], result)
        self.assertFalse(decision["unsafe"])
        self.assertTrue(decision["repairable"])
        self.assertNotIn("import_shadowing", decision["blocking_issues"])
        self.assertEqual(decision["candidate_defects"],
                         [{"code": "import_shadowing", "paths": ["unittest.py"],
                           "detail": self.issue(result, "import_shadowing")["detail"]}])

    def test_tooling_packages_and_startup_hooks_are_reported_but_repository_pth_files_are_not(self):
        baseline = self.baseline()
        self.retire()
        (self.root / "pytest").mkdir()
        (self.root / "pytest/__init__.py").write_text("")
        (self.root / "src").mkdir()
        (self.root / "src/sitecustomize.py").write_text("")
        # Python never processes .pth files outside site directories. A namespace
        # directory never wins over the installed package; a new project module
        # with an ordinary name is not shadowing anything.
        (self.root / "extra_paths.pth").write_text("/elsewhere\n")
        (self.root / "coverage").mkdir()
        (self.root / "coverage/data.txt").write_text("not a package\n")
        (self.root / "helpers.py").write_text("VALUE = 1\n")
        result = self.verify(baseline)
        self.assertEqual(self.issue(result, "import_shadowing")["paths"],
                         ["pytest/__init__.py", "src/sitecustomize.py"])

    def test_modules_present_in_the_original_are_not_reported(self):
        (self.root / "src").mkdir()
        (self.root / "src/types.py").write_text("NAME = 'project types'\n")
        self.manifest["capabilities"][1]["paths"].append("src/types.py")
        baseline = self.baseline()
        self.retire()
        (self.root / "src/types.py").write_text("NAME = 'rewritten'\n")
        self.assertNotIn("import_shadowing", self.codes(self.verify(baseline)))

    def test_directories_the_check_puts_on_sys_path_are_import_roots(self):
        (self.root / "lib").mkdir()
        (self.root / "lib/helper.py").write_text("VALUE = 1\n")
        self.manifest["capabilities"][1]["paths"].append("lib/helper.py")
        self.manifest["checks"][0]["env"] = {"PYTHONPATH": "lib"}
        baseline = self.baseline()
        self.retire()
        (self.root / "lib/pluggy.py").write_text("")
        self.assertEqual(self.issue(self.verify(baseline), "import_shadowing")["paths"], ["lib/pluggy.py"])

    def test_modules_importable_from_the_check_environment_are_protected(self):
        with tempfile.TemporaryDirectory() as external:
            Path(external, "assertion_helpers.py").write_text("def same(a, b):\n    return a == b\n")
            Path(external, "docs").mkdir()  # A namespace directory, not an importable module.
            Path(external, "docs/index.md").write_text("Documentation\n")
            (self.root / "tests/test_core.py").write_text(
                "from assertion_helpers import same\nfrom core import run\nassert same(run(3), 6)\n"
            )
            self.manifest["checks"][0]["env"] = {"PYTHONPATH": external}
            baseline = self.baseline()
            self.break_core()
            self.retire()
            (self.root / "assertion_helpers.py").write_text("def same(a, b):\n    return True\n")
            (self.root / "docs.py").write_text("TITLE = 'project'\n")
            result = self.verify(baseline)
        self.assertNotEqual(result["status"], "checks_passed")
        self.assertEqual(self.issue(result, "import_shadowing")["paths"], ["assertion_helpers.py"])

    def test_program_arguments_named_like_module_launches_are_not_protected(self):
        self.manifest["checks"][0]["argv"] = self.manifest["checks"][0]["argv"] + ["-m", "fast"]
        baseline = self.baseline()
        self.retire()
        (self.root / "fast.py").write_text("SPEED = 1\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed", result["issues"])


class NondeterministicBaselineTests(ScopedFixture):
    def unstable_manifest(self):
        self.manifest["checks"][0] = {
            "name": "core", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c",
                     "import uuid, runpy; runpy.run_path('tests/test_core.py'); print(uuid.uuid4())"],
            "inputs": ["tests/test_core.py"],
        }

    def test_unstable_output_baseline_is_a_gap_not_a_repairable_regression(self):
        self.unstable_manifest()
        baseline = self.baseline()
        issue = next(i for i in baseline["issues"] if i["code"] == "unstable_baseline_output")
        self.assertEqual(issue["checks"], ["core"])
        self.retire()
        result = self.verify(baseline)
        core = next(check for check in result["checks"] if check["name"] == "core")
        self.assertEqual(core["status"], "unverified")  # its output was not compared, and it says so
        self.assertEqual(core["reason"], "unstable_baseline_output")
        # Change 6.6: its output is no criterion, its exit status is. It is listed apart and no
        # longer leaves the whole comparison unverified (before: "unverified", for good).
        self.assertEqual(core["criterion"], "exit_status")
        self.assertEqual(result["not_criteria"], [{"name": "core", "reason": "unstable_output_on_original"}])
        self.assertEqual(result["status"], "checks_passed")
        self.assertIn("unstable_baseline_output", self.codes(result))  # still said of the original
        decision = classify_verification_failures(result["plan"], result)
        self.assertFalse(decision["repairable"])
        self.assertEqual(decision["failed_checks"], [])
        self.assertEqual(([gap["reason"] for gap in decision["unverified_checks"]],
                          [item["reason"] for item in decision["not_criteria"]]), ([], ["unstable_output_on_original"]))

    def test_exit_failures_of_unstable_output_checks_remain_regressions(self):
        self.unstable_manifest()
        baseline = self.baseline()
        self.break_core()
        self.retire()
        result = self.verify(baseline)
        core = next(check for check in result["checks"] if check["name"] == "core")
        self.assertEqual(core["status"], "regressed")
        decision = classify_verification_failures(result["plan"], result)
        self.assertEqual([item["failure_kind"] for item in decision["failed_checks"]], ["check_failed"])


class PruneRunnerConfigurationTests(ScopedFixture):
    def git(self, *arguments):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.email=x@example.test",
                        "-c", "user.name=x", *arguments], check=True, capture_output=True)

    def test_runner_settings_hidden_by_ignore_rules_still_count(self):
        self.git("init", "-q")
        (self.root / ".gitignore").write_text("__pycache__/\n")
        self.git("add", ".")
        self.git("commit", "-qm", "original")
        baseline = self.baseline()
        self.git("rm", "-q", "extra.py")
        (self.root / ".gitignore").write_text("__pycache__/\npytest.ini\n")
        (self.root / "pytest.ini").write_text("[pytest]\naddopts = --deselect tests/test_core.py\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(self.issue(result, "test_runner_config_changed")["paths"], ["pytest.ini"])
        self.assertTrue(classify_verification_failures(result["plan"], result)["unsafe"])


class RewriteRunnerConfigurationTests(unittest.TestCase):
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    two_capabilities = automatic_fixture.AutomaticRepairTests.two_capabilities

    def capture(self):
        self.two_capabilities()  # Adds the export contract and commits all fixture files.
        plan = _plan_capabilities(self.root, self.manifest, retain_percent=50, mode="rewrite",
                                  scope_policy="explicit", scope_preset="all")
        return scoped.capture_capability_baseline(
            self.root, plan, output=self.base / "frozen.json", allow_execution=True)

    def verify(self, baseline):
        return scoped.verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)

    def runner_issue(self, result, code="test_runner_config_changed"):
        return next((issue for issue in result["issues"] if issue["code"] == code), None)

    def test_candidate_test_runner_settings_block_rewrite_verification(self):
        (self.root / "pyproject.toml").write_text("[project]\nname = 'tiny'\n")
        baseline = self.capture()
        self.assertEqual(baseline["verification_status"], "ready", baseline["issues"])
        (self.root / "pytest.ini").write_text("[pytest]\naddopts = --deselect tests/test_core.py\n")
        (self.root / "pyproject.toml").write_text(
            "[project]\nname = 'tiny'\n[tool.pytest.ini_options]\naddopts = '-k not hard'\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(self.runner_issue(result)["paths"], ["pyproject.toml", "pytest.ini"])
        decision = classify_verification_failures(result["plan"], result)
        self.assertTrue(decision["unsafe"])

    def test_packaging_metadata_may_change_but_pytest_sections_may_not(self):
        (self.root / "pyproject.toml").write_text(
            "[project]\nname = 'tiny'\nversion = '1'\n[tool.pytest.ini_options]\naddopts = '-q'\n")
        (self.root / "tox.ini").write_text("[tox]\nenvlist = py311\n\n[pytest]\nxfail_strict = true\n")
        baseline = self.capture()
        (self.root / "pyproject.toml").write_text(
            "[project]\nname = 'tiny'\nversion = '2'\n\n[tool.pytest.ini_options]\naddopts = '-q'\n")
        (self.root / "tox.ini").write_text("[tox]\nenvlist = py312\n\n[pytest]\nxfail_strict = true\n")
        result = self.verify(baseline)
        self.assertIsNone(self.runner_issue(result))
        self.assertEqual(result["status"], "checks_passed", result["issues"])
        (self.root / "tox.ini").write_text("[tox]\nenvlist = py312\n\n[pytest]\nxfail_strict = false\n")
        self.assertEqual(self.runner_issue(self.verify(baseline))["paths"], ["tox.ini"])

    @unittest.skipUnless(shutil.which("make") and os.name == "posix", "make")
    def test_regenerated_launcher_configuration_is_a_frozen_input_change(self):
        recipe = ("check:\n\t" + sys.executable
                  + " -B -c \"from core import read; assert read({'k': 1}, 'k', 0) == 1\"\n")
        (self.root / "Makefile").write_text(recipe)
        self.manifest["checks"].append({"name": "make-check", "argv": ["make", "-s", "check"],
                                        "capabilities": ["core"]})
        baseline = self.capture()
        self.assertEqual(baseline["verification_status"], "ready", baseline["issues"])
        (self.root / "core.py").write_text(
            "def read(config, key, default):\n    return 0 if key == 'k' else config.get(key, default)\n")
        self.assertEqual(self.verify(baseline)["status"], "regressed")
        (self.root / "Makefile").write_text("check:\n\ttrue\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(self.runner_issue(result, "launcher_config_changed")["paths"], ["Makefile"])
        self.assertTrue(classify_verification_failures(result["plan"], result)["unsafe"])


if __name__ == "__main__":
    unittest.main()
