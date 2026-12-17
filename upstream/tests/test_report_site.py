# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Post-rewrite reports retain scope, source identity and unknown mappings."""
import contextlib
import copy
import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from nanolize.capabilities import plan_capabilities
from nanolize.capability_verification import capture_capability_baseline, verify_capability_scope
from nanolize.cli import main
from nanolize.obligations import build_obligation_ledger
from nanolize.public_view import render_public_preview
from nanolize.report_site import build_report_data, write_report_site
from nanolize.viewer import write_capability_view
from test_public_view import EXPIRY, PERFORMANCE_PRIVATE, embedded_payload, performance_record, performance_summary

DROP = object()  # ReportSiteTests.with_check: the field is taken away


class ReportSiteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-report-site-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "candidate"
        self.root.mkdir()
        (self.root / "old_core.py").write_text("# original explanation\n" * 10 + "def value():\n    return 7\n")
        (self.root / "api.py").write_text("from old_core import value\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/check.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).parents[1]))\n"
            "from api import value\nassert value() == 7\nprint(value())\n"
        )
        (self.root / "fixture.bin").write_bytes(b"frozen data")
        self.manifest = {
            "schema_version": 1, "name": "Example engine", "goal": "Retain the public result",
            "capabilities": [
                {"id": "app", "label": "Application", "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True,
                 "paths": ["api.py", "old_core.py"], "features": [{"id": "call", "label": "Return value"}]},
                {"id": "shared", "label": "Shared helper", "parent": "app", "paths": ["old_core.py"]},
            ],
            "checks": [{"name": "value", "argv": [sys.executable, "-B", "tests/check.py"],
                        "capabilities": ["core", "shared"], "compare": "output",
                        "inputs": ["tests/check.py", "fixture.bin"]}],
        }
        self.mapping = {"schema_version": 1, "capabilities": {
            "core": ["api.py", "compact.py"], "shared": ["compact.py"],
        }, "check_targets": {"value": ["core"]}}

    def verify(self, *, rewrite=True, initial=7, final=7, checks=True, legacy=False):
        if initial != 7:
            (self.root / "old_core.py").write_text("def value():\n    return " + str(initial) + "\n")
        manifest = copy.deepcopy(self.manifest)
        if not checks:
            manifest["checks"] = []
        # Historic evidence may have no runnable checks; delivery must still
        # represent it as unknown. New rewrite capture correctly rejects it, so
        # readiness is bypassed to reproduce such a record.
        plan = plan_capabilities(self.root, manifest, 50 if checks and not legacy else 100, scope_preset="all")
        with (patch("nanolize.execution_readiness.require_execution_readiness") if legacy or not checks
              else contextlib.nullcontext()):
            baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        if rewrite:
            (self.root / "old_core.py").unlink()
            (self.root / "api.py").write_text("from compact import value\n")
            (self.root / "compact.py").write_text("def value():\n    return " + str(final) + "\n")
        elif final != initial:
            (self.root / "old_core.py").write_text("def value():\n    return " + str(final) + "\n")
        return verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)

    def test_token_report_counts_global_configuration_and_keeps_module_source_separate(self):
        (self.root / "settings.toml").write_text("mode = 'old'\n")
        verification = self.verify()
        report = build_report_data(self.root, verification, mapping=self.mapping)
        size = report["summary"]["code_size"]
        self.assertEqual(size["metric"], "tokens")
        self.assertEqual(size["after"], verification["actual_size"]["total_tokens"])
        self.assertEqual(report["binding"]["candidate_code_size_sha256"], verification["actual_size"]["measurement_sha256"])
        self.assertEqual(size["after"], size["source_after"] + size["configuration_after"])
        self.assertGreater(size["configuration_after"], 0)
        nodes = {node["id"]: node for node in report["nodes"]}
        self.assertEqual(nodes["app"]["tokens"]["after"], size["source_after"])
        self.assertEqual(nodes["core"]["tokens"]["after"], size["source_after"])
        self.assertEqual(report["summary"]["after"], 3)  # LOC is still explicitly informational.
        unmapped = build_report_data(self.root, verification)
        self.assertTrue(all(node["tokens"]["after"] is None for node in unmapped["nodes"]))
        self.assertNotIn("excluded_files", json.dumps(report))

    def test_functionality_first_report_keeps_separate_objectives_and_private_recovery_paths(self):
        verification = self.verify()
        verification["rewrite_progress"] = {
            "priority": "functionality_first", "behavior_acceptance": "passed",
            "size_acceptance": verification["budget_status"], "author_attempts": 3,
            "repair_attempts": 1, "optimization_attempts": 1, "restorations": 1,
            "rejected_attempts": 2, "failed_optimizations": 1, "stop_reason": "attempt_limit_reached",
            "max_optimization_attempts": 3, "accepted_candidate_available": True,
            "archive": "/PRIVATE/accepted", "files": ["PRIVATE_SOURCE.py"],
        }
        report = build_report_data(self.root, verification, mapping=self.mapping)
        progress = report["rewrite_progress"]
        self.assertEqual(progress["behavior_acceptance"], "passed")
        self.assertEqual(progress["size_acceptance"], verification["budget_status"])
        self.assertEqual(progress["restorations"], 1)
        # Before: the public report dropped why repair stopped and what it rejected.
        self.assertEqual((progress["stop_reason"], progress["rejected_attempts"], progress["failed_optimizations"]),
                         ("attempt_limit_reached", 2, 1))
        self.assertNotIn("PRIVATE", json.dumps(report))
        verification["rewrite_progress"]["stop_reason"] = "/PRIVATE/reason"
        with self.assertRaisesRegex(ValueError, "stop reason"):
            build_report_data(self.root, verification, mapping=self.mapping)
        verification["rewrite_progress"]["stop_reason"] = None
        verification["verification_scope"] = "targeted"
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            build_report_data(self.root, verification, mapping=self.mapping)

    PASSED = {"priority": "functionality_first", "behavior_acceptance": "passed", "author_attempts": 1,
              "repair_attempts": 0, "optimization_attempts": 0, "restorations": 0, "rejected_attempts": 0,
              "failed_optimizations": 0, "stop_reason": None, "max_optimization_attempts": 0,
              "accepted_candidate_available": True}

    def test_a_check_the_original_itself_fails_is_no_criterion_of_the_report_either(self):
        # Before: the report asked every retained check to have passed, while a job judges its candidate by
        # the checks that are criteria (repair_policy.criteria). A job with one check the original fails
        # accepted its candidate on the others, and its delivery report was refused: "Behavior acceptance
        # requires full passing comparison evidence".
        from nanolize.rewrite_stages import checks_accepted
        self.manifest["checks"].append({"name": "broken", "argv": [sys.executable, "-B", "-c", "raise SystemExit(3)"],
                                        "capabilities": ["core"], "compare": "exit"})
        verification = self.verify()
        self.assertEqual((verification["status"], verification["not_criteria"]),
                         ("checks_passed", [{"name": "broken", "reason": "failed_on_original"}]))
        self.assertTrue(checks_accepted(verification["plan"], verification, True, {"status": "not_configured"}))
        verification["rewrite_progress"] = {**self.PASSED, "size_acceptance": verification["budget_status"]}
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertEqual(report["rewrite_progress"]["behavior_acceptance"], "passed")
        # The check is shown as what it is: no pass, and no criterion, with the reason.
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertEqual({check["name"]: (check["status"], check["baseline_status"], check.get("not_criterion"))
                          for check in core["validation"]["checks"]},
                         {"value": ("passed", "passed", None), "broken": ("preexisting_failure", "failed", "failed_on_original")})
        self.assertNotEqual(core["validation"]["status"], "verified")
        # The criterion beside it has to have passed.
        forged = copy.deepcopy(verification)
        next(check for check in forged["checks"] if check["name"] == "value").update(status="regressed")
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            build_report_data(self.root, forged, mapping=self.mapping)
        # Review (8b): the report asked less than the job. A check recorded as passed with no run on
        # the original behind it is unverified to the job (original_baseline_not_passed), which accepts
        # no candidate beside it; the report was made all the same, the other check being no criterion.
        unobserved = copy.deepcopy(verification)
        value = next(check for check in unobserved["checks"] if check["name"] == "value")
        del value["baseline"], value["current"]
        self.assertEqual(self.judged(unobserved), (False, False))
        # So with evidence a check changed after it was frozen (the job: unsafe, no result of it is evidence).
        changed = copy.deepcopy(verification)
        changed["issues"] = [*changed["issues"], {"code": "verification_inputs_changed", "message": "", "paths": []}]
        self.assertEqual(self.judged(changed), (False, False))
        self.assertEqual(self.judged(verification), (True, True))

    def judged(self, verification):
        """(whether the job's own rule accepts a candidate on this comparison, whether a report is made
        of it when its progress states behavior acceptance). No report is made where the job's rule
        does not accept; and one is made where it accepts, of every record whose checks are in a
        status a comparison leaves them in."""
        from nanolize.rewrite_stages import checks_accepted
        job = checks_accepted(verification["plan"], verification, True, {"status": "not_run"})  # no installation is given here
        try:
            build_report_data(self.root, {**verification, "rewrite_progress": {
                **self.PASSED, "size_acceptance": verification["budget_status"]}}, mapping=self.mapping)
        except ValueError as error:
            self.assertIn("full passing comparison", str(error))
            return job, False
        return job, True

    def test_a_report_is_held_to_the_rule_by_which_its_job_accepts_a_candidate(self):
        # Review: the report read the criteria with the job's function and then asked less of them than the
        # job does, and its texts said that no mark sets a check aside. What sets one aside is what the
        # job's classification reads of the record, and the report now asks the job's own question.
        self.manifest["checks"].append({"name": "second", "argv": [sys.executable, "-B", "-c", "print(1)"],
                                        "capabilities": ["core"], "compare": "exit"})
        honest = self.verify()
        self.assertEqual((honest["status"], honest["not_criteria"], self.judged(honest)), ("checks_passed", [], (True, True)))
        # (8) Two criteria, one regressed, and a status that says otherwise: the runs decide.
        regressed = copy.deepcopy(honest)
        value = next(check for check in regressed["checks"] if check["name"] == "value")
        value.update(status="regressed", current={**value["current"], "status": "failed", "exit_code": 1})
        self.assertEqual(self.judged(regressed), (False, False))
        # (9) The record lists that check as flaky on the original. A check the original does not pass the
        # same way twice is no criterion whatever the candidate did, and a record that dropped the
        # baseline's stability says it in this list (repair_policy.classify_verification_failures): the
        # job's rule accepts the candidate on the other check. But no comparison leaves such a check
        # regressed (it leaves it unverified, whatever the candidate did: the flaky test below), and the
        # page of this record would state acceptance beside a check that regressed, which a page that is
        # previewed is refused for (third review). What cannot be previewed again is not published.
        listed = {**copy.deepcopy(regressed), "not_criteria": [{"name": "value", "reason": "flaky_on_original"}]}
        self.assertEqual(self.judged(listed), (True, False))
        # (10) The same said by an issue of the baseline that names the check.
        named = {**copy.deepcopy(regressed), "issues": [{"code": "flaky_baseline_check", "checks": ["value"]}]}
        self.assertEqual(self.judged(named), (True, False))
        # In the status a comparison leaves it in, the listed check is set aside and shown as no criterion.
        unverified = copy.deepcopy(listed)
        next(check for check in unverified["checks"] if check["name"] == "value").update(status="unverified", reason="flaky_baseline_check")
        self.assertEqual(self.judged(unverified), (True, True))
        report = build_report_data(self.root, {**unverified, "rewrite_progress": {
            **self.PASSED, "size_acceptance": unverified["budget_status"]}}, mapping=self.mapping)
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in core["validation"]["checks"]},
                         {"value": ("unverified", "flaky_on_original"), "second": ("passed", None)})
        # That the original fails a check, or could not run it here, is read from its run on the original
        # alone: the list sets no check aside for that, nor a check that failed for its output.
        for reason in ("failed_on_original", "excluded_cannot_run_here", "unstable_output_on_original",
                       "unstable_cases_on_original"):
            with self.subTest(listed_as=reason):
                self.assertEqual(self.judged({**copy.deepcopy(regressed), "not_criteria": [{"name": "value", "reason": reason}]}),
                                 (False, False))
        # Nor does the mark on the check itself (what a comparison writes beside its status).
        value["criterion"] = False
        self.assertEqual(self.judged(regressed), (False, False))

    def test_a_job_with_a_check_that_is_flaky_on_the_original_and_fails_on_the_candidate_gets_its_report(self):
        # The check passes when it is first run and fails every time after: the original's repeated run
        # (a check whose output is compared is run twice there) differs from its first, and the
        # candidate's run fails. It counts its runs beside the tree, which only a check that runs as the
        # account can.
        counter = self.base / "runs"
        script = (f"from pathlib import Path; p = Path({str(counter)!r}); "
                  "n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n)); raise SystemExit(0 if n == 1 else 1)")
        self.manifest["checks"].append({"name": "flaky", "argv": [sys.executable, "-B", "-c", script], "sandbox": "none",
                                        "capabilities": ["core"], "compare": "output"})
        verification = self.verify()
        self.assertEqual((verification["status"], verification["not_criteria"]),
                         ("checks_passed", [{"name": "flaky", "reason": "flaky_on_original"}]))
        flaky = next(check for check in verification["checks"] if check["name"] == "flaky")
        self.assertEqual((flaky["current"]["status"], flaky["current"]["exit_code"]), ("failed", 1))
        self.assertEqual(self.judged(verification), (True, True))
        report = build_report_data(self.root, {**verification, "rewrite_progress": {
            **self.PASSED, "size_acceptance": verification["budget_status"]}}, mapping=self.mapping)
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertEqual({check["name"]: check.get("not_criterion") for check in core["validation"]["checks"]},
                         {"value": None, "flaky": "flaky_on_original"})
        # Its report page is previewed, the check set aside in the status the comparison left it in.
        self.accepted_page(verification)
        preview, shown = self.previewed(self.base / "site/index.html")
        self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in shown["checks"]},
                         {"value": ("passed", None), "flaky": ("unverified", "flaky_on_original")})
        (self.base / "public.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "public.html")[1], shown)

    def test_behavior_acceptance_needs_a_check_that_is_a_criterion(self):
        # Every retained check fails on the original: nothing judged the candidate, whatever its progress says.
        verification = self.verify(initial=9, final=9)
        self.assertEqual(verification["not_criteria"], [{"name": "value", "reason": "failed_on_original"}])
        verification["rewrite_progress"] = {**self.PASSED, "size_acceptance": verification["budget_status"]}
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            build_report_data(self.root, verification, mapping=self.mapping)
        verification["rewrite_progress"]["behavior_acceptance"] = "not_established"
        self.assertEqual(build_report_data(self.root, verification, mapping=self.mapping)["rewrite_progress"]["behavior_acceptance"],
                         "not_established")

    def previewed(self, page):
        """A public preview made of ``page`` (a report site's index.html, the owner's result page, a
        preview): (its bytes, the verification it shows)."""
        from nanolize.public_view import render_public_preview
        preview = render_public_preview(page, EXPIRY)
        return preview, embedded_payload(preview)["verification"]

    def page_of(self, plan, verification, name):
        """A page that shows ``verification`` (a published one, changed by hand) under the published ``plan``."""
        from nanolize.viewer import write_capability_view
        path = self.base / (name + ".html")
        write_capability_view(plan, path, verification)
        return path

    def test_a_page_that_is_already_public_is_previewed_again_whatever_acceptance_it_states(self):
        # Second review: since a report that states behavior acceptance is held to its job's own
        # acceptance, a page that is already the public projection was refused: it has no plan and no
        # run of a check, which are not published, so the job's rule found every check unobserved on
        # the original. That was the report page of every job that accepted its candidate, and every
        # preview previewed again; before, a published page could be shared again.
        from nanolize import execution
        from nanolize.viewer import write_capability_view
        verification = self.verify()
        stated = {"passed": "passed", "not established": "not_established", "nothing": None}
        for case, acceptance in stated.items():
            record = dict(verification) if acceptance is None else {**verification, "rewrite_progress": {
                **self.PASSED, "behavior_acceptance": acceptance, "size_acceptance": verification["budget_status"]}}
            site = self.base / ("site-" + case.replace(" ", "-"))
            write_report_site(self.root, record, site, mapping=self.mapping)
            page = embedded_payload((site / "index.html").read_text())["verification"]
            with self.subTest(the_report_page_states=case):
                # The page holds the projection: no plan, and of a check its status without its runs.
                self.assertNotIn("plan", page)
                self.assertFalse({"baseline", "current"} & set().union(*page["checks"]))
                _, shown = self.previewed(site / "index.html")
                self.assertEqual((shown.get("rewrite_progress") or {}).get("behavior_acceptance"), acceptance)
                self.assertEqual(shown["checks"], page["checks"])  # the projection reads what it writes
        # The owner's private result page carries the plan and the runs: its preview is held to the job's
        # rule, and that preview, which carries neither, is previewed again.
        private = self.base / "result.html"
        write_capability_view(verification["plan"], private, {
            **verification, "rewrite_progress": {**self.PASSED, "size_acceptance": verification["budget_status"]},
            "installation_evidence": execution._installation_summary({"status": "not_configured"})})
        preview, shown = self.previewed(private)
        self.assertEqual(shown["rewrite_progress"]["behavior_acceptance"], "passed")
        public = self.base / "public.html"
        public.write_bytes(preview)
        self.assertEqual(self.previewed(public)[1], shown)

    def accepted_page(self, verification, name="site"):
        """The report site of a job that accepted its candidate on ``verification``: (the plan its page
        shows, the verification its page holds, the comparison with the progress that states acceptance)."""
        accepted = {**verification, "rewrite_progress": {**self.PASSED, "size_acceptance": verification["budget_status"]}}
        write_report_site(self.root, accepted, self.base / name, mapping=self.mapping)
        payload = embedded_payload((self.base / name / "index.html").read_text())
        return payload["plan"], payload["verification"], accepted

    @staticmethod
    def with_check(record, name, **fields):
        """``record`` with the fields of its check ``name`` set (DROP takes one away)."""
        return {**record, "checks": [{key: value for key, value in {**check, **fields}.items() if value is not DROP}
                                     if check["name"] == name else check for check in record["checks"]]}

    def test_a_pages_mark_sets_a_check_aside_only_in_a_status_a_comparison_leaves_such_a_check_in(self):
        # Third review: a page's mark set a check aside whatever its status. A page whose check says
        # regressed, failed or not_run beside "no criterion" was published as accepted, and so was a
        # job's own record with a regressed criterion once the mark was put on it and its plan or a run
        # taken away: what was refused before reports were held to the job's rule, and what the texts
        # of the page rule say is refused.
        self.manifest["checks"].append({"name": "second", "argv": [sys.executable, "-B", "-c", "print(1)"],
                                        "capabilities": ["core"], "compare": "exit"})
        verification = self.verify()
        plan, page, accepted = self.accepted_page(verification)
        own, with_check = verification["plan"], self.with_check
        rows = {}
        for mark in ("failed_on_original", "flaky_on_original", "unstable_cases_on_original", "excluded_cannot_run_here"):
            rows["page: a criterion regressed, marked " + mark] = plan, with_check(page, "second", status="regressed", not_criterion=mark)
        for status in ("failed", "not_run"):
            rows["page: a criterion " + status + ", marked failed_on_original"] = plan, with_check(
                page, "second", status=status, not_criterion="failed_on_original")
        second = next(check for check in accepted["checks"] if check["name"] == "second")
        regressed = with_check(accepted, "second", status="regressed", current={**second["current"], "status": "failed", "exit_code": 1})
        for mark in ("failed_on_original", "flaky_on_original"):
            marked = with_check(regressed, "second", not_criterion=mark)
            rows["the job's record, regressed and marked " + mark + ", without its plan"] = own, {
                key: value for key, value in marked.items() if key != "plan"}
            rows["the job's record, regressed and marked " + mark + ", without a run"] = own, with_check(marked, "value", baseline=DROP)
        for label, value in (("{}", {}), ("[]", []), ("text", "text"), ("None", None), ("{manifest: []}", {"manifest": []})):
            rows["the job's record, regressed and marked, plan = " + label] = own, {
                **with_check(regressed, "second", not_criterion="failed_on_original"), "plan": value}
        rows["one check with its runs, the other without them, regressed and marked"] = own, with_check(
            accepted, "second", baseline=DROP, current=DROP, status="regressed", not_criterion="flaky_on_original")
        # (The seventeenth: the mark of one reason on a regressed check, and a list that gives another.)
        rows["page: a regressed check marked flaky, and a list that says its output is unstable"] = plan, {
            **with_check(page, "second", status="regressed", not_criterion="flaky_on_original"),
            "not_criteria": [{"name": "second", "reason": "unstable_output_on_original"}]}
        self.assertEqual(len(rows), 17)
        for number, (case, (shown_plan, record)) in enumerate(rows.items()):
            with self.subTest(record=case), self.assertRaisesRegex(ValueError, "full passing comparison"):
                self.previewed(self.page_of(shown_plan, record, "row-%d" % number))
        # The job's rule refuses the record these were made of, while it carries its evidence.
        self.assertEqual(self.judged({key: value for key, value in regressed.items() if key != "rewrite_progress"}), (False, False))

        # A mark in a status that is not its own is read as no mark: the check counts by its status, so a
        # check that passed still counts, as it always did.
        passed = with_check(page, "second", not_criterion="failed_on_original")
        self.assertEqual(self.previewed(self.page_of(plan, passed, "passed-marked"))[1]["rewrite_progress"]["behavior_acceptance"],
                         "passed")
        # A list on a page is not read, by the rule or by what is published: nothing is marked by it.
        listed = {**page, "not_criteria": [{"name": "second", "reason": "failed_on_original"}]}
        preview, shown = self.previewed(self.page_of(plan, listed, "listed"))
        self.assertEqual(shown["checks"], page["checks"])
        (self.base / "listed-again.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "listed-again.html")[1], shown)

        # Third review, a note: a run that timed out under a limit of more seconds than a number holds
        # raised OverflowError out of the job's classification, where the report has to refuse the record.
        endless = with_check(accepted, "second", status="unverified", current={"status": "timed_out", "timeout_seconds": 10 ** 400})
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            self.previewed(self.page_of(own, endless, "endless"))

    def test_the_report_page_of_a_job_with_a_check_judged_by_its_exit_status_is_previewed_with_its_mark(self):
        # Its output differs from run to run on the original, its exit status does not: the comparison
        # leaves it unverified and lists it, the job counts it by its exit status, and so does its page.
        self.manifest["checks"].append({"name": "printed", "argv": [sys.executable, "-B", "-c", "import time; print(time.time_ns())"],
                                        "capabilities": ["core"], "compare": "output"})
        verification = self.verify()
        self.assertEqual((verification["status"], verification["not_criteria"]),
                         ("checks_passed", [{"name": "printed", "reason": "unstable_output_on_original"}]))
        self.assertEqual(self.judged(verification), (True, True))
        plan, page, _ = self.accepted_page(verification)
        marks = {"value": ("passed", None), "printed": ("unverified", "unstable_output_on_original")}
        preview, shown = self.previewed(self.base / "site/index.html")
        self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in shown["checks"]}, marks)
        (self.base / "public.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "public.html")[1], shown)
        # Third review: a page that also has a list was published with the list's reason in the mark's
        # place. What a page is accepted by is what it is published with: the mark on the check.
        listed = {**page, "not_criteria": [{"name": "printed", "reason": "failed_on_original"}]}
        preview, shown = self.previewed(self.page_of(plan, listed, "listed"))
        self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in shown["checks"]}, marks)
        (self.base / "listed-again.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "listed-again.html")[1], shown)

    def test_the_report_page_of_a_job_with_a_check_whose_output_names_its_tree_is_previewed_with_its_mark(self):
        # It prints the tree it runs in: in a copy of the original's tree it printed something else, so the
        # baseline of a job, whose candidate lives in another worktree, says that this output is no oracle
        # (tree_dependent_output). The candidate prints its own tree and ends as the original did: the
        # comparison leaves the check unverified and lists it, the job counts it by its exit status, and so
        # does its page. Before: a failed check, and no report.
        self.manifest["checks"].append({
            "name": "placed", "capabilities": ["core"], "compare": "output",
            "argv": [sys.executable, "-B", "-c", "import os; print(os.getcwd())"]})
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        plan = plan_capabilities(self.root, copy.deepcopy(self.manifest), 50, scope_preset="all")
        baseline = capture_capability_baseline(self.root, plan, output=self.base / "baseline.json", allow_execution=True,
                                               _elsewhere=True)  # as the freeze of a job captures it
        original, self.root = self.root, self.base / "worktree"  # the candidate's tree, for the report too
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(self.root)], cwd=original, check=True, capture_output=True)
        subprocess.run(["git", "rm", "-q", "old_core.py"], cwd=self.root, check=True, capture_output=True)
        (self.root / "api.py").write_text("from compact import value\n")
        (self.root / "compact.py").write_text("def value():\n    return 7\n")
        verification = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        self.assertEqual((verification["status"], verification["not_criteria"]),
                         ("checks_passed", [{"name": "placed", "reason": "tree_dependent_output"}]))
        self.assertIn("tree_dependent_output", [issue["code"] for issue in verification["issues"]])  # said of the original
        self.assertEqual(self.judged(verification), (True, True))
        self.accepted_page(verification)
        marks = {"value": ("passed", None), "placed": ("unverified", "tree_dependent_output")}
        preview, shown = self.previewed(self.base / "site/index.html")
        self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in shown["checks"]}, marks)
        (self.base / "public.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "public.html")[1], shown)

    def test_the_report_page_of_a_job_with_a_check_that_is_no_criterion_is_previewed_with_the_check_set_aside(self):
        # The page has the check's status and why it is no criterion, and nothing by which the job's
        # classification could set it aside: it was refused since reports are made for such jobs.
        self.manifest["checks"].append({"name": "broken", "argv": [sys.executable, "-B", "-c", "raise SystemExit(3)"],
                                        "capabilities": ["core"], "compare": "exit"})
        verification = self.verify()
        accepted = {**verification, "rewrite_progress": {**self.PASSED, "size_acceptance": verification["budget_status"]}}
        write_report_site(self.root, accepted, self.base / "site", mapping=self.mapping)
        preview, shown = self.previewed(self.base / "site/index.html")
        marks = {"value": ("passed", None), "broken": ("preexisting_failure", "failed_on_original")}
        self.assertEqual((shown["rewrite_progress"]["behavior_acceptance"],
                          {check["name"]: (check["status"], check.get("not_criterion")) for check in shown["checks"]}),
                         ("passed", marks))
        (self.base / "public.html").write_bytes(preview)
        self.assertEqual(self.previewed(self.base / "public.html")[1], shown)

        # Nothing else is loosened. A page that states acceptance is held to what its published
        # statuses say, the checks it marks as no criterion set aside: as before reports were held to
        # the job's rule, and no further.
        payload = embedded_payload((self.base / "site/index.html").read_text())
        plan, page = payload["plan"], payload["verification"]

        def changed(name, **fields):
            return {**page, "checks": [{**check, **fields} if check["name"] == name else check for check in page["checks"]]}
        refused = {
            "the criterion regressed": changed("value", status="regressed"),
            "the criterion did not run": changed("value", status="unverified"),
            "the check that is no criterion has no mark": {**page, "checks": [
                {key: value for key, value in check.items() if key != "not_criterion"} for check in page["checks"]]},
            "every check is marked as no criterion": changed("value", status="regressed", not_criterion="flaky_on_original"),
            "the mark is no reason a comparison gives": changed("broken", not_criterion="not_important"),
            "the comparison was targeted": {**page, "verification_scope": "targeted"},
            "the comparison is unverified": {**page, "status": "unverified"},
        }
        for case, record in refused.items():
            with self.subTest(the_page_says=case), self.assertRaisesRegex(ValueError, "full passing comparison"):
                self.previewed(self.page_of(plan, record, "changed-" + str(list(refused).index(case))))
        # A check judged by its exit status alone is a criterion in that, as for the job: it stays one and
        # counts, in the status a comparison leaves it in. One that regressed refuses the page like any other.
        printed = changed("value", status="unverified", not_criterion="unstable_output_on_original")
        self.assertEqual(self.previewed(self.page_of(plan, printed, "printed"))[1]["rewrite_progress"]["behavior_acceptance"],
                         "passed")
        for status in ("regressed", "failed", "not_run"):
            with self.subTest(a_check_judged_by_its_exit_status=status), self.assertRaisesRegex(ValueError, "full passing"):
                self.previewed(self.page_of(plan, changed("value", status=status, not_criterion="unstable_output_on_original"),
                                            "printed-" + status))

        # Third review: where a page also has a list of what is no criterion, the rule read the mark and
        # the projection the list. One call published a page that was refused when previewed again, or
        # published the failing check without "no criterion" beside it. On a page both read the mark:
        # it is published with what it was accepted by, and again unchanged.
        lists = {"another reason": [{"name": "broken", "reason": "flaky_on_original"}],
                 "a reason no comparison gives": [{"name": "broken", "reason": "nonsense"}],
                 "no reason": [{"name": "broken"}], "something that is no list": {"name": "broken"}}
        for number, (case, listed) in enumerate(lists.items()):
            with self.subTest(the_page_also_has_a_list_with=case):
                once, first = self.previewed(self.page_of(plan, {**page, "not_criteria": listed}, "listed-%d" % number))
                self.assertEqual({check["name"]: (check["status"], check.get("not_criterion")) for check in first["checks"]}, marks)
                (self.base / ("listed-%d-again.html" % number)).write_bytes(once)
                self.assertEqual(self.previewed(self.base / ("listed-%d-again.html" % number))[1], first)
        # The list is no page's mark: without the mark the check refuses the page, whatever a list says.
        unmarked = {**page, "not_criteria": [{"name": "broken", "reason": "failed_on_original"}], "checks": [
            {key: value for key, value in check.items() if key != "not_criterion"} for check in page["checks"]]}
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            self.previewed(self.page_of(plan, unmarked, "listed-unmarked"))
        # The mark counts in the statuses a comparison leaves a check the original fails in, also the one
        # in which the candidate passes it, and in no other.
        fixed = changed("broken", status="fixed_baseline_failure")
        self.assertEqual(self.previewed(self.page_of(plan, fixed, "fixed"))[1]["rewrite_progress"]["behavior_acceptance"], "passed")
        for status in ("regressed", "failed", "not_run", "unverified", "out_of_scope"):
            with self.subTest(marked_as_failing_on_the_original_and=status), self.assertRaisesRegex(ValueError, "full passing"):
                self.previewed(self.page_of(plan, changed("broken", status=status), "broken-" + status))

        # What a record is held to follows from what it carries, not from anything it says of itself.
        # The private record, with its plan and its runs, is held to the job's rule whatever marks are
        # put on its checks: a criterion that regressed is not set aside by one.
        regressed = copy.deepcopy(accepted)
        value = next(check for check in regressed["checks"] if check["name"] == "value")
        value.update(status="regressed", not_criterion="flaky_on_original", current={**value["current"], "status": "failed", "exit_code": 1})
        with self.assertRaisesRegex(ValueError, "full passing comparison"):
            self.previewed(self.page_of(verification["plan"], regressed, "private-marked"))
        # And the private record without its runs, or without its plan, is read as a page is: by its
        # statuses. Its list of what is no criterion is not a page's mark, so the check that failed on
        # the original refuses it, as it did before such checks were set aside.
        for case, strip in (("runs", lambda record: [check.pop(run) for check in record["checks"] for run in ("baseline", "current")]),
                            ("plan", lambda record: record.pop("plan"))):
            stripped = copy.deepcopy(accepted)
            strip(stripped)
            with self.subTest(the_private_record_lacks_its=case), self.assertRaisesRegex(ValueError, "full passing comparison"):
                self.previewed(self.page_of(verification["plan"], stripped, "private-without-" + case))

    def test_same_token_count_configuration_drift_invalidates_report(self):
        from nanolize.code_size import measure_code_size
        config = self.root / "settings.toml"
        config.write_text("mode = 'old'\n")
        verification = self.verify()
        before = measure_code_size(self.root, original=verification["plan"]["size_measurement"])
        config.write_text("mode = 'new'\n")
        after = measure_code_size(self.root, original=verification["plan"]["size_measurement"])
        self.assertEqual(before["total_tokens"], after["total_tokens"])
        with self.assertRaisesRegex(ValueError, "tokens changed|changed after"):
            build_report_data(self.root, verification, mapping=self.mapping)

    def test_the_candidate_is_read_once_per_report(self):
        from collections import Counter
        from nanolize import code_size, report_site
        verification = self.verify()
        calls = Counter()

        def counted(module, name):
            original = getattr(module, name)

            def wrapper(*args, **kwargs):
                calls[name] += 1
                return original(*args, **kwargs)
            return patch.object(module, name, wrapper)
        with counted(report_site, "_identity"), counted(report_site, "source_inventory"), counted(code_size, "measure_code_size"):
            build_report_data(self.root, verification, mapping=self.mapping)
        # Before: the binding, the inventory and the token measurement were each taken twice.
        self.assertEqual(calls, {"_identity": 1, "source_inventory": 1, "measure_code_size": 1})

    def test_changed_layout_and_shared_files_are_counted_once(self):
        verification = self.verify()
        self.assertEqual(verification["status"], "checks_passed", verification.get("issues"))
        report = build_report_data(self.root, verification, mapping=self.mapping)
        nodes = {node["id"]: node for node in report["nodes"]}
        self.assertEqual((report["summary"]["before"], report["summary"]["after"]), (13, 3))
        self.assertEqual((nodes["app"]["loc"]["before"], nodes["app"]["loc"]["after"]), (13, 3))
        self.assertEqual((nodes["core"]["loc"]["before"], nodes["shared"]["loc"]["before"]), (13, 12))
        self.assertEqual(nodes["core"]["loc"]["after"], 3)
        self.assertEqual(nodes["shared"]["loc"]["after"], 2)
        self.assertEqual(nodes["core"]["validation"]["status"], "verified")
        self.assertEqual(nodes["core"]["validation"]["evidence"]["category"], "direct_passed")
        self.assertEqual(nodes["core"]["validation"]["evidence"]["related"]["total"], 0)
        self.assertEqual(nodes["app"]["validation"]["evidence"]["category"], "related_passed")
        self.assertEqual(nodes["app"]["validation"]["evidence"]["related"]["passed"], 1)
        self.assertEqual(report["summary"]["evidence_counts"]["direct_passed"], 1)
        self.assertEqual(report["summary"]["evidence_counts"]["related_passed"], 2)
        self.assertTrue(nodes["core"]["validation"]["executed"])
        self.assertIn("not independently", " ".join(report["methodology"]))
        self.assertEqual(report, build_report_data(self.root, verification, mapping=self.mapping))

    def test_missing_mapping_stays_null_even_for_unchanged_or_removed_paths(self):
        verification = self.verify()
        report = build_report_data(self.root, verification)
        self.assertTrue(all(node["loc"]["after"] is None for node in report["nodes"]))
        self.assertTrue(all(node["loc"]["reduction_percent"] is None for node in report["nodes"]))
        partial = build_report_data(self.root, verification, mapping={"schema_version": 1, "capabilities": {"core": ["api.py", "compact.py"]}})
        parent = next(node for node in partial["nodes"] if node["id"] == "app")
        self.assertIsNone(parent["loc"]["after"])
        self.assertEqual(parent["loc"]["mapping_status"], "partial")

    def test_unchanged_implementation_has_zero_reduction_when_explicitly_mapped(self):
        verification = self.verify(rewrite=False)
        mapping = {"schema_version": 1, "capabilities": {"core": ["api.py", "old_core.py"], "shared": ["old_core.py"]}}
        report = build_report_data(self.root, verification, mapping=mapping)
        self.assertEqual(report["summary"]["reduction_percent"], 0)
        self.assertEqual(next(n for n in report["nodes"] if n["id"] == "core")["loc"]["reduction_percent"], 0)

    def test_regression_and_failed_original_baseline_do_not_become_passes(self):
        verification = self.verify(final=9)
        report = build_report_data(self.root, verification, mapping=self.mapping)
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertEqual(core["validation"]["status"], "failed")
        self.assertTrue(core["validation"]["executed"])
        self.assertEqual(core["validation"]["checks"][0]["candidate_status"], "failed")

    def test_case_reasons_and_missing_leaf_tests_reach_the_published_report(self):
        verification = self.verify()
        check = verification["checks"][0]
        check.update(status="regressed", reason="baseline_cases_not_executed")
        check["baseline"]["cases"] = {"passed": 1, "failed": 0, "errors": 0, "skipped": 0, "executed": 1}
        check["current"]["cases"] = {"passed": 0, "failed": 0, "errors": 0, "skipped": 1, "executed": 0}
        verification["leaf_coverage"] = {"status": "ready", "strict": False,
                                         "valid_tests": {"core": ["value"], "shared": []},
                                         "valid": ["core"], "missing": ["shared"], "exempted": [],
                                         "why_missing": {"shared": ["no_behavioral_knockout_failure", "Not a code"]},
                                         "issues": [], "warnings": [{"code": "selected_leaf_valid_checks_missing",
                                                                     "capabilities": ["shared"], "detail": "private"}]}
        report = build_report_data(self.root, verification, mapping=self.mapping)
        nodes = {node["id"]: node for node in report["nodes"]}
        card = nodes["core"]["validation"]["checks"][0]
        self.assertEqual((card["reason"], card["baseline_cases"]["passed"], card["candidate_cases"]["skipped"]),
                         ("baseline_cases_not_executed", 1, 1))
        self.assertIn("No valid leaf test: no behavioral knockout failure", nodes["shared"]["validation"]["blockers"])
        self.assertEqual(report["summary"]["leaf_coverage"]["missing"], ["shared"])
        self.assertEqual(report["summary"]["leaf_coverage"]["why_missing"], {"shared": ["no_behavioral_knockout_failure"]})
        self.assertEqual(set(report["summary"]["leaf_coverage"]) & {"valid_tests", "issues", "warnings"}, set(),
                         "check names and private details stay out of the published summary")
        # The public projection reads what it writes, so a published page can be shared again,
        # and the shared preview's viewer receives the same coverage.
        from nanolize.public_view import render_public_preview
        write_report_site(self.root, verification, self.base / "site", mapping=self.mapping)
        preview = render_public_preview(self.base / "site/index.html", "2030-01-02T03:04:05+00:00").decode()
        data = json.loads(re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', preview, re.S)[1])
        self.assertEqual(data["verification"]["leaf_coverage"], report["summary"]["leaf_coverage"])

    def test_existing_non_source_mapping_files_are_listed_not_fatal(self):
        (self.root / "templates").mkdir()
        (self.root / "templates/page.html").write_text("<p>value</p>\n")
        verification = self.verify()
        mapping = {**self.mapping, "capabilities": {"core": ["api.py", "compact.py", "templates/page.html"],
                                                    "shared": ["compact.py"]}}
        report = build_report_data(self.root, verification, mapping=mapping)
        self.assertEqual(report["summary"]["ignored_mapping_files"], ["templates/page.html"])
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertNotIn("templates/page.html", [item["path"] for item in core["loc"]["after_files"]])
        for path in ("tests/check.py", "missing.py"):  # verifier tests and missing files still fail
            with self.assertRaisesRegex(ValueError, "Report mappings must name"):
                build_report_data(self.root, verification, mapping={**mapping, "capabilities": {"core": ["api.py", path]}})

    def test_knockouts_decide_direct_targets_and_no_check_is_marked_for_what_its_author_was_given(self):
        from nanolize.knowledge_operations import build_agent_knowledge
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.manifest["checks"][0]["knowledge_ids"] = [self.manifest["knowledge"]["contracts"][0]["id"]]
        verification = self.verify()
        mapping = {key: value for key, value in self.mapping.items() if key != "check_targets"}
        # A knockout of core broke the check's behavior; shared survived: only core is a direct target.
        verification["knockout_evidence"] = {"value": {"core": "behavior", "shared": "refuted"}}
        report = build_report_data(self.root, verification, mapping=mapping)
        card = next(node for node in report["nodes"] if node["id"] == "core")["validation"]["checks"][0]
        self.assertEqual((card["target_capabilities"], card["attribution"]), (["core"], "knockout_confirmed"))
        # Before: a check whose knowledge records were facts was marked (facts_given), and the summary
        # counted such checks. The author can read the source of every checked capability now, so no
        # check is marked apart: the methodology says it once for the whole delivery.
        self.assertNotIn("facts_given", card)
        self.assertNotIn("facts_given_checks", report["summary"])
        said = [line for line in report["methodology"] if "could read the original's source of every checked capability" in line]
        self.assertEqual(len(said), 1)
        self.assertIn("A passing check shows that the behavior was kept, not that it was written without sight of the "
                      "original.", said[0])
        self.assertFalse([line for line in report["methodology"] if "facts" in line or "independent evidence" in line])
        verification["knockout_evidence"] = {"value": {"core": "refuted", "shared": "refuted"}}
        refuted = build_report_data(self.root, verification, mapping=mapping)
        self.assertEqual([item["attribution"] for item in refuted["summary"]["unattributed_checks"]], ["unattributed"])

    def test_a_report_states_what_each_author_call_was_lent_and_opened_in_numbers_alone(self):
        verification = self.verify()
        plain = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("source_consulted", plain["summary"])  # a candidate no job's author call was lent anything for
        self.assertNotIn("source_reference_capabilities", plain["summary"])
        granted = {"author_calls": 3, "capabilities": ["core", "shared"], "files": 2, "calls": [
            {"call": "op-7", "workspace": "job", "mode": "initial", "scope": "scope-1", "capabilities": ["core", "shared"],
             "files": 2, "bytes": 310, "omitted": 0, "opened": 2, "overlap_percent": 31.0},
            {"call": "op-9", "workspace": "ws-secret-name", "mode": "repair", "scope": None, "capabilities": ["core"],
             "files": 1, "bytes": 200, "omitted": 1, "opened": None, "overlap_percent": None},
            {"call": "op-11", "workspace": "job", "mode": "Not A Mode", "files": 1, "omitted": -3, "opened": True,
             "overlap_percent": 180},
            {"call": "op-12", "files": "many"}, "not a record"]}
        report = build_report_data(self.root, verification, mapping=self.mapping, source_reference=granted)
        self.assertEqual(report["summary"]["source_consulted"], {"author_calls": 3, "files": 2, "calls": [
            {"job": "main", "mode": "initial", "files": 2, "omitted": 0, "opened": 2, "overlap_percent": 31.0},
            {"job": "main", "mode": "repair", "files": 1, "omitted": 1, "opened": None, "overlap_percent": None},
            {"job": "main", "mode": None, "files": 1, "omitted": 0, "opened": None, "overlap_percent": None}]})
        # Numbers and the kind of a call: no call id, capability id, workspace or scope name reaches the report.
        text = json.dumps(report["summary"]["source_consulted"])
        for private in ("op-7", "ws-secret-name", "scope-1", "core", "shared", "bytes"):
            self.assertNotIn(private, text)
        # A job that imported a draft job's first implementation lists that job's calls first, as the draft job's.
        draft = {"draft_job": "job-draft-1", "candidate": "candidate-1", "scopes": ["scope-1"], "files": 2,
                 "lending": {"author_calls": 1, "capabilities": ["core"], "files": 2, "calls": [
                     {"call": "op-3", "workspace": "ws-1", "mode": "initial", "files": 2, "omitted": 0, "opened": 1,
                      "overlap_percent": 12.5}]}}
        both = build_report_data(self.root, verification, mapping=self.mapping, source_reference=granted, draft=draft)
        found = both["summary"]["source_consulted"]
        # Both jobs lend from the same original: each job's distinct files are stated for it and never added up.
        self.assertEqual((found["author_calls"], found["files"], found["draft_files"]), (4, 2, 2))
        self.assertEqual(found["calls"][0], {"job": "draft", "mode": "initial", "files": 2, "omitted": 0, "opened": 1,
                                             "overlap_percent": 12.5})
        self.assertEqual([call["job"] for call in found["calls"]], ["draft", "main", "main", "main"])
        self.assertNotIn("job-draft-1", json.dumps(both["summary"]))
        self.assertNotEqual(both["report_id"], report["report_id"])
        # Only the draft job's author was lent anything (the main job delivered the import as it was).
        only = build_report_data(self.root, verification, mapping=self.mapping, draft=draft)["summary"]["source_consulted"]
        self.assertEqual((only["author_calls"], only.get("files"), only["draft_files"], [call["job"] for call in only["calls"]]),
                         (1, None, 2, ["draft"]))
        # A draft job whose author was lent nothing (its import's record holds no lending): the main job's alone.
        none = build_report_data(self.root, verification, mapping=self.mapping, source_reference=granted,
                                 draft={**draft, "lending": None})["summary"]["source_consulted"]
        self.assertEqual((none["author_calls"], "draft_files" in none), (3, False))
        # More calls than a report lists: all are counted, the first ones listed.
        from nanolize import report_site
        many = {"author_calls": 3, "files": 2, "calls": granted["calls"][:3]}
        with patch.object(report_site, "MAX_LENT_CALLS", 2):
            cut = build_report_data(self.root, verification, mapping=self.mapping, source_reference=many)
        self.assertEqual((cut["summary"]["source_consulted"]["author_calls"], len(cut["summary"]["source_consulted"]["calls"]),
                          cut["summary"]["source_consulted"]["calls_not_listed"]), (3, 2, 1))
        # A summary without a list of calls still counts them.
        self.assertEqual(build_report_data(self.root, verification, mapping=self.mapping, source_reference={
            "author_calls": 2, "capabilities": ["core"], "files": 5})["summary"]["source_consulted"],
            {"author_calls": 2, "files": 5, "calls": []})

    def test_a_delivery_reads_the_lending_records_of_the_draft_that_its_sealed_import_names(self):
        import types
        from nanolize import execution, job_tools
        from nanolize.job_tools import deliver, ledger
        job = self.base / "job"
        job.mkdir()
        main = {"job_dir": str(job), "pair": {"role": "main", "partner_job_dir": "x", "partner_root": "y"}}
        lending = {"author_calls": 1, "capabilities": ["core"], "files": 4, "calls": [
            {"call": "op-3", "workspace": "ws-1", "mode": "initial", "files": 4, "omitted": 0, "opened": 3, "overlap_percent": 9.0}]}
        # Two imports saved a record: the first was interrupted before it was sealed, the second is the one that
        # stands. (Review of the pair: the newest artifact of the kind may be one of a draft that was never taken.)
        first = ledger.put(job, "draft_import", {"draft_job_id": "draft-1", "candidate_id": "candidate-1", "scopes": ["scope-1"],
                                                 "files": {"core.py": "0" * 64}, "lending": lending})
        newest = ledger.put(job, "draft_import", {"draft_job_id": "draft-2", "lending": None})
        (job / job_tools.JOURNAL).write_text("".join(json.dumps(line) + "\n" for line in (
            {"seq": 1, "tool": "import_draft", "status": "ok", "artifacts": [first]},
            {"seq": 2, "tool": "import_draft", "status": "ok", "artifacts": [newest]})))
        history = job_tools.read_journal(job)

        def state(config, sealed):
            return types.SimpleNamespace(config=config, job_dir=job, history=history,
                                         progress={"draft_import": sealed} if sealed else {})
        for outcome in ("imported", "rejected"):
            found = deliver.draft_import(main, state(main, {"outcome": outcome, "artifact": first["id"]}))
            self.assertEqual((found["draft_job_id"], found["lending"]), ("draft-1", lending), outcome)
        # No sealed import, an import that took no draft, one that names no record: nothing was delivered of a draft.
        for sealed in (None, {"outcome": "unavailable", "artifact": first["id"]}, {"outcome": "imported"},
                       {"outcome": "imported", "artifact": None}):
            self.assertIsNone(deliver.draft_import(main, state(main, sealed)), sealed)
        # A job that is no main job of a pair has none, and its state is not even read.
        for config in ({"job_dir": str(job)}, {"job_dir": str(job), "pair": {"role": "draft"}}):
            with patch.object(job_tools, "read_state", side_effect=AssertionError("not read")):
                self.assertIsNone(deliver.draft_import(config))
        # The report counts and lists the draft job's calls, from what its own records summed up to.
        found = deliver.draft_import(main, state(main, {"outcome": "imported", "artifact": first["id"]}))
        report = build_report_data(self.root, self.verify(), mapping=self.mapping, draft=found)
        self.assertEqual(report["summary"]["source_consulted"], {"author_calls": 1, "draft_files": 4, "calls": [
            {"job": "draft", "mode": "initial", "files": 4, "omitted": 0, "opened": 3, "overlap_percent": 9.0}]})
        # A record that changed since it was saved is no evidence.
        path = job / ledger.ROOT / (first["id"] + ".json")
        path.write_text(path.read_text().replace("draft-1", "draft-9"))
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Saved evidence artifact changed"):
            deliver.draft_import(main, state(main, {"outcome": "imported", "artifact": first["id"]}))

    def test_a_main_jobs_delivery_result_says_what_the_authors_of_its_draft_were_lent(self):
        import types
        from nanolize import job_tools
        from nanolize.job_tools import deliver, ledger
        job = self.base / "job"
        job.mkdir()
        main = {"job_dir": str(job), "pair": {"role": "main", "partner_job_dir": "x", "partner_root": "y"}}
        call = {"call": "op-3", "workspace": "ws-1", "mode": "initial", "scope": "scope-1", "capabilities": ["core"],
                "files": 4, "bytes": 900, "omitted": 1, "opened": 3, "overlap_percent": 9.0}
        lent = ledger.put(job, "draft_import", {
            "draft_job_id": "draft-1", "candidate_id": "candidate-1", "scopes": ["scope-1"], "files": {"pkg/core.py": "0" * 64},
            "author_usage": {"total_tokens": 7},
            "lending": {"author_calls": 1, "capabilities": ["core"], "files": 4, "calls": [dict(call, lent_path="pkg/core.py")]}})
        nothing = ledger.put(job, "draft_import", {"draft_job_id": "draft-2", "candidate_id": "candidate-2", "lending": None})
        (job / job_tools.JOURNAL).write_text("".join(json.dumps(line) + "\n" for line in (
            {"seq": 1, "tool": "import_draft", "status": "ok", "artifacts": [lent]},
            {"seq": 2, "tool": "import_draft", "status": "ok", "artifacts": [nothing]})))
        history = job_tools.read_journal(job)

        def result(config, sealed):
            state = types.SimpleNamespace(config=config, job_dir=job, history=history,
                                          progress={"draft_import": sealed} if sealed else {})
            said = {"source_reference": "this job's own calls"}
            deliver._draft_lending(config, said, state)
            self.assertEqual(said.pop("source_reference"), "this job's own calls")  # beside it, not in its place
            return said
        # Before: the result of a main job named only its own calls, though its draft job's authors wrote the code first.
        # A draft that was taken, and one that was refused with its files kept as the next call's drafts, are both said:
        # the draft job and its candidate by id, and of its lending what source_reference says of a job's own.
        for outcome in ("imported", "rejected"):
            said = result(main, {"outcome": outcome, "artifact": lent["id"]})
            self.assertEqual(said, {"draft_import": {
                "draft_job_id": "draft-1", "candidate_id": "candidate-1", "author_calls": 1, "capabilities": ["core"],
                "files": 4, "calls": [call]}}, outcome)
            # Ids and counts only: no path of the original, of the draft's files or of a call's record.
            self.assertNotIn("pkg/core.py", json.dumps(said))
        # A draft whose authors were lent nothing is said so, with no call.
        self.assertEqual(result(main, {"outcome": "imported", "artifact": nothing["id"]}), {"draft_import": {
            "draft_job_id": "draft-2", "candidate_id": "candidate-2", "author_calls": 0, "capabilities": [], "files": 0,
            "calls": []}})
        # Nothing is said where no draft is in the delivered code: an import that took none, a job that is no main
        # job of a pair (a single job, a draft job).
        self.assertEqual(result(main, {"outcome": "unavailable", "artifact": lent["id"]}), {})
        self.assertEqual(result(main, None), {})
        for config in ({"job_dir": str(job)}, {"job_dir": str(job), "pair": {"role": "draft"}}):
            self.assertEqual(result(config, {"outcome": "imported", "artifact": lent["id"]}), {})

    def test_a_report_counts_what_repairs_were_told_of_failed_checks(self):
        verification = self.verify()
        told = lambda **given: build_report_data(self.root, verification, mapping=self.mapping,
                                                 assertion_values=given or None)["summary"].get("assertion_values")
        self.assertEqual(told(author_calls=2, cases=3, checks=["check-1"]), {"author_calls": 2, "cases": 3})
        self.assertEqual(told(author_calls=2, cases=3, output_differences=0, checks=["check-1"]), {"author_calls": 2, "cases": 3})
        # Where a failed check's output first differed is told too: counted, and enough for the report to say it.
        self.assertEqual(told(author_calls=2, cases=3, output_differences=1, checks=["check-1", "check-2"]),
                         {"author_calls": 2, "cases": 3, "output_differences": 1})
        self.assertEqual(told(author_calls=1, cases=0, output_differences=2, checks=["check-2"]),
                         {"author_calls": 1, "cases": 0, "output_differences": 2})
        self.assertIsNone(told(author_calls=1, cases=0, output_differences=0, checks=[]))
        self.assertIsNone(told())
        self.assertNotIn("check-1", json.dumps(told(author_calls=2, cases=3, checks=["check-1"])))  # no alias of a check

    def test_a_report_states_the_overlap_with_the_original_and_its_two_marks(self):
        verification = self.verify()
        measured = {"mode": "on", "limit_percent": 40, "function_limit_percent": 60, "function_lines": 8, "percent": 47,
                    "compared_lines": 220, "documentation_percent": 3, "functions": 1, "max_rewrites": 0,
                    "listed_functions": [{"path": "compact.py", "function": "value", "lines": 12, "percent": 92},
                                         {"path": "compact.py", "function": "other", "lines": 30, "percent": 55},
                                         {"path": "/home/alice/compact.py", "function": "bad", "lines": 9, "percent": 70}]}
        report = build_report_data(self.root, verification, mapping=self.mapping,
                                   quality={"schema_version": 1, "status": "unavailable", "original_overlap": measured})
        self.assertEqual(report["summary"]["original_overlap"], {
            "percent": 47, "compared_lines": 220, "mark_percent": 40, "mark_function_percent": 60, "function_lines": 8,
            "functions_marked": 1, "refused_saves": False,
            # Only the functions over the mark for one function, by the delivered code's own path and name.
            "marked_functions": [{"path": "compact.py", "function": "value", "lines": 12, "percent": 92}]})
        refusing = build_report_data(self.root, verification, mapping=self.mapping,
                                     quality={"original_overlap": {**measured, "max_rewrites": 1, "functions": 3}})
        found = refusing["summary"]["original_overlap"]
        self.assertTrue(found["refused_saves"])
        # A path that is no repository-relative path is left out, never published.
        self.assertEqual([item["function"] for item in found["marked_functions"]], ["value", "other"])
        self.assertNotIn("alice", json.dumps(found))
        for quality in (None, {}, {"original_overlap": None}, {"original_overlap": {"status": "unavailable"}}):
            self.assertNotIn("original_overlap", build_report_data(
                self.root, verification, mapping=self.mapping, quality=quality)["summary"])
        # Limits the owner removed are no marks; a record without a share (too little code) states no overlap.
        unmarked = build_report_data(self.root, verification, mapping=self.mapping, quality={"original_overlap": {
            "mode": "on", "limit_percent": None, "function_limit_percent": None, "function_lines": 8, "percent": 12,
            "compared_lines": 90, "functions": 0}})["summary"]["original_overlap"]
        self.assertEqual((unmarked["percent"], unmarked["mark_percent"], unmarked["mark_function_percent"],
                          unmarked["marked_functions"], unmarked["refused_saves"]), (12, None, None, [], False))
        self.assertNotIn("original_overlap", build_report_data(self.root, verification, mapping=self.mapping, quality={
            "original_overlap": {"mode": "on", "limit_percent": 40, "percent": None, "compared_lines": 12, "functions": 0}})["summary"])

    def test_a_delivery_records_with_the_overlap_how_many_saves_its_setting_may_refuse(self):
        # The report says whether the two values were marks or limits; the overlap's own record did not say it.
        import types
        from nanolize import execution, original_overlap
        from nanolize.job_tools import deliver
        measured = {"mode": "on", "limit_percent": 40, "function_limit_percent": 60, "function_lines": 8, "percent": 12,
                    "compared_lines": 90, "documentation_percent": 0, "functions": 0}
        for rewrites, refused in ((0, False), (2, True)):
            ctx = types.SimpleNamespace(config={"original_overlap": original_overlap.normalize({"max_rewrites": rewrites})},
                                        worktree=self.root, job_dir=self.base)
            with patch("nanolize.code_quality.delivery_record", return_value={"schema_version": 1, "status": "unavailable"}), \
                    patch("nanolize.code_size.measure_code_size", return_value={"inventory": {}}), \
                    patch("nanolize.code_size._tokenizer", return_value=None), \
                    patch.object(original_overlap, "measure", return_value={"units": []}), \
                    patch.object(original_overlap, "owner_record", return_value=dict(measured)):
                deliver._code_quality(ctx, {"root": str(self.root), "size_measurement": {}})
            record = execution._read(self.base / "code-quality.json")
            self.assertEqual(record["original_overlap"], {**measured, "max_rewrites": rewrites})
            verification = getattr(self, "_verified", None) or self.verify()
            self._verified = verification
            found = build_report_data(self.root, verification, mapping=self.mapping, quality=record)["summary"]["original_overlap"]
            self.assertEqual((found["percent"], found["refused_saves"]), (12, refused))

    def test_a_verification_of_an_earlier_version_is_refused_with_a_message_that_says_so(self):
        # A report asked again for a job of an earlier version: its plan holds the facts of its tests, and
        # its checks point to them. This version reads no such plan and says whose the record is.
        from nanolize.knowledge_operations import build_agent_knowledge
        from nanolize.records import digest
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        verification = self.verify()
        self.assertEqual(build_report_data(self.root, verification, mapping=self.mapping)["operation"], "nanolize_report")
        earlier = copy.deepcopy(verification)
        earlier["plan"]["manifest"]["knowledge"]["contracts"].append({
            "id": "fact.0123456789abcdef.1", "capabilities": ["core"], "kind": "behavior", "status": "reviewed",
            "statement": "value() returns 7.", "evidence_ids": [], "details": {}, "tested_by": ["value"],
            "cases": ["tests/check.py"]})
        earlier["plan"]["manifest"]["checks"][0]["knowledge_ids"] = ["fact.0123456789abcdef.1"]
        earlier["plan_sha256"] = digest(earlier["plan"])
        for call in (lambda: build_report_data(self.root, earlier, mapping=self.mapping),
                     lambda: write_report_site(self.root, earlier, self.base / "earlier-site", mapping=self.mapping)):
            with self.assertRaisesRegex(ValueError, "written by an earlier version of nanolize: the knowledge holds test "
                                                    r"facts\..* Use the version that wrote it"):
                call()
        self.assertFalse((self.base / "earlier-site").exists())
        # A job of that version whose plan held no fact (it wrote none): its comparison still recorded an
        # author's workspace "without original source". A report made again from it would state the opposite.
        blind = copy.deepcopy(verification)
        blind["rewrite_evidence"] = {"mode": "rewrite", "original_source_copied_to_authoring": False}
        with self.assertRaisesRegex(ValueError, "written by an earlier version of nanolize: its author's workspace was "
                                                "recorded as one without original source"):
            build_report_data(self.root, blind, mapping=self.mapping)
        lent = copy.deepcopy(verification)
        lent["rewrite_evidence"] = {"mode": "rewrite", "original_source_lent_read_only": True}
        self.assertEqual(build_report_data(self.root, lent, mapping=self.mapping)["operation"], "nanolize_report")

    def test_child_failure_does_not_fail_parent_or_import_related_helper(self):
        self.manifest["checks"][0]["capabilities"] = ["core"]
        verification = self.verify(final=9, rewrite=False, legacy=True)
        original = copy.deepcopy(verification)
        report = build_report_data(self.root, verification)
        nodes = {node["id"]: node["validation"] for node in report["nodes"]}
        self.assertEqual(nodes["core"]["status"], "failed")
        self.assertEqual(nodes["core"]["evidence"]["category"], "failed")
        self.assertEqual(nodes["app"]["evidence"]["category"], "related_only")
        self.assertEqual(nodes["shared"]["evidence"]["category"], "unverified")
        self.assertEqual(nodes["app"]["status"], "unknown")
        self.assertEqual(nodes["shared"]["status"], "unknown")
        self.assertFalse(nodes["app"]["executed"])
        self.assertEqual(nodes["app"]["checks"], [])
        self.assertEqual(nodes["app"]["context"]["status"], "failed")
        # The context is about the container and what it holds: the descendant's check passed on the
        # original and fails on the candidate, and both sides say so.
        self.assertEqual((nodes["app"]["context"]["executed"], nodes["app"]["context"]["baseline_status"],
                          nodes["app"]["context"]["candidate_status"]), (True, "passed", "failed"))
        self.assertEqual(nodes["app"]["related_checks"][0]["name"], "value")
        self.assertEqual(report["summary"]["status_counts"]["failed"], 1)
        self.assertEqual(report["summary"]["aggregate_status_counts"]["failed"], 2)
        self.assertEqual(report["summary"]["verification_status"], "regressed")
        self.assertEqual(verification, original)
        self.assertEqual(next(item for item in build_obligation_ledger(verification)["records"]
                              if item["capability"] == "app")["status"], "failed")

    def test_a_containers_context_sums_up_its_descendants_checks_on_both_sides(self):
        # python-dotenv: the root container's context said its descendants' checks were verified and
        # executed, and gave both sides as not_run, although all ten checks had passed on the original
        # and on the candidate. The two sides were the container's own, which has no check.
        report = build_report_data(self.root, self.verify(), mapping=self.mapping)
        nodes = {node["id"]: node["validation"] for node in report["nodes"]}
        context = nodes["app"]["context"]
        self.assertEqual((context["scope"], context["executed"], [check["name"] for check in context["checks"]]),
                         ("capability_and_descendants", True, ["value"]))
        self.assertEqual((context["baseline_status"], context["candidate_status"]), ("passed", "passed"))
        # What is known of the container itself stays what it was: no check of its own, nothing run for it.
        self.assertEqual((nodes["app"]["status"], nodes["app"]["executed"], nodes["app"]["baseline_status"],
                          nodes["app"]["candidate_status"]), ("unknown", False, "not_run", "not_run"))
        # A capability with its own check reads the same either way.
        self.assertEqual((nodes["core"]["context"]["baseline_status"], nodes["core"]["context"]["candidate_status"],
                          nodes["core"]["baseline_status"], nodes["core"]["candidate_status"]),
                         ("passed", "passed", "passed", "passed"))

    def test_shared_check_needs_explicit_targets_for_local_failure(self):
        verification = self.verify(final=9)
        mapping = {"schema_version": 1, "capabilities": self.mapping["capabilities"]}
        report = build_report_data(self.root, verification, mapping=mapping)
        self.assertTrue(all(node["validation"]["status"] == "unknown" for node in report["nodes"]))
        self.assertTrue(all(not node["validation"]["executed"] for node in report["nodes"]))
        unassigned = report["summary"]["unattributed_checks"]
        self.assertEqual([(check["name"], check["status"]) for check in unassigned], [("value", "regressed")])
        self.assertEqual(unassigned[0]["target_capabilities"], [])
        self.assertEqual(unassigned[0]["attribution"], "unattributed")
        self.assertEqual(report["summary"]["verification_tests"]["failed"], 1)
        targeted = build_report_data(self.root, verification, mapping=self.mapping)
        nodes = {node["id"]: node["validation"] for node in targeted["nodes"]}
        self.assertEqual(nodes["core"]["status"], "failed")
        self.assertEqual(nodes["shared"]["status"], "unknown")
        self.assertEqual(nodes["app"]["status"], "unknown")
        self.assertEqual(nodes["core"]["checks"][0]["target_capabilities"], ["core"])
        self.assertEqual(nodes["core"]["checks"][0]["attribution"], "report_mapping")
        self.assertEqual(nodes["shared"]["related_checks"][0]["name"], "value")

    def test_unscoped_failure_remains_visible_without_blame_until_targeted(self):
        self.manifest["checks"][0]["capabilities"] = []
        verification = self.verify(final=9, rewrite=False, legacy=True)
        report = build_report_data(self.root, verification)
        self.assertTrue(all(node["validation"]["status"] == "unknown" for node in report["nodes"]))
        self.assertEqual(report["summary"]["unattributed_checks"][0]["candidate_status"], "failed")
        self.assertEqual(report["summary"]["verification_status"], "regressed")
        targeted = build_report_data(self.root, verification, mapping={
            "schema_version": 1, "capabilities": {}, "check_targets": {"value": ["core"]},
        })
        self.assertEqual([node["id"] for node in targeted["nodes"] if node["validation"]["status"] == "failed"], ["core"])

    def test_related_passes_do_not_make_untested_nodes_green(self):
        verification = self.verify()
        report = build_report_data(self.root, verification)
        self.assertTrue(all(node["validation"]["status"] == "unknown" for node in report["nodes"]))
        self.assertEqual(report["summary"]["verification_status"], "checks_passed")
        self.assertEqual(report["summary"]["unattributed_checks"][0]["candidate_status"], "passed")
        self.assertEqual(report["summary"]["evidence_counts"]["related_passed"], 3)
        self.assertEqual(report["summary"]["status_counts"]["verified"], 0)

    def test_single_declared_capability_is_a_direct_target_by_default(self):
        self.manifest["checks"][0]["capabilities"] = ["core"]
        verification = self.verify(final=9, rewrite=False, legacy=True)
        report = build_report_data(self.root, verification)
        core = next(node["validation"] for node in report["nodes"] if node["id"] == "core")
        self.assertEqual(core["status"], "failed")
        self.assertEqual(core["checks"][0]["attribution"], "single_capability")

    def test_direct_parent_check_can_fail_parent(self):
        self.manifest["checks"].append({**self.manifest["checks"][0], "name": "application", "capabilities": ["app"]})
        verification = self.verify(final=9)
        report = build_report_data(self.root, verification, mapping=self.mapping)
        parent = next(node["validation"] for node in report["nodes"] if node["id"] == "app")
        self.assertEqual(parent["status"], "failed")
        self.assertEqual([check["name"] for check in parent["checks"]], ["application"])
        self.assertEqual([check["name"] for check in parent["related_checks"]], ["value"])

    def test_parent_direct_pass_is_not_overridden_by_child_failure(self):
        self.manifest["checks"].append({"name": "application", "capabilities": ["app"],
                                        "argv": [sys.executable, "-c", "print('application')"], "compare": "output"})
        verification = self.verify(final=9)
        report = build_report_data(self.root, verification, mapping=self.mapping)
        parent = next(node["validation"] for node in report["nodes"] if node["id"] == "app")
        self.assertEqual(parent["status"], "verified")
        self.assertEqual(parent["evidence"]["category"], "direct_passed")
        self.assertEqual(parent["evidence"]["direct"]["passed"], 1)
        self.assertEqual(parent["evidence"]["related"]["failed"], 1)
        self.assertEqual(parent["context"]["status"], "failed")
        self.assertEqual(report["summary"]["verification_status"], "regressed")

    def test_failed_baseline_is_preserved(self):
        verification = self.verify(initial=9)
        report = build_report_data(self.root, verification, mapping=self.mapping)
        core = next(node for node in report["nodes"] if node["id"] == "core")
        self.assertNotEqual(core["validation"]["status"], "verified")
        self.assertEqual(core["validation"]["evidence"]["category"], "unverified")
        self.assertEqual(core["validation"]["evidence"]["direct"]["passed"], 0)
        self.assertEqual(core["validation"]["checks"][0]["baseline_status"], "failed")

    def test_unrun_checks_and_saved_badges_remain_unknown(self):
        verification = self.verify(checks=False)
        verification["obligation_ledger"] = {"records": [{"capability": "core", "status": "verified"}], "summary": {"complete": True}}
        report = build_report_data(self.root, verification, mapping={
            "schema_version": 1, "capabilities": self.mapping["capabilities"],
        })
        self.assertTrue(all(node["validation"]["status"] == "unknown" for node in report["nodes"]))
        self.assertTrue(all(not node["validation"]["executed"] for node in report["nodes"]))

    def test_retired_scope_is_not_counted_as_verified(self):
        self.manifest["checks"][0]["capabilities"] = ["core"]
        plan = plan_capabilities(self.root, self.manifest, 100, excluded=["shared"])
        baseline = capture_capability_baseline(self.root, plan, allow_execution=True)
        verification = verify_capability_scope(self.root, baseline["baseline_path"], allow_execution=True)
        report = build_report_data(self.root, verification, mapping={"schema_version": 1, "capabilities": {
            "core": ["api.py", "old_core.py"],
        }})
        retired = next(node for node in report["nodes"] if node["id"] == "shared")
        self.assertEqual(retired["validation"]["status"], "retired")
        self.assertEqual(retired["validation"]["evidence"]["category"], "retired")
        self.assertEqual(report["summary"]["status_counts"]["retired"], 1)
        self.assertEqual(report["scope"]["removed"], ["shared"])
        self.assertEqual(retired["selection_reason"], "not_retained")
        attribution = report["summary"]["size_attribution"]
        self.assertTrue(attribution["estimate_only"])
        self.assertIn("old_core.py", attribution["shared_scope_files"])
        self.assertEqual(attribution["scope_reduction_estimate"]["tokens"], 0)
        self.assertIsNone(retired["loc"]["after"])
        parent = next(node for node in report["nodes"] if node["id"] == "app")
        self.assertEqual(parent["loc"]["after"], 13)
        self.assertEqual(parent["loc"]["mapping_status"], "mapped")

    def test_source_tests_explicit_inputs_and_plan_identity_cannot_be_stale(self):
        verification = self.verify()
        for name in ["compact.py", "tests/check.py", "fixture.bin"]:
            path = self.root / name
            content = path.read_bytes()
            path.write_bytes(content + b"\n# changed\n")
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "binding|inputs changed"):
                build_report_data(self.root, verification, mapping=self.mapping)
            path.write_bytes(content)
        changed = copy.deepcopy(verification)
        changed["plan"]["name"] = "Another plan"
        with self.assertRaisesRegex(ValueError, "plan binding"):
            build_report_data(self.root, changed)

    def test_mapping_rejects_unknown_capabilities_and_outside_or_non_source_paths(self):
        verification = self.verify()
        for cap, names in [("unknown", ["api.py"]), ("core", ["../secret.py"]), ("core", ["/tmp/secret.py"]),
                           ("core", ["tests/check.py"]), ("core", ["old_core.py"])]:
            with self.subTest(cap=cap, names=names), self.assertRaises(ValueError):
                build_report_data(self.root, verification, mapping={"schema_version": 1, "capabilities": {cap: names}})

    def test_check_targets_reject_unknown_names_ids_and_scope_expansion(self):
        verification = self.verify()
        for targets in [None, [], {"unknown": ["core"]}, {"value": "core"}, {"value": ["unknown"]},
                        {"value": ["app"]}, {"value": ["core", "core"]}, {"value": [{}]}]:
            with self.subTest(targets=targets), self.assertRaises(ValueError):
                build_report_data(self.root, verification, mapping={**self.mapping, "check_targets": targets})

    def test_targeting_does_not_change_serialized_verification_ledger(self):
        verification = self.verify(final=9)
        out = self.base / "failed-site"
        write_report_site(self.root, verification, out, mapping=self.mapping)
        evidence = json.loads((out / "evidence.json").read_text())
        report = json.loads((out / "data.json").read_text())
        self.assertEqual(evidence["status"], "regressed")
        self.assertEqual(evidence["checks"][0]["capabilities"], ["core", "shared"])
        self.assertEqual(evidence["obligation_ledger"]["summary"]["failed"], 3)
        self.assertFalse(evidence["obligation_ledger"]["summary"]["complete"])
        self.assertEqual(report["summary"]["status_counts"]["failed"], 1)
        self.assertEqual(report["summary"]["evidence_counts"]["failed"], 1)
        with (out / "metrics.csv").open(newline="") as handle:
            metrics = {row["capability_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(metrics["core"]["evidence_category"], "failed")
        self.assertEqual(metrics["core"]["direct_checks"], "1")
        self.assertEqual(metrics["core"]["related_checks"], "0")
        self.assertEqual(metrics["app"]["validation_status"], "unknown")
        self.assertEqual(metrics["app"]["evidence_category"], "related_only")
        self.assertEqual(metrics["app"]["related_checks_failed"], "1")
        parent = next(node for node in report["nodes"] if node["id"] == "app")
        self.assertEqual(parent["validation"]["context"]["status"], "failed")

    def test_site_is_public_summary_with_bound_manifest_and_no_private_payload(self):
        self.manifest["name"] = "Example </script><img src=x onerror=alert(1)>"
        verification = self.verify()
        verification["private_note"] = "PRIVATE_REPORT_SECRET"
        verification["checks"][0]["current"]["stdout"] = "PRIVATE_REPORT_SECRET"
        verification["checks"][0]["current"]["argv"] = ["/private/command", "PRIVATE_REPORT_SECRET"]
        out = self.base / "public"
        receipt = write_report_site(self.root, verification, out, mapping=self.mapping)
        self.assertEqual(receipt["status"], "generated")
        manifest = json.loads((out / "nanolize-report-site.json").read_text())
        self.assertTrue(manifest["public_safe"])
        self.assertEqual({row["path"] for row in manifest["files"]}, {"index.html", "data.json", "evidence.json", "metrics.csv"})
        for row in manifest["files"]:
            contents = (out / row["path"]).read_bytes()
            self.assertEqual(row["sha256"], hashlib.sha256(contents).hexdigest())
            self.assertNotIn(b"PRIVATE_REPORT_SECRET", contents)
            self.assertNotIn(str(self.root).encode(), contents)
        self.assertNotIn("</script><img", (out / "index.html").read_text())
        with self.assertRaises(FileExistsError):
            write_report_site(self.root, verification, out, mapping=self.mapping)
        with self.assertRaisesRegex(ValueError, "outside"):
            write_report_site(self.root, verification, self.root / "public", mapping=self.mapping)

    def test_a_report_says_whether_its_job_had_a_structure_index_in_a_state_and_a_code_alone(self):
        # Before: nothing in a report said that its job ran without a structure index, or unbound. A delivery
        # now hands the report what the job read from its own records (scope_check.structure_index): the
        # summary carries the state and the reason's code, and the page's script has the sentence for it.
        verification = self.verify()
        plain = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("structure_index", plain["summary"])
        for given in ({"state": "none", "reason": None}, {"state": "none", "reason": "index_not_current"},
                      {"state": "unbound", "reason": "bind_missing"}, {"state": "unbound", "reason": "source_untracked"},
                      {"state": "bound", "reason": None}):
            with self.subTest(given=given):
                report = build_report_data(self.root, verification, mapping=self.mapping, structure_index=given)
                self.assertEqual(report["summary"]["structure_index"], given)
                # Nothing else of the report changes, and the state is part of what the report is.
                self.assertEqual({key: value for key, value in report["summary"].items() if key != "structure_index"},
                                 plain["summary"])
                self.assertNotEqual(report["report_id"], plain["report_id"])
        # A job that does not know says nothing, and so does a value that is no record of a job: such a
        # report is the report it always was.
        for given in (None, {"state": "unknown", "reason": None}, {"state": "unknown", "reason": "scope_check_unavailable"},
                      {"state": "partly"}, {"reason": "bind_missing"}, "none", ["none"]):
            with self.subTest(given=given):
                self.assertEqual(build_report_data(self.root, verification, mapping=self.mapping, structure_index=given), plain)
        # Only a code passes as a reason: a path, a sentence or anything else beside the two fields does not.
        for reason in ("/srv/owner/project/pkg/secret.py", "pkg/core.py", "Index Not Current", 7, ["bind_missing"]):
            with self.subTest(reason=reason):
                shown = build_report_data(self.root, verification, mapping=self.mapping, structure_index={
                    "state": "unbound", "reason": reason, "detail": "pkg/secret.py is untracked", "files": ["pkg/secret.py"]})
                self.assertEqual(shown["summary"]["structure_index"], {"state": "unbound", "reason": None})
        # A job without an index also says what that cost its scope check: the names of the check's classes it
        # did not make and of the ones it made from the import table alone. Names of classes pass, each once
        # and in the check's order; nothing else that is listed there does, and no other state carries them.
        from nanolize import scope_check
        cost = {"missing": list(scope_check.INDEX_ONLY), "reduced": list(scope_check.INDEX_REDUCED)}
        shown = build_report_data(self.root, verification, mapping=self.mapping,
                                  structure_index={"state": "none", "reason": None, "without_index": cost})
        self.assertEqual(shown["summary"]["structure_index"], {"state": "none", "reason": None, "without_index": cost})
        self.assertNotEqual(shown["report_id"], build_report_data(
            self.root, verification, mapping=self.mapping, structure_index={"state": "none", "reason": None})["report_id"])
        mixed = {"missing": ["hints", "pkg/secret.py", "hints", {"file": "pkg/secret.py"}, 7, "runs_at_import"],
                 "reduced": ["Kept Uses Removed", "kept_uses_removed"], "files": ["pkg/secret.py"]}
        shown = build_report_data(self.root, verification, mapping=self.mapping,
                                  structure_index={"state": "none", "reason": "index_not_current", "without_index": mixed})
        self.assertEqual(shown["summary"]["structure_index"], {"state": "none", "reason": "index_not_current", "without_index": {
            "missing": ["runs_at_import", "hints"], "reduced": ["kept_uses_removed"]}})
        for nothing in ({"missing": [], "reduced": []}, {"missing": ["pkg/secret.py"]}, {"missing": "hints"}, ["hints"], "hints"):
            with self.subTest(without_index=nothing):
                shown = build_report_data(self.root, verification, mapping=self.mapping,
                                          structure_index={"state": "none", "reason": None, "without_index": nothing})
                self.assertEqual(shown["summary"]["structure_index"], {"state": "none", "reason": None})
        for state in ("unbound", "bound"):
            shown = build_report_data(self.root, verification, mapping=self.mapping,
                                      structure_index={"state": state, "reason": None, "without_index": cost})
            self.assertEqual(shown["summary"]["structure_index"], {"state": state, "reason": None})
        # The written site: the data file and the page's own data carry it. (What the page's script makes of
        # it is tests/report-view.test.cjs: the script is in every report page, so its words in a page show nothing.)
        out = self.base / "site"
        write_report_site(self.root, verification, out, mapping=self.mapping,
                          structure_index={"state": "unbound", "reason": "bind_missing"})
        self.assertEqual(json.loads((out / "data.json").read_text())["summary"]["structure_index"],
                         {"state": "unbound", "reason": "bind_missing"})
        page = (out / "index.html").read_text()
        self.assertEqual(embedded_payload(page.encode())["report"]["summary"]["structure_index"],
                         {"state": "unbound", "reason": "bind_missing"})

    def test_a_report_names_the_codes_its_job_ran_on_before_the_one_that_delivered_it(self):
        # Before: nothing delivered said that a job was taken onto other nanolize code while it ran. Its
        # delivery puts the history beside the verification (job_tools.deliver.reported_verification), and
        # the report's summary carries it; a job that ran on one code gets the report it always got.
        verification = self.verify()
        plain = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("runtime_history", plain["summary"])
        history = [{"version": "1.0", "digest": "a" * 12, "left": "2026-11-28T18:13:39+00:00"}]
        report = build_report_data(self.root, {**verification, "runtime_history": history}, mapping=self.mapping)
        self.assertEqual(report["summary"]["runtime_history"], history)
        self.assertEqual({key: value for key, value in report["summary"].items() if key != "runtime_history"}, plain["summary"])
        self.assertNotEqual(report["report_id"], plain["report_id"])
        self.assertEqual(report["binding"], plain["binding"])  # beside the verification the job keeps, not in it
        # Version, 12 hex digits and a time, and nothing else: another shape gives the report it always was.
        told = build_report_data(self.root, {**verification, "runtime_history": [{**history[0], "path": "/opt/private"}]},
                                 mapping=self.mapping)
        self.assertEqual(told["summary"]["runtime_history"], history)
        # A code the job was taken onto and never ran on is said to be one.
        never = [history[0], {"version": "0.8.1", "digest": "b" * 12, "left": "2026-11-28T19:00:00+00:00", "started": False}]
        self.assertEqual(build_report_data(self.root, {**verification, "runtime_history": never},
                                           mapping=self.mapping)["summary"]["runtime_history"], never)
        for given in ([], [{"version": "1.0", "digest": "a" * 64, "left": "now"}], [{"version": "1.0"}], "1.0", {"a": 1}):
            with self.subTest(given=given):
                self.assertEqual(build_report_data(self.root, {**verification, "runtime_history": given},
                                                   mapping=self.mapping), plain)

    def test_a_report_says_in_two_counts_that_the_delivered_code_holds_removed_capabilities_files_again(self):
        # Before: a delivery said in its result that its code held files of removed capabilities again, and its
        # report site said nothing. A delivery now puts two counts beside the verification it hands the report
        # (job_tools.deliver.reported_verification), and the summary carries them: no path, no capability's id.
        verification = self.verify()
        plain = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("scope_drift", plain["summary"])
        report = build_report_data(self.root, {**verification, "scope_drift": {"files": 3, "capabilities": 2}},
                                   mapping=self.mapping)
        self.assertEqual(report["summary"]["scope_drift"], {"files": 3, "capabilities": 2})
        self.assertEqual({key: value for key, value in report["summary"].items() if key != "scope_drift"}, plain["summary"])
        self.assertNotEqual(report["report_id"], plain["report_id"])  # what it says is part of what the report is
        # The report is still bound to the verification the job keeps: the counts stand beside it, not in it.
        self.assertEqual(report["binding"], plain["binding"])
        # Two counts above zero and nothing else: what a result holds beside them (the capabilities' ids), a
        # path, a count that is none or a value of another shape gives the report it always was.
        told = build_report_data(self.root, {**verification, "scope_drift": {
            "files": 3, "capabilities": 2, "paths": ["pkg/secret.py"], "ids": {"secret": 3}}}, mapping=self.mapping)
        self.assertEqual(told["summary"]["scope_drift"], {"files": 3, "capabilities": 2})
        self.assertNotIn("secret", json.dumps(told))
        for given in ({"files": 3, "capabilities": {"extra": 3}}, {"files": ["extra.py"], "capabilities": 1},
                      {"files": 0, "capabilities": 0}, {"files": 3, "capabilities": 0}, {"files": True, "capabilities": 1},
                      {"files": "3", "capabilities": 2}, {"files": 3}, {}, None, "3 files", [3, 2]):
            with self.subTest(given=given):
                self.assertEqual(build_report_data(self.root, {**verification, "scope_drift": given}, mapping=self.mapping),
                                 plain)
        # The written site carries it in its data file and in the page's own data.
        out = self.base / "drift-site"
        write_report_site(self.root, {**verification, "scope_drift": {"files": 3, "capabilities": 2}}, out, mapping=self.mapping)
        self.assertEqual(json.loads((out / "data.json").read_text())["summary"]["scope_drift"], {"files": 3, "capabilities": 2})
        self.assertEqual(embedded_payload((out / "index.html").read_bytes())["report"]["summary"]["scope_drift"],
                         {"files": 3, "capabilities": 2})

    def test_a_report_has_no_task_effort_whatever_its_verification_carries(self):
        # A job does not assess task effort and a report has no section for it. A verification that
        # carries an assessment all the same gets the report it would get without one.
        verification = self.verify()
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("task_effort", report)
        carried = {**verification, "task_effort": {"status": "passed", "tasks": [
            {"id": "modify", "capabilities": ["core"], "prompt": "PRIVATE_TASK_PROMPT"}]}}
        shown = build_report_data(self.root, carried, mapping=self.mapping)
        self.assertEqual({key: value for key, value in shown.items() if key not in {"binding", "report_id"}},
                         {key: value for key, value in report.items() if key not in {"binding", "report_id"}})
        out = self.base / "public"
        write_report_site(self.root, carried, out, mapping=self.mapping)
        for name in ("index.html", "data.json", "evidence.json", "metrics.csv"):
            contents = (out / name).read_text()
            for word in ("PRIVATE_TASK_PROMPT", "task_effort", "task-effort"):
                self.assertNotIn(word, contents, name)

    def test_no_page_holds_the_task_effort_record_that_an_older_versions_verification_carries(self):
        # A job of an older version wrote its task assessment into its verification.json, the tasks'
        # prompts and the findings included. This version neither reads nor shows such a record: the
        # local page, the report site's files and a public preview of a page hold nothing of it.
        # Before: the local page embedded the record as it was stored.
        verification = self.verify()
        carried = {**verification, "task_effort": {"status": "passed", "safe_feedback": ["PRIVATE_FINDING"], "tasks": [
            {"id": "modify", "capabilities": ["core"], "prompt": "PRIVATE_TASK_PROMPT"}]}}
        # The page of a verification is the page it would be without the record.
        direct = Path(write_capability_view(carried["plan"], self.base / "direct.html", carried))
        plain = Path(write_capability_view(verification["plan"], self.base / "plain.html", verification))
        self.assertEqual(direct.read_text(), plain.read_text())
        # The command that renders a saved verification: its page and its report site.
        saved, mapping, page, site = (self.base / name for name in ("verification.json", "mapping.json", "report.html", "site"))
        saved.write_text(json.dumps(carried))
        mapping.write_text(json.dumps(self.mapping))
        with contextlib.redirect_stdout(io.StringIO()):
            main(["report", str(self.root), "--verification", str(saved), "--html", str(page), "--site", str(site),
                  "--mapping", str(mapping), "--json"])
        self.assertEqual(embedded_payload(page.read_text())["verification"]["checks"], verification["checks"])
        documents = {file.name: file.read_text() for file in (direct, page, *site.iterdir())}
        self.assertEqual(set(documents), {"direct.html", "report.html", "index.html", "data.json", "evidence.json",
                                          "metrics.csv", "nanolize-report-site.json"})
        documents.update({"public " + file.name: render_public_preview(file, EXPIRY).decode() for file in (direct, page)})
        for name, document in documents.items():
            for word in ("PRIVATE_TASK_PROMPT", "PRIVATE_FINDING", '"task_effort"'):
                self.assertNotIn(word, document, name)

    def test_a_job_with_performance_acceptance_reports_what_it_measured_and_each_capabilitys_benchmarks(self):
        verification = self.verify()
        summary = performance_summary()
        verification["performance"] = {**summary, "capabilities": {
            **summary["capabilities"], "tests/nanolize_contracts/core/bench_parse.py": summary["capabilities"]["core"]}}
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertEqual(report["summary"]["performance"], summary)
        self.assertEqual(report["performance"], summary)
        nodes = {node["id"]: node for node in report["nodes"]}
        self.assertEqual(nodes["core"]["performance"], {"criteria": 2, "passed": 1, "slower": 1, "inconclusive": 0})
        self.assertEqual([key for key, node in nodes.items() if "performance" in node], ["core"],
                         "a capability without a benchmark that is a criterion says nothing")
        out = self.base / "public"
        write_report_site(self.root, verification, out, mapping=self.mapping)
        self.assertEqual(json.loads((out / "data.json").read_text())["summary"]["performance"], summary)
        self.assertEqual(json.loads((out / "evidence.json").read_text())["performance"], summary)
        self.assertIn('"largest_slower_percent": 43.0', (out / "index.html").read_text())

    def test_no_file_function_or_sentence_of_a_benchmark_reaches_a_report(self):
        # The owner's record of a comparison names every benchmark and keeps every sample. Handed to a
        # report in the summary's place, it leaves the few numbers the two have in common and no more.
        verification = self.verify()
        verification["performance"] = performance_record()
        out = self.base / "public"
        write_report_site(self.root, verification, out, mapping=self.mapping)
        data = json.loads((out / "data.json").read_text())
        self.assertEqual(data["performance"], {"status": "failed", "tolerance_percent": 20, "repetitions": 5})
        self.assertFalse(any("performance" in node for node in data["nodes"]))
        for name in ("index.html", "data.json", "evidence.json", "metrics.csv"):
            contents = (out / name).read_text()
            for private in PERFORMANCE_PRIVATE:
                self.assertNotIn(private, contents, name)

    def test_a_job_that_measures_what_the_project_declares_reports_the_projects_claims(self):
        # Such a job's delivery lists the claims of the owner's setting, each with where it stands in the project's
        # own documents, what is measured and how it ended (performance_evidence.claim_rows): the report holds
        # them as a page may show them, for the page to list under what it says of the comparison
        # (tests/report-view.test.cjs). A measured row says whether the delivered code was compared.
        from nanolize import performance_evidence
        verification = self.verify()
        claims = [
            {"id": "parse-speed", "device": "cpu", "status": "measured", "compared": True, "gpus": 0, "outcome": "passed",
             "capability": "core", "source": {"file": "README.md", "line": 21, "quote": "Parses a million rows in under a second"},
             "kind": "statement", "measures": "Parsing a large table.", "criteria": 2},
            {"id": "train-speed", "device": "gpu", "status": "measured", "compared": True, "gpus": 1, "outcome": "slower",
             "capability": "core", "source": {"file": "docs/speed.md", "line": 7, "quote": "Trains in two hours on 8 GPUs"},
             "kind": "statement", "measures": "One training step.", "claimed_gpus": 8, "criteria": 1},
            {"id": "tokenize", "device": "cpu", "status": "measured", "compared": True, "gpus": 0, "reason": "slowdown_not_detected",
             "capability": "shared", "source": {"file": "benchmarks/run.py", "line": 3}, "kind": "benchmark",
             "measures": "Tokenizing a corpus.", "criteria": 0},
            {"id": "eval-speed", "device": "gpu", "status": "not_measured", "gpus": 0, "reason": "no_gpu_available",
             "capability": "core", "source": {"file": "README.md", "line": 30, "quote": "Evaluation is fast"},
             "kind": "statement", "measures": "One evaluation pass.", "claimed_gpus": 2}]
        summary = {**performance_summary(), "scope": "declared", "claims": claims, "gpu_models": ["Model A 80GB"]}
        verification["performance"] = summary
        # What a page may show of the rows (the fields that have their form): every claim, with its source and sentence.
        shown = performance_evidence.claim_rows(claims)
        self.assertEqual([(row["id"], row["status"], row["device"]) for row in shown], [
            ("parse-speed", "measured", "cpu"), ("train-speed", "measured", "gpu"), ("tokenize", "measured", "cpu"),
            ("eval-speed", "not_measured", "gpu")])
        self.assertEqual([(row["source"], row["measures"]) for row in shown], [(row["source"], row["measures"]) for row in claims])
        self.assertEqual((shown[1]["claimed_gpus"], shown[1]["outcome"], shown[2]["reason"], shown[3]["reason"]),
                         (8, "slower", "slowdown_not_detected", "no_gpu_available"))
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertEqual(report["summary"]["performance"], performance_evidence.public_view(summary))
        self.assertEqual(report["performance"]["claims"], shown)
        self.assertEqual(report["performance"]["gpu_models"], ["Model A 80GB"])
        out = self.base / "public"
        write_report_site(self.root, verification, out, mapping=self.mapping)
        self.assertEqual(json.loads((out / "data.json").read_text())["summary"]["performance"]["claims"], shown)
        self.assertEqual(embedded_payload((out / "index.html").read_text())["report"]["summary"]["performance"]["claims"], shown)
        # A job that measures its leaves names its scope and lists no claim: its report is the one it always was, with the word.
        leaves = build_report_data(self.root, {**verification, "performance": {**performance_summary(), "scope": "leaves"}},
                                   mapping=self.mapping)
        self.assertEqual(leaves["summary"]["performance"], {**performance_summary(), "scope": "leaves"})

    def test_a_project_that_declares_no_performance_is_reported_as_that_and_as_nothing_else(self):
        # Nothing was measured and nothing was to be held: the report says the status, which the page says in
        # one sentence, and no capability has counts of benchmarks.
        verification = self.verify()
        verification["performance"] = {
            "status": "not_declared", "tolerance_percent": 20, "repetitions": 5, "benchmarks": 0, "criteria": 0,
            "scope": "declared", "claims": [], "not_criteria": {"total": 0, "by_reason": {}},
            "leaves": {"measured": 0, "without_criteria": 0}, "repairs": {"used": 0, "max": 2}, "rolled_back_optimizations": 0}
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertEqual((report["performance"]["status"], report["performance"]["claims"]), ("not_declared", []))
        self.assertEqual(report["summary"]["performance"], report["performance"])
        self.assertFalse(any("performance" in node for node in report["nodes"]))
        for key in ("passed", "slower", "error", "timed_out", "inconclusive", "largest_slower_percent", "place", "capabilities"):
            self.assertNotIn(key, report["performance"], key)

    def test_every_reason_a_claim_is_not_measured_for_has_words_in_the_report(self):
        # The page says in a few plain words why a claim of the project is not measured (report.js, claimReasons):
        # the codes are the contract's own list, each with its words and none besides.
        from nanolize import performance
        script = (Path(__file__).resolve().parents[1] / "src" / "nanolize" / "assets" / "report.js").read_text(encoding="utf-8")
        worded = re.search(r"const claimReasons = \{(.*?)\};", script, re.S).group(1)
        self.assertEqual(sorted(re.findall(r'\b([a-z_]+):"', worded)), sorted(performance.NOT_MEASURED))

    def test_a_job_without_performance_acceptance_has_no_performance_in_its_report(self):
        verification = self.verify()
        report = build_report_data(self.root, verification, mapping=self.mapping)
        self.assertNotIn("performance", json.dumps(report))
        out = self.base / "public"
        write_report_site(self.root, verification, out, mapping=self.mapping)
        for name in ("data.json", "evidence.json", "metrics.csv"):
            self.assertNotIn("performance", (out / name).read_text(), name)
        # A record that is no summary of a comparison is no performance either: the report is the same one.
        for value in ({}, {"status": "not_evaluated", "reason": "no_contract"}):
            shown = build_report_data(self.root, {**verification, "performance": value}, mapping=self.mapping)
            self.assertEqual({key: value for key, value in shown.items() if key not in {"binding", "report_id"}},
                             {key: value for key, value in report.items() if key not in {"binding", "report_id"}})

    def test_installation_must_bind_the_same_candidate(self):
        verification = self.verify()
        installation = {"operation": "installation_check", "status": "passed", "git_head": verification["candidate_git_head"],
                        **{key: verification[key] for key in ["repository_id", "candidate_source_sha256", "candidate_contract_sha256"]},
                        "results": [{"status": "passed", "stdout": "private output"}], "environment_metadata_complete": True}
        report = build_report_data(self.root, verification, installation=installation)
        self.assertEqual(report["installation"]["checks_passed"], 1)
        self.assertNotIn("private output", json.dumps(report))
        installation["candidate_source_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "different candidate"):
            build_report_data(self.root, verification, installation=installation)


if __name__ == "__main__":
    unittest.main()
