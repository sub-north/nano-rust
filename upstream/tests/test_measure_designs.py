# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""scripts/measure_designs.py: what it counts from a made-up job directory, what it never prints
unasked, and that the names it reads a design by are the design's own."""

import contextlib
import importlib.util
import inspect
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from nanolize import execution, leaf_test_design
from nanolize.leaf_assignment import DESIGNED_TESTS

ROOT = Path(__file__).resolve().parents[1]
JOB = "0123456789abcdef0123456789abcdef"  # a job's directory is named by its id, which is nobody else's to read
SENTENCE = "The second test asserts the order of a private list."
START = 1_800_000_000.0


def script():
    spec = importlib.util.spec_from_file_location("measure_designs", ROOT / "scripts/measure_designs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def path_of(leaf, name):
    return DESIGNED_TESTS + leaf + "/" + name


class MadeUpJob(unittest.TestCase):
    """One job with every phase of a design, one that kept its record alone, one without a record."""

    def setUp(self):
        self.script = script()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "runs"
        self.job = self.root / "state" / "jobs" / JOB
        self.calls = self.root / "model-calls"
        self.count = 0
        alpha, beta, other = (path_of("alpha", "test_values.py"), path_of("beta", "scenario_report.py"),
                              path_of("beta", "test_report.py"))
        write(self.job / "designed-tests.json", {
            "schema_version": 1, "leaves": ["alpha", "beta", "gamma", "delta", "zeta"],
            "accepted": [{"path": alpha, "capability": "alpha"}, {"path": path_of("beta", "test_kept.py"), "capability": "beta"},
                         {"path": path_of("beta", "test_weak.py"), "capability": "beta", "pinned": True}],
            "rejected": [
                {"round": 1, "capability": "alpha", "path": path_of("alpha", "test_private.py"),
                 "reasons": ["private_name", "names: _cache"]},
                {"round": 2, "capability": "beta", "path": path_of("beta", "test_slow.py"),
                 "reasons": ["not_passing_on_original"]},
                {"round": "review", "capability": "alpha", "path": alpha, "reasons": ["reviewer_veto", SENTENCE]},
                {"round": "review", "capability": "beta", "path": beta, "reasons": ["reviewer_veto", "It shows nothing."]},
                {"round": "review", "capability": "beta", "path": other, "reasons": ["reviewer_veto", "It repeats a test."]},
                {"round": 3, "capability": "beta", "path": other, "reasons": ["import_only_knockout_failure"]},
                {"round": "scope-2", "capability": "beta", "path": path_of("beta", "test_wide.py"),
                 "reasons": ["fails_without_removed_capabilities"]},
                {"round": "final", "capability": "beta", "path": path_of("beta", "test_late.py"),
                 "reasons": ["A sentence where a code belongs."]}],
            "unrevised": [{"round": 1, "capability": "alpha", "path": path_of("alpha", "test_private.py")}],
            "runner_failures": [{"round": 1, "capability": "gamma", "status": "other_ecosystem"},
                                # A job that designs in several calls records such a leaf with each of them.
                                {"round": 1, "capability": "gamma", "status": "other_ecosystem"},
                                {"round": 1, "capability": "delta", "status": "not_collected", "detail": "No test."},
                                {"round": 1, "capability": "zeta", "status": "no_export_in_contract", "detail": "Words."},
                                {"round": 2, "capability": "beta", "status": "timeout"}]})
        # Round 1: two designers side by side; the cost of one is beside its session, of the other in the
        # run's own folder under a path the job no longer has (it was moved).
        self.session("round-1/alpha", 600, start=START, dollars=3.0, beside=True, answer={"tests": [{"path": alpha}]})
        self.session("round-1/beta", 300, start=START + 60, dollars=1.5, moved=True)
        self.session("round-2/beta", 120, start=START + 1000, dollars=0.5)
        self.session("review", 240, start=START + 2000, dollars=2.0, answer={"verdicts": [
            {"path": alpha, "accept": False, "reason": SENTENCE, "ground": "implementation_detail"},
            {"path": beta, "accept": False, "reason": "It shows nothing."},
            {"path": other, "accept": False, "reason": "It repeats a test.", "ground": "a_reviewers_own_word"},
            {"path": path_of("beta", "test_kept.py"), "accept": True, "reason": ""}]})
        # The round after the review: alpha's designer returns its file, beta's returns one of its two; the
        # finishing session of beta's has no record of its cost, and its times are its files' dates.
        self.session("round-3/alpha", 60, start=START + 3000, dollars=0.25, answer={"tests": [{"path": alpha}]})
        self.session("round-3/beta-b2", 30, start=START + 3000, dollars=0.25)
        self.session("round-3/beta-b2/finish", 90, dated=(START + 3030, START + 3120),
                     answer={"tests": [{"path": other}], "scenarios": []})
        self.session("review-2/1", 60, start=START + 3300, dollars=0.75, complete=False, answer={"verdicts": [
            {"path": alpha, "accept": True, "reason": ""}]})
        self.session("review-exclusions/alpha", 30, start=START + 4000, dollars=0.1)
        self.session("tree/runner-of-the-project", 999, start=START, dollars=99.0)  # the project's own folder: no session
        # A job of which only the record is left, as an older nanolize wrote it: several calls, no ground.
        self.old = self.root / "older" / "fedcba9876543210fedcba9876543210"
        write(self.old / "designed-tests.json", {
            "accepted": [], "pinned": [{"path": path_of("epsilon", "test_pinned.py"), "capability": "epsilon"}],
            "rejected": [{"round": "review", "capability": "epsilon", "path": path_of("epsilon", "test_pinned.py"),
                          "reasons": ["reviewer_veto", "Too weak."]},
                         {"round": "review", "capability": "epsilon", "path": path_of("epsilon", "test_gone.py"),
                          "reasons": ["not_reviewed", "review_timeout"]},
                         "not an object"],
            "runner_failures": None, "calls": [{"rejected": []}, {"rejected": []}]})
        (self.root / "stopped" / "design").mkdir(parents=True)  # a job that ended before it had a record
        (self.root / "node_modules" / "package" / "design").mkdir(parents=True)  # no job: a dependency's folder

    def session(self, place, seconds, start=None, dollars=None, beside=False, moved=False, complete=True, dated=None,
                answer=None):
        runner = self.job / "design" / place / "runner"
        write(runner / "request.json", {"role": "test_designer"})
        write(runner / "run.json", {"duration_seconds": seconds, "status": "completed"})
        write(runner / "result.json", answer or {})
        if dated is not None:
            os.utime(runner / "request.json", (dated[0], dated[0]))
            os.utime(runner / "run.json", (dated[1], dated[1]))
            return
        self.count += 1
        record = runner / "claude-session" if beside else self.calls / ("call-%d" % self.count)
        result = str(runner / "result.json")
        write(record / "metadata.json", {"started": start, "role": "test_designer", "result_path": (
            result.replace(str(self.root), "/somewhere/else") if moved else result)})
        write(record / "result.json", {"seconds": seconds, "cost_usd": dollars, "cost_complete": complete})

    def run_script(self, *arguments):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(self.script.main([str(self.root), *arguments]), 0)
        return out.getvalue()

    def test_the_numbers_of_a_job_with_every_phase(self):
        measured = json.loads(self.run_script("--json"))
        self.assertEqual(measured["rounds"], 2)
        self.assertEqual([job["job"] for job in measured["jobs"]], ["job 1", "job 2", "job 3"])
        job = next(item for item in measured["jobs"] if item["sessions"])
        self.assertEqual((job["leaves"], job["accepted"], job["pinned"], job["refused"], job["unrevised"]), (5, 2, 1, 8, 1))
        self.assertEqual(job["refusals"], [
            {"stage": "final", "code": "(no code)", "files": 1},
            {"stage": "review", "code": "reviewer_veto", "files": 3},
            {"stage": "round 1", "code": "private_name", "files": 1},
            {"stage": "round 2", "code": "not_passing_on_original", "files": 1},
            {"stage": "round 3 (after the review)", "code": "import_only_knockout_failure", "files": 1},
            {"stage": "scope-2", "code": "fails_without_removed_capabilities", "files": 1}])
        phases = job["phases"]
        self.assertEqual(sorted(phases), ["review", "review 2", "review of exclusions", "round 1", "round 2",
                                          "round 3 (after the review)"])
        # Round 1: 600 s and 300 s side by side, the second begun a minute later; both costs are found.
        self.assertEqual(phases["round 1"], {
            "sessions": 2, "session_minutes": 15.0, "elapsed_minutes": 10.0, "dollars": 4.5, "sessions_with_dollars": 2,
            "dollars_complete": True, "times_from_file_dates": False})
        self.assertEqual((phases["round 2"]["session_minutes"], phases["round 2"]["elapsed_minutes"],
                          phases["round 2"]["dollars"]), (2.0, 2.0, 0.5))
        # The round after the review: three sessions, one without a record of its call.
        after = phases["round 3 (after the review)"]
        self.assertEqual((after["sessions"], after["session_minutes"], after["elapsed_minutes"], after["dollars"],
                          after["sessions_with_dollars"], after["dollars_complete"], after["times_from_file_dates"]),
                         (3, 3.0, 2.0, 0.5, 2, False, True))
        # The loop: from the start of that round to the end of the second review, with what both cost.
        self.assertEqual((job["loop"]["sessions"], job["loop"]["session_minutes"], job["loop"]["elapsed_minutes"],
                          job["loop"]["dollars"], job["loop"]["dollars_complete"]), (4, 4.0, 6.0, 1.25, False))
        self.assertEqual(job["vetoes"], {
            "first_review": 3, "second_review": 0,
            "by_ground": {"(none named)": 1, "(not of the reviewer's list)": 1, "implementation_detail": 1},
            "first_review_files": {"accepted after its correction": 1,
                                   "lost: its designer did not return it": 1,
                                   "lost: refused after its correction (import_only_knockout_failure)": 1}})
        self.assertEqual(job["ecosystems"], ["python"])
        # The leaf that two calls recorded under one cause is one leaf that got no designer.
        self.assertEqual(job["no_designer"], {"no_export_in_contract": 1, "not_collected": 1, "other_ecosystem": 1})
        self.assertEqual(job["runner_failures"], {"timeout": 1})
        self.assertEqual((job["unreadable"], measured["total"]["unreadable"]), (False, 0))

    def test_a_record_that_holds_something_else_costs_its_own_numbers_alone(self):
        # A record is data an agent or a project may have written. One whose path is a list stopped the
        # script, and the numbers of every other job were lost with it.
        def numbers(job):
            return {key: value for key, value in job.items() if key != "job"}  # a job's number follows its place
        before = json.loads(self.run_script("--json"))
        vetoed = "tests/nanolize_contracts/a/test_x.py"
        odd = {"0123456789abcdef0123456789abcdef": {
            "accepted": [{"path": ["x"]}, {"path": 3, "pinned": True}], "pinned": [{"path": {"a": 1}}],
            "rejected": [{"round": "review", "capability": "a", "path": ["tests/x.py"], "reasons": ["reviewer_veto", "why"]},
                         {"round": {"a": 1}, "capability": "a", "path": None, "reasons": [["private_name"]]}],
            "runner_failures": [{"status": ["other_ecosystem"], "capability": ["a"]}]},
            # What no part of the script can make anything of: the reasons of a refusal are no list.
            "11111111111111112222222222222222": {
                "rejected": [{"round": "review", "capability": "a", "path": vetoed, "reasons": ["reviewer_veto", "why"]},
                             {"round": 3, "capability": "a", "path": vetoed, "reasons": {"0": "x"}}]}}
        for name, record in odd.items():
            write(self.root / "odd" / name / "designed-tests.json", record)
        after = json.loads(self.run_script("--json"))
        self.assertEqual(len(after["jobs"]), len(before["jobs"]) + 2)
        for job in before["jobs"]:  # every other job says what it said
            self.assertIn(numbers(job), [numbers(item) for item in after["jobs"]])
        added = [job for job in after["jobs"] if numbers(job) not in [numbers(item) for item in before["jobs"]]]
        self.assertEqual(sorted(job["unreadable"] for job in added), [False, True])
        read = next(job for job in added if not job["unreadable"])
        # What can be read of an odd record is counted: a veto of a file without a path, a refusal without a code.
        self.assertEqual((read["accepted"], read["pinned"], read["refused"], read["vetoes"]["first_review"]), (0, 0, 2, 1))
        self.assertEqual(read["refusals"], [{"stage": "(no code)", "code": "(no code)", "files": 1},
                                            {"stage": "review", "code": "reviewer_veto", "files": 1}])
        self.assertEqual((read["no_designer"], read["runner_failures"]), ({}, {"(no code)": 1}))
        unread = next(job for job in added if job["unreadable"])
        self.assertEqual((unread["refused"], unread["vetoes"]["first_review"], unread["record"]), (0, 0, False))
        self.assertEqual((after["total"]["unreadable"], after["total"]["sessions"]), (1, before["total"]["sessions"]))
        printed = self.run_script()
        self.assertIn("1 of them hold something that could not be read as a design's", printed)
        self.assertIn("its record or its sessions hold something that could not be read", printed)

    def test_a_reviewers_own_word_is_never_printed_as_a_ground(self):
        # A review takes any value as a verdict's ground. One written like a code went into the default
        # output, which names no job and quotes no reviewer.
        for arguments in ((), ("--json",), ("--names",)):
            printed = self.run_script(*arguments)
            self.assertNotIn("a_reviewers_own_word", printed)
            self.assertIn("(not of the reviewer's list)", printed)
            self.assertIn("implementation_detail", printed)
        # Where the list cannot be read, no word is taken for one of it.
        measured = self.script.measure(str(self.job), (), 2, ())  # no list: the code beside the script was not read
        self.assertEqual({veto["ground"] for veto in measured["vetoes"]}, {"(none named)", "(not of the reviewer's list)"})
        self.assertEqual(self.script.reviewer_grounds(), leaf_test_design.GROUNDS)

    def test_a_record_alone_and_a_job_without_one_are_read(self):
        measured = json.loads(self.run_script("--json"))
        old = next(item for item in measured["jobs"] if item["record"] and not item["sessions"])
        self.assertEqual((old["pinned"], old["refused"], old["unrevised"], old["phases"], old["loop"]), (1, 2, None, {}, None))
        self.assertEqual(old["vetoes"], {"first_review": 1, "second_review": 0, "by_ground": {"(none named)": 1},
                                         "first_review_files": {"kept as a pinned check": 1}})
        stopped = next(item for item in measured["jobs"] if not item["record"])
        self.assertEqual((stopped["sessions"], stopped["refused"], stopped["refusals"]), (0, 0, []))
        total = measured["total"]
        self.assertEqual((total["jobs"], total["with_record"], total["sessions"], total["refused"]), (3, 2, 9, 10))
        self.assertEqual(total["vetoes"]["first_review"], 4)
        self.assertEqual(total["ecosystems"], {"python": 2})

    def test_a_design_step_that_asked_nobody_is_counted_from_the_jobs_event(self):
        # Such a step ends before it has a design: the job holds no record of designed tests and no design/, so
        # it was no job directory here and its leaves were counted nowhere. Its event says the cause.
        asked, other = "f" * 32, "e" * 32
        step = {"phase": "baseline", "message": "No tests are designed: the command starts jest at a file that is not there.",
                "codes": ["test_runner_not_installed"]}
        write(self.root / "state" / "jobs" / asked / "public.json", {"status": "running", "events": [
            {"phase": "baseline", "message": "Captured."}, step, dict(step),          # two calls of the step said it
            {"phase": "baseline", "message": "Another.", "codes": ["scenarios_not_offered", 7]}]})
        write(self.root / "state" / "jobs" / other / "public.json", {"status": "running", "events": [
            {"phase": "baseline", "message": "Captured.", "codes": ["scenarios_not_offered"]}]})   # no job of a design
        measured = json.loads(self.run_script("--json"))
        self.assertEqual((measured["total"]["jobs"], measured["total"]["with_record"]), (4, 2))
        self.assertEqual(measured["total"]["no_design"], {"test_runner_not_installed": 1})
        found = [item for item in measured["jobs"] if item["no_design"]]
        self.assertEqual([(item["record"], item["sessions"], item["refused"], item["no_design"]) for item in found],
                         [(False, 0, 0, {"test_runner_not_installed": 1})])
        printed = self.run_script()
        self.assertIn("design steps that asked nobody (jobs):", printed)
        self.assertRegex(printed, "test_runner_not_installed +1  the test runner the command for one designed file starts is not installed")
        self.assertIn("a design step of it asked nobody:", printed)
        for private in (asked, other, "starts jest at a file"):
            self.assertNotIn(private, printed)

    def test_a_job_and_a_reviewer_are_named_only_when_asked(self):
        for arguments in ((), ("--json",)):
            printed = self.run_script(*arguments)
            for private in (JOB, self.old.name, str(self.root), SENTENCE, "It shows nothing.", "No code: a sentence.",
                            "A sentence where a code belongs.", "test_values.py", "No test."):
                self.assertNotIn(private, printed, arguments)
        self.assertIn("job 1", self.run_script())
        named = self.run_script("--names")
        self.assertIn(str(self.job), named)
        self.assertNotIn(SENTENCE, named)
        told = self.run_script("--reasons")
        self.assertIn("review 1, implementation_detail, " + path_of("alpha", "test_values.py") + ": " + SENTENCE, told)
        self.assertNotIn(JOB, told)

    def test_the_text_says_what_was_not_recorded(self):
        printed = self.run_script(str(self.job))  # a job given twice, as a folder's and by itself, is read once
        self.assertEqual(printed.count("\njob "), 3)
        self.assertIn("dollars: 0.50 (of 2 of the sessions), a lower bound", printed)
        self.assertIn("other_ecosystem", printed)
        self.assertIn("no_export_in_contract", printed)
        with_rounds = json.loads(self.run_script("--json", "--rounds", "3"))
        job = next(item for item in with_rounds["jobs"] if item["sessions"])
        self.assertIn("round 3", job["phases"])  # a design of three rounds: its third is no loop
        self.assertEqual(job["loop"]["sessions"], 1)

    def test_calls_given_by_hand_are_read_where_none_lies_above_the_job(self):
        elsewhere = self.root.parent / "records"
        os.rename(self.calls, elsewhere)
        without = json.loads(self.run_script("--json"))
        job = next(item for item in without["jobs"] if item["sessions"])
        # Nothing says what the session cost, and when it ran is read from the dates of its files.
        self.assertEqual((job["phases"]["round 2"]["dollars"], job["phases"]["round 2"]["times_from_file_dates"]),
                         (None, True))
        self.assertIn("dollars: not recorded", self.run_script())
        given = json.loads(self.run_script("--json", "--calls", str(elsewhere)))
        job = next(item for item in given["jobs"] if item["sessions"])
        self.assertEqual(job["phases"]["round 2"]["dollars"], 0.5)

    def test_a_call_is_counted_once_however_its_record_is_reached(self):
        # The records of a run lie above its jobs, where the script finds them by itself. Given with --calls
        # as well (the example of the script's own text), every session was counted with twice its dollars.
        alone = json.loads(self.run_script("--json"))
        link = self.root.parent / "linked-calls"
        os.symlink(self.calls, link)
        for given in ([str(self.calls)], [str(self.calls) + os.sep], [str(self.calls), str(self.calls)], [str(link)],
                      [os.path.join(str(self.root), "state", "..", "model-calls")]):
            with self.subTest(given=given):
                measured = json.loads(self.run_script("--json", *(word for path in given for word in ("--calls", path))))
                self.assertEqual(measured["jobs"], alone["jobs"])
                self.assertEqual(measured["total"], alone["total"])
        job = next(item for item in alone["jobs"] if item["sessions"])
        self.assertEqual((job["phases"]["round 1"]["dollars"], job["loop"]["dollars"]), (4.5, 1.25))


class NamesOfTheDesign(unittest.TestCase):
    """What the script reads a design by is what the design writes."""

    def test_the_rounds_the_stages_and_the_states_are_the_designs_own(self):
        module = script()
        default = inspect.signature(leaf_test_design.design_tests).parameters["rounds"].default
        self.assertEqual((module.ROUNDS, module.default_rounds()), (default, default))
        self.assertEqual(module.ROUND.pattern, leaf_test_design._ROUND.pattern)
        self.assertEqual(set(module.NO_DESIGNER), {leaf_test_design.OTHER_ECOSYSTEM, leaf_test_design.NOT_COLLECTED,
                                                   leaf_test_design.NO_EXPORT})
        # A step that asks nobody says so by an event with its reason as the code, and writes no record.
        self.assertEqual(set(module.NO_DESIGN), {leaf_test_design.RUNNER_ABSENT, leaf_test_design.FORM_NOT_DESIGNED})
        step = inspect.getsource(execution._freeze_designed_tests)
        for code in ("event_codes=[FORM_NOT_DESIGNED]", "event_codes=[RUNNER_ABSENT]"):
            self.assertIn(code, step)
        self.assertIn('event["codes"] = list(codes)', inspect.getsource(execution._with_event))
        self.assertEqual(module.PUBLIC, "public.json")
        source = inspect.getsource(leaf_test_design.design_tests)
        for place in ('directory / "review"', 'directory / "review-2"', 'directory / "review-exclusions"',
                      'f"round-{number}"', '_rejection("review", test, reasons)'):
            self.assertIn(place, source)
        self.assertEqual(set(module.REVIEWS), {"review", "review-2", "review-exclusions"})
        self.assertIn('["reviewer_veto", ', inspect.getsource(leaf_test_design._review))
        self.assertEqual(module.VETO, "reviewer_veto")

    def test_every_ground_a_reviewer_may_name_is_counted_under_its_own_name(self):
        # A verdict's ground is read from the review's answer (no rejection record holds it), and printed
        # where it has the form of a code: each word of the reviewer's list has, as has the fixture's.
        module = script()
        self.assertEqual([module.code(ground) for ground in leaf_test_design.GROUNDS], list(leaf_test_design.GROUNDS))
        self.assertIn("implementation_detail", leaf_test_design.GROUNDS)
        verdict = leaf_test_design.REVIEW_SCHEMA["properties"]["verdicts"]["items"]
        self.assertIn("ground", verdict["properties"])
        self.assertNotIn("ground", verdict["required"])  # an older record, and a verdict that accepts, has none
        # Whatever else stands there (the review takes any value, so that a wrong ground costs no verdict) is
        # no word of the list, and is counted apart without being printed.
        for other in ("No code: a sentence.", ["tautological"], {"word": "tautological"}, 3, True):
            self.assertNotIn(other, [word for word in module.reviewer_grounds()])


if __name__ == "__main__":
    unittest.main()
