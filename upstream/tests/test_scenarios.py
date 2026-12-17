# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scenario checks: what the verifier's runner records, how a recording is compared case by case,
and what makes a scenario evidence (repeated runs, the knockout of its leaf)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import assertion_feedback, scenario_runner, scenarios, verification
from nanolize.capabilities import plan_capabilities

CORE = '''import datetime
import os
import sys
import warnings


def meter(count, total):
    if total == float("inf"):
        raise OverflowError("cannot convert float infinity to integer")
    return "%d/%d" % (count, total)


def report(path):
    print("writing", path)
    sys.stderr.write("careful\\n")
    warnings.warn("old name", DeprecationWarning)
    return Box()


def stamp():
    return "made " + datetime.datetime.now().isoformat() + " in " + os.getcwd()


class Box(object):
    pass
'''

SCENARIO = '''import core


def scenario_meter():
    """The meter for 3 of 10."""
    return core.meter(3, 10)


def scenario_infinite_total():
    """The meter for 0 of an infinite total."""
    return core.meter(0, float("inf"))


def scenario_report(tmp_path):
    """A report written into a fresh directory."""
    return core.report(tmp_path / "out.txt")


def scenario_stamp():
    """The stamp of the present moment."""
    return core.stamp()


def helper():
    return core.meter(1, 1)
'''

FILE = "tests/scenario_core.py"


def case(name):
    return FILE + "::scenario_" + name


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "tree"
        (self.root / "tests").mkdir(parents=True)
        (self.root / "core.py").write_text(CORE)
        (self.root / FILE).write_text(SCENARIO)
        self.baseline = Path(temporary.name) / "baseline.json"
        self.check = {"name": "scenario-core", "compare": "output", "scenario": True, "timeout": 60,
                      "argv": [sys.executable, "-B", FILE], "inputs": [FILE]}
        unconfined = patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"})  # the checks run as the account
        unconfined.start()
        self.addCleanup(unconfined.stop)

    def run_check(self, **fields):
        return verification._run_check(self.root, {**verification._checks([self.check])[0], **fields})

    def compared(self):
        verification.capture_baseline(self.root, [self.check], output=self.baseline, allow_execution=True)

        def verify(source, file=None):
            (self.root / (file or "core.py")).write_text(source)
            report = verification.verify_repository(self.root, self.baseline, allow_execution=True)
            item, = report["checks"]
            return item["status"], item.get("reason"), item["current"]
        return verify

    def one_case(self, original, candidate):
        """What the one case of a scenario recorded for a project whose function has the body
        ``original``, and that case's status for a project whose function has the body ``candidate``,
        compared with the recording as a candidate's run is."""
        def project(body):
            (self.root / "core.py").write_text("import datetime\nimport os\nimport warnings\n\n\ndef show():\n" + body)
        (self.root / FILE).write_text("import core\n\n\ndef scenario_show():\n    return core.show()\n")
        project(original)
        first = self.run_check()
        project(candidate)
        second = self.run_check(_scenario_recorded=scenarios.recording(first))
        return first["scenario"]["cases"][case("show")]["observed"], second["case_status"][case("show")]

    def test_the_field_is_only_for_an_output_check_that_ends_with_the_file(self):
        self.assertIs(verification._checks([self.check])[0]["scenario"], True)
        self.assertNotIn("scenario", verification._checks([{"name": "c", "argv": ["true"]}])[0])
        for change in ({"compare": "exit"}, {"scenario": False}, {"scenario": "yes"}, {"argv": [FILE]},
                       {"argv": [sys.executable, FILE, "--verbose"]}, {"argv": [sys.executable, "tests/scenario"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verification._checks([{**self.check, **change}])

    def test_a_run_records_what_each_function_shows_and_nothing_of_where(self):
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"], result["stdout"], result["stderr"]), ("passed", 0, "", ""))
        self.assertEqual(result["case_status"], dict.fromkeys(map(case, ("meter", "infinite_total", "report", "stamp")), "passed"))
        self.assertEqual(result["cases"], {"passed": 4, "failed": 0, "errors": 0, "skipped": 0, "executed": 4})
        observed = {name: item["observed"] for name, item in result["scenario"]["cases"].items()}
        self.assertEqual(observed[case("meter")], {"returned": "'3/10'", "stdout": "", "stderr": "", "warnings": []})
        self.assertEqual(observed[case("infinite_total")], {
            "raised": {"type": "OverflowError", "message": "cannot convert float infinity to integer"},
            "stdout": "", "stderr": "", "warnings": []})
        # The streams of the call, its warning by category and message, the object without its address
        # and the directory it was given without its path.
        self.assertEqual(observed[case("report")], {
            "returned": "<core.Box object at 0x...>", "stdout": "writing <tmp>/out.txt\n", "stderr": "careful\n",
            "warnings": [["DeprecationWarning", "old name"]]})
        self.assertEqual(observed[case("stamp")]["returned"], "'made <now> in <root>'")
        # What an output check compares is the digest of the observations; no traceback, path or line is in them.
        self.assertEqual(result["stderr_sha256"], verification.hashlib.sha256(b"").hexdigest())
        self.assertNotIn(str(self.root), json.dumps(result["scenario"]))
        self.assertNotIn("/core.py", json.dumps(result["scenario"]))
        self.assertNotIn("Traceback", json.dumps(result["scenario"]))
        again = self.run_check()
        self.assertEqual((again["stdout_sha256"], again["scenario"]), (result["stdout_sha256"], result["scenario"]))

    def test_a_scenario_runs_under_the_provenance_audit_like_any_python_check(self):
        result = self.run_check(runtime=verification.runtime_guard.validate_runtime({"python": True, "modules": ["core"]}))
        self.assertEqual((result["status"], result["runtime"]["status"]), ("passed", "passed"), result)
        self.assertEqual([item["name"] for item in result["runtime"]["modules"]], ["core"])
        self.assertEqual(result["cases"]["passed"], 4)

    def test_the_runner_is_no_file_of_the_tree_and_gets_nothing_of_a_recording(self):
        recorded = {case("meter"): {"sha256": "0" * 64, "observed": {"returned": "'secret'"}}}
        command = scenarios.command({**self.check, "_scenario_recorded": recorded}, "/private/report.json")
        self.assertEqual(command[:2] + command[4:], [sys.executable, "-B", FILE, "/private/report.json"])
        self.assertEqual(command[2:4], ["-c", Path(scenario_runner.__file__).read_text()])
        self.assertNotIn("secret", json.dumps(command))
        seen = []
        real = verification._run_process

        def process(root, check, **more):
            seen.append(check)
            return real(root, check, **more)

        with patch.object(verification, "_run_process", process):
            self.run_check(_scenario_recorded=recorded)
        started, = seen
        self.assertNotIn("secret", json.dumps(started["argv"]) + json.dumps(started.get("env", {})))
        self.assertEqual(sorted(path.name for path in self.root.rglob("*") if path.is_file()), ["core.py", "scenario_core.py"])

    def test_a_candidate_is_compared_case_by_case_with_what_the_original_showed(self):
        verify = self.compared()
        recorded = verification._load_baseline(self.baseline)["results"][0]
        self.assertEqual(sorted(recorded["scenario"]["cases"]), sorted(map(case, ("meter", "infinite_total", "report", "stamp"))))
        self.assertIn("observed", recorded["scenario"]["cases"][case("meter")])
        self.assertEqual(recorded["stability"]["output_stable"], True)
        # Another body on other lines, other names inside: the same observations.
        rewritten = CORE.replace('    return "%d/%d" % (count, total)\n',
                                 '    left = str(count)\n\n\n    return left + "/" + str(total)\n')
        status, reason, current = verify(rewritten)
        self.assertEqual((status, reason), ("passed", None), current)
        self.assertNotIn("observed", current["scenario"]["cases"][case("meter")])  # the recording is the baseline's
        # One case shows something else: that case fails, and says in one line what was recorded and what it showed.
        status, reason, current = verify(CORE.replace('"%d/%d"', '"%d of %d"'))
        self.assertEqual((status, reason), ("regressed", "baseline_cases_failed"), current)
        self.assertEqual(current["case_status"], {**dict.fromkeys(map(case, ("infinite_total", "report", "stamp")), "passed"),
                                                  case("meter"): "failed"})
        self.assertEqual(current["case_assertions"], {case("meter"): "expected returns '3/10' / got returns '3 of 10'"})
        self.assertEqual((current["status"], current["exit_code"]), ("passed", 0))
        # Another exception, a lost warning and a changed stream are differences too.
        for old, new, name in (("OverflowError(", "ValueError(", "infinite_total"),
                               ('    warnings.warn("old name", DeprecationWarning)\n', "", "report"),
                               ('print("writing", path)', 'print("wrote", path)', "report")):
            status, reason, current = verify(CORE.replace(old, new))
            self.assertEqual((status, current["case_status"][case(name)]), ("regressed", "failed"), (old, current))
        # A candidate that cannot be imported: every recorded case is an error, and the run did not pass.
        status, reason, current = verify(CORE + "import nothing_of_the_kind\n")
        self.assertEqual((status, current["status"], current["exit_code"]), ("regressed", "failed", 1))
        self.assertEqual(set(current["case_status"].values()), {"errors"})
        self.assertEqual(len(current["case_status"]), 4)
        self.assertEqual(current["module_failures"], sorted(current["case_status"]))
        self.assertIn("nothing_of_the_kind", current["stderr"])
        # The scenario file is a frozen input: a candidate that changes it is not compared at all.
        status, reason, current = verify(SCENARIO.replace("core.meter(3, 10)", "'3/10'"), FILE)
        self.assertEqual((current["status"], current["reason"]), ("not_run", "verification_inputs_changed"))

    def test_what_varies_between_runs_on_the_original_makes_the_scenario_unstable(self):
        (self.root / FILE).write_text(SCENARIO + "\n\ndef scenario_random():\n    \"\"\"A random number.\"\"\"\n"
                                      "    import random\n    return random.SystemRandom().random()\n")
        verify = self.compared()
        baseline = verification._load_baseline(self.baseline)
        self.assertEqual(baseline["results"][0]["stability"]["output_stable"], False)
        self.assertEqual(baseline["results"][0]["stability"]["unstable_cases"], [case("random")])
        self.assertIn("unstable_baseline_output", [issue["code"] for issue in baseline["issues"]])
        # The case that varied is no oracle; the others are compared as in a stable scenario (before: none
        # was, whatever the cases showed). A candidate that changes what one of them shows regressed.
        status, reason, current = verify(CORE.replace('"%d/%d"', '"%d of %d"'))
        self.assertEqual((status, reason), ("regressed", "baseline_cases_failed"))
        # One that shows what they showed passes, whatever the case that varied shows now.
        status, reason, current = verify(CORE)
        self.assertEqual((status, reason), ("passed", None))

    def test_a_report_that_is_not_the_runners_is_no_evidence(self):
        for text in ("", "[]", '{"loaded": true, "cases": [{"name": "scenario_x", "observed": {}, "importing": false}]}',
                     '{"loaded": true, "cases": [{"name": "other", "observed": {"returned": "1", "stdout": "", "stderr": "", '
                     '"warnings": []}, "importing": false}]}',
                     '{"loaded": false, "cases": []}'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "observed.json"
                path.write_text(text)
                self.assertEqual(scenarios.read(path, FILE)["case_evidence"], "unavailable")
        self.assertEqual(scenarios.read("/nonexistent/observed.json", FILE)["case_evidence"], "unavailable")
        # A scenario that ends its process before the runner has written all of it: the run did not pass.
        (self.root / FILE).write_text("import os\n\ndef scenario_exit():\n    \"\"\"Leaving.\"\"\"\n    os._exit(0)\n")
        result = self.run_check()
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 0))

    def test_what_a_case_showed_is_said_in_one_bounded_line(self):
        # The line a failed case gets in the feedback of a repair. (Before, the same words also ended the fact
        # a recorded case became, after its designer's sentence about the input: statement. Nothing is written
        # about a case any more, so no such fact is made.)
        result = self.run_check()
        observed = {name: item["observed"] for name, item in result["scenario"]["cases"].items()}
        self.assertEqual(scenarios.said(observed[case("meter")], 300), "returns '3/10'")
        self.assertEqual(scenarios.said(observed[case("infinite_total")], 300),
                         "raises OverflowError: cannot convert float infinity to integer")
        self.assertEqual(scenarios.said(observed[case("report")], 300),
                         'returns <core.Box object at 0x...>; prints "writing <tmp>/out.txt\\n"; prints to standard error '
                         '"careful\\n"; warns DeprecationWarning: old name')
        # A line holds no control character: a progress bar's carriage return and a colour are spelled out.
        self.assertEqual(scenarios.said({"returned": "None", "stdout": "50%\r100%\n\x1b[0m", "stderr": "",
                                         "warnings": [["UserWarning", "two\nlines"]]}, 200),
                         'returns None; prints "50%\\r100%\\n\\x1b[0m"; warns UserWarning: two\\nlines')
        long = scenarios.said({"returned": "x" * 5000, "stdout": "", "stderr": "", "warnings": []}, 100)
        self.assertEqual((len(long), long[-4:]), (100, "x..."))
        self.assertFalse(hasattr(scenarios, "statement") or hasattr(scenarios, "MAX_STATEMENT"))

    def test_two_values_that_read_the_same_once_cut_are_shown_from_before_their_first_difference(self):
        def line(recorded, shown):
            name = FILE + "::scenario_table"
            report = {"loaded": True, "importing": False, "cases": [{"name": "scenario_table", "importing": False, "observed": {
                "returned": shown, "stdout": "", "stderr": "", "warnings": []}}]}
            with patch.object(scenarios, "_report", lambda _: report):  # what the runner wrote for the candidate
                fields = scenarios.read("observed.json", FILE, {name: {"sha256": "0" * 64, "observed": {
                    "returned": recorded, "stdout": "", "stderr": "", "warnings": []}}})
            return fields["case_assertions"][name]

        # Before: each value was cut to its first 138 characters, so two values whose first difference
        # lies at character 199 were told as the same text twice.
        head = "[" + ", ".join("'row %02d'" % index for index in range(18))
        recorded, shown = head + ", 'total 41', 'end']", head + ", 'total 42', 'end']"
        told = line(recorded, shown)
        expected, got = told[len("expected "):].split(" / got ")
        self.assertNotEqual(expected, got)
        # The start of each, which says what kind of thing it is, then the line from before the difference.
        self.assertEqual((expected, got), ("returns ['row 00', 'row ... 16', 'row 17', 'total 41', 'end']",
                                           "returns ['row 00', 'row ... 16', 'row 17', 'total 42', 'end']"))
        self.assertLessEqual(len(told), scenarios.MAX_ASSERTION)
        # Values that differ within what is shown are said from their start, as before.
        self.assertEqual(line("'3/10'", "'3 of 10'"), "expected returns '3/10' / got returns '3 of 10'")
        self.assertEqual(line("a" * 100 + "b" * 300, "a" * 100 + "c" * 300),
                         "expected returns " + "a" * 100 + "b" * 27 + "... / got returns " + "a" * 100 + "c" * 27 + "...")
        # A value that only goes on where the other ends, and one that differs far beyond: each side is cut to its length.
        longer = line("x" * 400, "x" * 400 + " and more")
        expected, got = longer[len("expected "):].split(" / got ")
        self.assertEqual((expected, got), ("returns " + "x" * 16 + "..." + "x" * 24, "returns " + "x" * 16 + "..." + "x" * 24 + " and more"))
        far = line("y" * 3000 + "1" + "z" * 3000, "y" * 3000 + "2" + "z" * 3000)
        expected, got = far[len("expected "):].split(" / got ")
        self.assertEqual((len(expected), len(got), expected[:27], expected[27:52], got[27:52]),
                         (138, 138, "returns " + "y" * 16 + "...", "y" * 24 + "1", "y" * 24 + "2"))
        self.assertLessEqual(len(far), scenarios.MAX_ASSERTION)
        # What differs beyond what a recording keeps of a text cannot be shown: the two read the same, as before.
        kept = {"start": "k" * 200, "length": 20000, "sha256": "1" * 64}
        self.assertEqual(line(kept, {**kept, "sha256": "2" * 64}).count("returns " + "k" * 127 + "..."), 2)

    def test_a_part_of_a_long_value_is_taken_after_its_paths_are_masked(self):
        def line(recorded, shown):
            return scenarios._difference(*({"returned": value, "stdout": "", "stderr": "", "warnings": []} for value in (recorded, shown)))
        # Second review: the part was taken from the raw value and masked afterwards, so it showed the rest
        # of an absolute path, which without its start is no path, and two values that differ only inside
        # a path as different.
        path = " /usr/lib/python3.11/site-packages/vendor/data/table.csv"
        told = line("k" * 150 + path + " holds 41", "k" * 150 + path + " holds 42")
        self.assertEqual(told, "expected returns " + "k" * 16 + "..." + "k" * 9 + " <path> holds 41 / got returns "
                         + "k" * 16 + "..." + "k" * 9 + " <path> holds 42")
        deep = " /var/lib/tool/site-packages/vendor/cache-%s/table.csv"
        for start in ("k" * 150, "k" * 20):  # a long value and one that needs no part taken: one rule
            told = line(start + deep % "a1b2c3", start + deep % "d4e5f6")
            self.assertEqual(told, "expected " + scenarios._cut("returns " + start + " <path>", scenarios.SHOWN) + " / got " + scenarios.NOT_SHOWN)
            self.assertLessEqual(len(told), scenarios.MAX_ASSERTION)
            self.assertEqual(assertion_feedback.stated(told), [told])  # what the feedback states of it: nothing more is masked
        addresses = line("<Box object at 0x7f3a2c1d9e50>", "<Box object at 0x7f3a2c1d9e90>")
        self.assertEqual(addresses, "expected returns <Box object at 0x…> / got " + scenarios.NOT_SHOWN)
        # Two that say the same are the same, as before, and so are two that differ where they are shown.
        self.assertEqual(line("'a'", "'a'"), "expected returns 'a' / got returns 'a'")
        self.assertEqual(line("'/srv/data/a.csv' 1", "'/srv/data/a.csv' 2"), "expected returns '<path>' 1 / got returns '<path>' 2")
        # A program's line was already made readable before a part of it is taken.
        found = assertion_feedback.first_difference({"stdout": "k" * 400 + deep % "a1b2c3" + "\n"}, {"stdout": "k" * 400 + deep % "d4e5f6" + "\n"})
        self.assertEqual((found["lines"][0], found["lines"][1], found.get("not_shown")), (found["lines"][1], found["lines"][0], True))
        self.assertNotIn("vendor", json.dumps(found))

    def test_normalization_keeps_what_the_code_computes_from_its_input(self):
        window = (1794764252.0, 1794764253.0)  # 2026-11-15 17:37:32 UTC
        def clean(text):
            return scenario_runner.normalized(text, [("/work/tree", "<root>")], window)
        self.assertEqual(clean("<f at 0x7f00aa> in /work/tree/a.py"), "<f at 0x...> in <root>/a.py")
        self.assertEqual(clean("mask 0x7f00aa"), "mask 0x7f00aa")  # a number the code prints is no address
        # A moment of the run with the zone it was written with (before: without it, so "...Z" was "<now>").
        self.assertEqual(clean("2026-11-15T17:37:32.5Z and 1794764252.25 and 1794764252123"), "<now>Z and <now> and <now>")
        self.assertEqual(clean("on 2026-11-15"), "on <today>")
        # Another day, another year, a time of day alone, a duration: the code's own.
        for text in ("2020-01-01T00:00:00", "on 2020-01-01", "at 17:37:32", "took 00:01<00:02", "id 1700000000", "-00:01",
                     "2020-01-01T00:00:00Z", "2020-01-01 00:00:00+08:00"):
            self.assertEqual(clean(text), text)

    def test_the_process_id_of_the_run_is_no_part_of_what_a_case_shows(self):
        # Field report: the interpreter warns of a fork in a process with threads and names the process
        # ("This process (pid=4711) is multi-threaded, ..."). Before: the warning was recorded as it was, so
        # outside a sandbox the recording differed from every later run of the same code, and the case was
        # one that does not repeat.
        # (Where this test's checks run with process ids of their own, in a sandbox, the runner's ids are
        # the same small numbers in every run and stay: the case says which of its two ids is such a one.)
        warned = ('    warnings.warn("This process (pid=%d) is multi-threaded, use of fork() may lead to deadlocks '
                  'in the child." % os.getpid(), DeprecationWarning)\n    print("PID: %d, parent pid %d" % (os.getpid(), '
                  'os.getppid()))\n    print(os.getpid() < FIRST, os.getppid() < FIRST)\n'
                  '    return "started by pid=" + str(os.getppid())\n').replace("FIRST", str(scenario_runner.FIRST_IDS))
        observed, status = self.one_case(warned, warned)  # two runs: two processes
        self.assertEqual(status, "passed")
        stdout, first = observed["stdout"].splitlines(), {"True": True, "False": False}
        own, parent = (r"\d{1,3}" if first[word] else "<pid>" for word in stdout[1].split())
        self.assertRegex(observed["warnings"][0][1], r"^This process \(pid=%s\) is multi-threaded, use of fork\(\) may lead to "
                                                     r"deadlocks in the child\.$" % own)
        self.assertEqual(observed["warnings"][0][0], "DeprecationWarning")
        self.assertRegex(stdout[0], "^PID: %s, parent pid %s$" % (own, parent))
        self.assertRegex(observed["returned"], "^'started by pid=%s'$" % parent)
        # A process id the code was given is behavior: another one is another result.
        observed, status = self.one_case('    return "worker pid=7 of 8"\n', '    return "worker pid=9 of 8"\n')
        self.assertEqual((observed["returned"], status), ("'worker pid=7 of 8'", "failed"))
        window = (1794764252.0, 1794764253.0)
        def clean(text):
            return scenario_runner.normalized(text, [], window, ("4711", "2"))
        self.assertEqual(clean("(pid=4711) pid 4711, PID:4711; pid = 2."), "(pid=<pid>) pid <pid>, PID:<pid>; pid = <pid>.")
        # Only where the text says that the number is a process id, and only the whole number.
        for text in ("4711 items", "2 of 8", "rapid 4711", "pid=47110", "pid=14711", "pid=4711.5", "pid=4712", "pid_4711",
                     "tid=4711", "process 2 of 8", "pid=None", "pid=2f", "pid=4711x"):
            self.assertEqual(clean(text), text)
        # A caller that names no process id records every number as it is, as before.
        self.assertEqual(scenario_runner.normalized("pid=4711", [], window), "pid=4711")

    def test_a_process_id_that_is_the_same_in_every_run_stays_as_it_is(self):
        # Review conc2, W5. In a sandbox that gives a check process ids of its own the runner is process 2 and
        # its parent process 1, in every run. Before: both were replaced there too, and the two smallest
        # numbers are the ones a project's own text holds after the word pid: an original that returned
        # "lock held by pid=1 (init), worker pid 2 of 8" and a candidate that returned the two numbers the
        # other way round recorded the same text, and the candidate passed.
        def ids(own, parent):
            with patch.object(scenario_runner.os, "getpid", return_value=own), \
                    patch.object(scenario_runner.os, "getppid", return_value=parent):
                return scenario_runner.varying_ids()
        self.assertEqual([ids(2, 1), ids(4711, 4700), ids(4711, 1), ids(300, 299), ids(299, 300)],
                         [(), ("4711", "4700"), ("4711",), ("300",), ("300",)])

        def recorded(text, own, parent):
            """What the runner records of a case that returns ``text``, in a process with these two ids."""
            with patch.object(scenario_runner.os, "getpid", return_value=own), \
                    patch.object(scenario_runner.os, "getppid", return_value=parent):
                record, _ = scenario_runner.observe(lambda: text, str(self.root), str(self.root / FILE))
            return record["returned"]
        held, turned = "lock held by pid=1 (init), worker pid 2 of 8", "lock held by pid=2 (init), worker pid 1 of 8"
        self.assertEqual((recorded(held, 2, 1), recorded(turned, 2, 1)), (repr(held), repr(turned)))
        # The same texts where the ids are a machine's: nothing of them is the run's, as before.
        self.assertEqual((recorded(held, 4711, 4700), recorded(turned, 4711, 4700)), (repr(held), repr(turned)))
        # And a text that names the run's own ids: the numbers themselves in such a sandbox, where they
        # repeat, the placeholder where they do not.
        own = "This process (pid=%d) was started by pid %d"
        self.assertEqual((recorded(own % (2, 1), 2, 1), recorded(own % (4711, 4700), 4711, 4700), recorded(own % (4711, 1), 4711, 1)),
                         (repr(own % (2, 1)), repr("This process (pid=<pid>) was started by pid <pid>"),
                          repr("This process (pid=<pid>) was started by pid 1")))

    def test_a_number_after_at_is_an_address_only_when_it_is_as_long_as_one(self):
        # Before, every hexadecimal number after " at " was an address: a register, an offset or a flag the
        # code wrote was recorded as "0x...", and a candidate that wrote another was recorded the same.
        observed, status = self.one_case('    return "<Register value at 0x10>"\n', '    return "<Register value at 0x20>"\n')
        self.assertEqual((observed["returned"], status), ("'<Register value at 0x10>'", "failed"))
        window = (1794764252.0, 1794764253.0)
        def clean(text):
            return scenario_runner.normalized(text, [], window)
        for text in ("value at 0x0", "offset at 0xff", "page at 0x1F000", "flag at 0xFFFFF set"):
            self.assertEqual(clean(text), text)
        # An address has six digits at least, whatever follows it in the repr.
        self.assertEqual(clean("<cell at 0x7f3a2c1b9d30: int object at 0x9f3a20>"), "<cell at 0x...: int object at 0x...>")
        self.assertEqual(clean("<weakref at 0x10B3D5F40; to 'type' at 0x1f2e3d4 (Box)>"), "<weakref at 0x...; to 'type' at 0x... (Box)>")
        self.assertEqual(clean("<code object f at 0x000001F2A3B4C5D6, file \"a.py\", line 1>"),
                         "<code object f at 0x..., file \"a.py\", line 1>")
        # An object's address is no part of what a case shows, as before: another object is recorded alike.
        observed, status = self.one_case("    return object()\n", "    return [object(), object()][1]\n")
        self.assertEqual((observed["returned"], status), ("<object object at 0x...>", "passed"))

    def test_a_moment_keeps_the_zone_it_was_written_with(self):
        # Before, the zone was taken with the moment: a candidate that wrote none, or another, was recorded the same.
        now = '    return datetime.datetime.now(datetime.timezone.utc).strftime("%%Y-%%m-%%dT%%H:%%M:%%S%s")\n'
        observed, status = self.one_case(now % "Z", now % "")
        self.assertEqual((observed["returned"], status), ("'<now>Z'", "failed"))
        observed, status = self.one_case(now % "+00:00", now % "+08:00")
        self.assertEqual((observed["returned"], status), ("'<now>+00:00'", "failed"))
        observed, status = self.one_case(now % "+0000", now % "+0000")
        self.assertEqual((observed["returned"], status), ("'<now>+0000'", "passed"))
        # A moment written without a zone is recorded as it was.
        observed, status = self.one_case(
            now % "", '    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat()\n')
        self.assertEqual((observed["returned"], status), ("'<now>'", "passed"))
        window = (1794764252.0, 1794764253.0)  # 2026-11-15 17:37:32 UTC
        def clean(text):
            return scenario_runner.normalized(text, [], window)
        self.assertEqual(clean("2026-11-15 17:37:32,250-00:00 then 2026-11-15T17:37Z"), "<now>-00:00 then <now>Z")
        self.assertEqual(clean("2026-11-15T17:37:32 UTC"), "<now> UTC")

    def test_a_byte_that_is_no_utf8_is_recorded_as_the_byte_it_is(self):
        # Before, every such byte was the same replacement character: a candidate that wrote another byte
        # was recorded the same.
        wrote = '    os.write(%d, b"caf\\x%s\\n")\n'
        observed, status = self.one_case(wrote % (1, "e9"), wrote % (1, "e8"))
        self.assertEqual((observed["stdout"], status), ("caf\\xe9\n", "failed"))
        observed, status = self.one_case(wrote % (2, "ff\\xfe"), wrote % (2, "fe\\xff"))
        self.assertEqual((observed["stderr"], status), ("caf\\xff\\xfe\n", "failed"))
        # Text that is UTF-8 is recorded as it was.
        observed, status = self.one_case(wrote % (1, "c3\\xa9"), '    os.write(1, "caf\\u00e9\\n".encode("utf-8"))\n')
        self.assertEqual((observed["stdout"], status), ("caf\u00e9\n", "passed"))

    def test_the_warnings_beyond_the_kept_ones_are_counted(self):
        # Before, a case recorded its first fifty warnings and nothing of the rest: a candidate that warned
        # ten times as often was recorded the same.
        warned = '    for _ in range(%d):\n        warnings.warn("old name", DeprecationWarning)\n'
        observed, status = self.one_case(warned % 60, warned % 600)
        self.assertEqual(scenario_runner.MAX_WARNINGS, 50)
        self.assertEqual(observed["warnings"], [["DeprecationWarning", "old name"]] * 50 + [["<more>", "10"]])
        self.assertEqual(status, "failed")
        observed, status = self.one_case(warned % 60, warned % 60)
        self.assertEqual(status, "passed")
        # Up to the limit a case records its warnings and no count, as it did.
        observed, status = self.one_case(warned % 50, warned % 51)
        self.assertEqual((observed["warnings"], status), ([["DeprecationWarning", "old name"]] * 50, "failed"))
        # The count is an entry like the others: the report with it is read, and a line says it.
        self.assertEqual(scenarios.said({"returned": "None", "stdout": "", "stderr": "",
                                         "warnings": [["UserWarning", "once"], ["<more>", "450"]]}, 200),
                         "returns None; warns UserWarning: once, <more>: 450")


class ScenarioKnockoutTests(unittest.TestCase):
    """A scenario is evidence for its leaf when a case changes with the leaf's functions knocked out."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("NAME = 'core'\n\n\ndef run(value):\n    return value * 2\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/scenario_run.py").write_text(
            "import core\n\n\ndef scenario_doubles():\n    \"\"\"Running 3.\"\"\"\n    return core.run(3)\n\n\n"
            "def scenario_name():\n    \"\"\"The name.\"\"\"\n    return core.NAME\n")
        (self.root / "tests/scenario_name.py").write_text(
            "import core\n\n\ndef scenario_name():\n    \"\"\"The name.\"\"\"\n    return core.NAME\n")
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Validate scenarios",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]}],
            "checks": [{"name": "scenario-" + name, "capabilities": ["core"], "compare": "output", "scenario": True,
                        "role": "contract", "argv": [sys.executable, "-B", "tests/scenario_" + name + ".py"],
                        "inputs": ["tests/scenario_" + name + ".py"], "test_nodes": ["tests/scenario_" + name + ".py"]}
                       for name in ("run", "name")]}
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def test_a_case_that_changes_under_the_knockout_is_a_kill_by_behavior(self):
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual([check.get("scenario") for check in plan["manifest"]["checks"]], [True, True])
        policy = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "knockout_scope": "declared"}
        baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy,
                                                      _require_readiness=False)
        validity = baseline["validity"]
        self.assertEqual(validity["checks"]["scenario-run"]["stability"], "stable")
        self.assertEqual(validity["checks"]["scenario-run"]["cases"]["executed"], 2)
        # The knocked function raises, which the case records as another exception; the case that reads
        # a value made at import shows the same and is not among the failed ones.
        self.assertEqual(validity["matrix"]["scenario-run"], {"core": {
            "outcome": "killed", "kill_kind": "behavior", "failed_cases": ["tests/scenario_run.py::scenario_doubles"]}})
        self.assertEqual(validity["matrix"]["scenario-name"], {"core": {"outcome": "survived"}})
        from nanolize.leaf_test_validity import leaf_tests
        self.assertEqual(leaf_tests(plan, validity)["core"],
                         {"scenario-run": [], "scenario-name": ["no_behavioral_knockout_failure"]})

    def test_a_case_that_runs_a_program_with_runpy_fails_by_behavior_under_the_knockout(self):
        # Before: a case whose function ran a program of the leaf with runpy, as a designer is told to test a
        # program, counted as failed while importing, since the error left through the program's top level.
        # Of 53 scenario files designed for leaves with a listed program 19 were refused so
        # (import_only_knockout_failure), and none for any other leaf.
        (self.root / "tool.py").write_text(
            "def shown(value):\n    return value + 1\n\n\nif __name__ == '__main__':\n    print(shown(1))\n")
        for name, call in (("path", "runpy.run_path('tool.py', run_name='__main__')"),
                           ("module", "runpy.run_module('tool', run_name='__main__')")):
            (self.root / ("tests/scenario_" + name + ".py")).write_text(
                "import runpy\n\n\ndef scenario_program():\n    \"\"\"The program.\"\"\"\n    " + call + "\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "a program"],
                       cwd=self.root, check=True, capture_output=True)
        manifest = {**self.manifest,
                    "capabilities": [*self.manifest["capabilities"],
                                     {"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool.py"]}],
                    "checks": [{"name": "scenario-" + name, "capabilities": ["tool"], "compare": "output", "scenario": True,
                                "role": "contract", "env": {"PYTHONPATH": "."},
                                "argv": [sys.executable, "-B", "tests/scenario_" + name + ".py"],
                                "inputs": ["tests/scenario_" + name + ".py"], "test_nodes": ["tests/scenario_" + name + ".py"]}
                               for name in ("path", "module")]}
        plan = plan_capabilities(self.root, manifest, excluded=[])
        policy = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "knockout_scope": "declared"}
        validity = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=policy,
                                                      _require_readiness=False)["validity"]
        for name in ("path", "module"):
            with self.subTest(name=name):
                self.assertEqual(validity["matrix"]["scenario-" + name], {"tool": {
                    "outcome": "killed", "kill_kind": "behavior",
                    "failed_cases": ["tests/scenario_" + name + ".py::scenario_program"]}})

    def test_the_entry_of_a_program_a_case_runs_is_no_import_and_a_module_it_imports_is_one(self):
        import runpy
        from nanolize import scenario_runner
        (self.root / "broken.py").write_text("raise ValueError('while it is imported')\n")
        (self.root / "entry.py").write_text("def fail():\n    raise ValueError('when it runs')\n\n\nfail()\n")
        (self.root / "imports.py").write_text("import broken\n")

        (self.root / "gives_up.py").write_text("import sys\ntry:\n    import broken\nexcept ValueError:\n    sys.exit(2)\n")

        def trace(program, error=ValueError, **name):
            previous = list(sys.path)
            sys.path.insert(0, str(self.root))
            try:
                runpy.run_path(str(self.root / program), **(name or {"run_name": "__main__"}))
            except error as raised:
                return raised if error is SystemExit else sys.exc_info()[2]
            finally:
                sys.path[:] = previous
                sys.modules.pop("broken", None)
        own = __file__
        self.assertFalse(scenario_runner._importing(trace("entry.py"), own, True))  # a case's call: the program ran
        self.assertTrue(scenario_runner._importing(trace("imports.py"), own, True))  # a module the program imports
        # Where the scenario file itself is loaded nothing is excepted: a file that runs a program at its own
        # top level has no case, as a test file that fails while it is collected has none.
        self.assertTrue(scenario_runner._importing(trace("entry.py"), own))
        # Only an entry: a file that runpy loads under another name is being loaded, as an imported one is
        # (before this was read so, a case that only loaded a module of the leaf counted as one that called it).
        self.assertTrue(scenario_runner._importing(trace("entry.py", run_name="loaded"), own, True))
        # A program that catches a failed import and exits gave up on the import: its own traceback holds the
        # entry alone, and the error it was handling says the rest.
        gave_up = trace("gives_up.py", SystemExit)
        self.assertFalse(scenario_runner._importing(gave_up.__traceback__, own, True))
        self.assertTrue(scenario_runner._handled_importing(gave_up, own))
        self.assertFalse(scenario_runner._handled_importing(ValueError("alone"), own))


if __name__ == "__main__":
    unittest.main()
