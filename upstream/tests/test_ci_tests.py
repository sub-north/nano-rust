# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A pull request's shards (scripts/ci_tests.py): every test runs in one of them, and a failed
shard runs again alone only what a second run can settle."""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci_tests.py"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
spec = importlib.util.spec_from_file_location("ci_tests", SCRIPT)
shards = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shards)
HEAD = "import json, os, sys, unittest\nfrom pathlib import Path\n"
PASS = "".join("class {0}(unittest.TestCase):\n    def test_one(self): pass\n    def test_two(self): pass\n".format(name)
               for name in ("A", "B"))
# Fails the first time it runs in a tree and passes from then on; a subTest of it does the same.
ONCE = """class Once(unittest.TestCase):
    def test_once(self):
        seen = Path(__file__).with_name("seen")
        if not seen.exists():
            seen.write_text("")
            self.fail("the first time")
    def test_part(self):
        seen = Path(__file__).with_name("part")
        for number in range(2):
            with self.subTest(number=number):
                self.assertTrue(number == 0 or seen.exists())
        seen.write_text("")
"""
ALWAYS = "class Always(unittest.TestCase):\n    def test_fails(self): self.fail('every time')\n"
MANY = "class Many(unittest.TestCase):\n" + "".join("    def test_%d(self): self.fail('no')\n" % n for n in range(6))
SEES = """class Sees(unittest.TestCase):
    def test_what_the_program_is(self):
        Path(os.environ["SEEN"]).write_text(json.dumps([sys.argv, sys.path[:2]]))
"""


def classes(*names):
    """Test classes of two tests each that discovery does not find here: made, not defined."""
    return [type(name, (unittest.TestCase,), {"test_one": lambda self: None, "test_two": lambda self: None})
            for name in names]


def outcome(body):
    """The result of running the one test class whose body this is."""
    made = type("Made", (unittest.TestCase,), body)
    result = unittest.TestResult()
    unittest.defaultTestLoader.loadTestsFromTestCase(made).run(result)
    return result


class DealTests(unittest.TestCase):
    def test_every_class_has_one_shard_whatever_order_they_come_in(self):
        counts = {"m%d.C%d" % (number % 5, number): number % 7 + 1 for number in range(40)}
        durations = {"m0.C0": 90, "m0.C5": 30, "m1.C1": 12}
        where, loads = shards.deal(counts, 4, durations)
        self.assertEqual(set(where), set(counts))
        self.assertEqual(set(where.values()), {0, 1, 2, 3})
        self.assertEqual(shards.deal(dict(reversed(counts.items())), 4, durations), (where, loads))
        # A recorded class weighs what is recorded, another one DEFAULT seconds a test.
        self.assertAlmostEqual(sum(loads), 132 + shards.DEFAULT * sum(tests for name, tests in counts.items()
                                                                    if name not in durations))

    def test_the_longest_classes_go_first_each_to_the_lightest_shard(self):
        where, loads = shards.deal({"a": 1, "b": 1, "c": 1, "d": 1, "e": 1}, 2,
                                   {"a": 100, "b": 90, "c": 30, "d": 20, "e": 10})
        self.assertNotEqual(where["a"], where["b"])
        self.assertEqual((where["c"], where["d"], where["e"]), (where["b"], where["a"], where["a"]))
        self.assertEqual(sorted(loads), [120, 130])

    def test_a_shard_holds_whole_classes_in_the_order_given_and_the_shards_every_test_once(self):
        made = classes("A", "B", "C", "D", "E")
        tests = [cls(name) for name in ("test_one", "test_two") for cls in made]     # classes interleaved
        parts, _ = shards.split(tests, 3, {})
        self.assertEqual(sorted(map(id, tests)), sorted(id(test) for part in parts for test in part))
        for part in parts:
            self.assertTrue(part)
            self.assertEqual(part, [test for test in tests if test in part])
            for other in parts:
                if other is not part:
                    self.assertFalse({type(test) for test in part} & {type(test) for test in other})


class AgainTests(unittest.TestCase):
    def test_tests_that_failed_are_run_again_each_once_a_part_as_its_test(self):
        def part(self):
            for number in range(3):
                with self.subTest(number=number):
                    self.assertEqual(number, 0)
        result = outcome({"test_fails": lambda self: self.fail("no"), "test_raises": lambda self: 1 / 0,
                          "test_part": part, "test_passes": lambda self: None})
        self.assertEqual(len(result.failures) + len(result.errors), 4)
        self.assertEqual(sorted(shards.again(result)),
                         [__name__ + ".Made.test_fails", __name__ + ".Made.test_part", __name__ + ".Made.test_raises"])

    def test_what_is_no_single_test_or_too_many_is_not_run_again(self):
        self.assertIsNone(shards.again(outcome({"test_passes": lambda self: None})))
        # A fixture of the class: no test of it ran, and none is named.
        broken = outcome({"setUpClass": classmethod(lambda cls: 1 / 0), "test_one": lambda self: None})
        self.assertEqual((broken.testsRun, len(broken.errors)), (0, 1))
        self.assertIsNone(shards.again(broken))
        # A test that was expected to fail and did not is no flaky failure.
        surprise = outcome({"test_fails": lambda self: self.fail("no"),
                            "test_expected": unittest.expectedFailure(lambda self: None)})
        self.assertEqual(len(surprise.unexpectedSuccesses), 1)
        self.assertIsNone(shards.again(surprise))
        failing = {"test_%d" % number: (lambda self: self.fail("no")) for number in range(shards.LIMIT + 1)}
        self.assertIsNone(shards.again(outcome(failing)))
        failing.popitem()
        self.assertEqual(len(shards.again(outcome(failing))), shards.LIMIT)


class Trees(unittest.TestCase):
    def tree(self, **modules):
        """A directory whose tests directory holds only ``modules``."""
        root = Path(tempfile.mkdtemp(prefix="nanolize-ci-tests-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        (root / "tests").mkdir()
        for name, body in modules.items():
            (root / "tests" / (name + ".py")).write_text(HEAD + body)
        return root

    @staticmethod
    def launch(root, *arguments, program=None):
        """The runner in ``root`` (or ``program`` there), with a job summary of its own."""
        environment = {**os.environ, "GITHUB_STEP_SUMMARY": str(root / "summary.md"), "SEEN": str(root / "seen.json")}
        return subprocess.run(program or [sys.executable, str(SCRIPT), *arguments], cwd=root, env=environment,
                              capture_output=True, text=True, timeout=120)

    @staticmethod
    def ran(process):
        return re.findall(r"^\w+ \(([\w.]+)\) \.\.\. ok$", process.stderr, re.M)


class ShardRunTests(Trees):
    def test_the_shards_run_every_test_once_and_each_in_one_run(self):
        root = self.tree(test_first=PASS, test_second=PASS.replace("A", "C").replace("B", "D"), test_third=PASS.replace("B", "E"))
        seen = []
        for index in (1, 2, 3):
            process = self.launch(root, "--shard", "%d/3" % index)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(len(re.findall(r"^Ran \d+ tests? in", process.stderr, re.M)), 1)
            self.assertTrue(self.ran(process))
            seen += self.ran(process)
        expected = [module + "." + cls + "." + test for module, names in
                    (("test_first", "AB"), ("test_second", "CD"), ("test_third", "AE"))
                    for cls in names for test in ("test_one", "test_two")]
        self.assertEqual(sorted(seen), sorted(expected))
        checked = self.launch(root, "--check", "3")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        self.assertIn("12 tests of 6 classes", checked.stdout)
        # More shards than classes leave one empty: the check says so, and that shard fails instead of passing.
        self.assertEqual(self.launch(root, "--check", "7").returncode, 1)
        empty = self.launch(self.tree(test_only=PASS.split("class B")[0]), "--shard", "2/2")
        self.assertEqual(empty.returncode, 5)
        self.assertIn("ran no test", empty.stdout)

    def test_a_shard_is_the_reference_program_with_fewer_tests(self):
        root = self.tree(test_sees=SEES)
        reference = self.launch(root, program=[sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"])
        self.assertEqual(reference.returncode, 0, reference.stderr)
        expected = json.loads((root / "seen.json").read_text())
        self.assertEqual(expected[0][1:], ["discover", "-s", "tests", "-v"])
        for arguments in (("--shard", "1/1"), ("--only", "test_sees.Sees.test_what_the_program_is")):
            (root / "seen.json").unlink()
            self.assertEqual(self.launch(root, *arguments).returncode, 0)
            self.assertEqual(json.loads((root / "seen.json").read_text()), expected, arguments)

    def test_a_module_that_does_not_import_fails_every_shard(self):
        root = self.tree(test_fine=PASS, test_broken="import no_such_module_of_this_test\n")
        for index in (1, 2):
            process = self.launch(root, "--shard", "%d/2" % index)
            self.assertEqual(process.returncode, 1, process.stderr)
            self.assertIn("no_such_module_of_this_test", process.stderr)


class RerunTests(Trees):
    def test_a_test_that_failed_once_passes_alone_and_is_named_as_flaky(self):
        root = self.tree(test_fine=PASS, test_once=ONCE)
        process = self.launch(root, "--shard", "1/1")
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(re.findall(r"^Ran (\d+) tests? in", process.stderr, re.M), ["6", "2"])
        names = ["test_once.Once.test_once", "test_once.Once.test_part"]
        for name in names:
            self.assertIn("::warning title=Flaky test::" + name + " failed in shard 1/1 and passed alone", process.stdout)
        summary = (root / "summary.md").read_text()
        self.assertIn("Flaky: failed in shard 1/1, passed alone", summary)
        self.assertEqual(re.findall(r"^- `(.+)`$", summary, re.M), names)
        # Nothing fails now, so nothing is run again or reported.
        (root / "summary.md").unlink()
        quiet = self.launch(root, "--shard", "1/1")
        self.assertEqual((quiet.returncode, "::warning" in quiet.stdout, (root / "summary.md").exists()), (0, False, False))
        # The tests a shard runs again are loaded as the shard loads them, and only they run.
        alone = self.launch(root, "--only", *names)
        self.assertEqual((alone.returncode, self.ran(alone)), (0, names))
        self.assertNotEqual(self.launch(root, "--only", "test_once.Once.test_no_such").returncode, 0)

    def test_a_test_that_fails_again_alone_fails_the_shard(self):
        root = self.tree(test_fine=PASS, test_once=ONCE, test_always=ALWAYS)
        process = self.launch(root, "--shard", "1/1")
        self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
        self.assertNotIn("::warning", process.stdout)
        self.assertIn("Failed in shard 1/1 and again alone", (root / "summary.md").read_text())

    def test_many_failures_or_a_module_that_does_not_import_are_not_run_again(self):
        many = self.launch(self.tree(test_fine=PASS, test_many=MANY), "--shard", "1/1")
        self.assertEqual(many.returncode, 1)
        self.assertEqual(len(re.findall(r"^Ran \d+ tests? in", many.stderr, re.M)), 1)
        self.assertIn("Not run again", many.stdout)
        root = self.tree(test_fine=PASS, test_broken="import no_such_module_of_this_test\n")
        broken = self.launch(root, "--shard", "1/2")
        self.assertEqual(broken.returncode, 1, broken.stderr)
        self.assertIn("Not run again", broken.stdout)
        self.assertFalse((root / "summary.md").exists())


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(WORKFLOW.is_file(), "a tree without the workflow")
    def test_a_pull_request_runs_every_shard(self):
        listed = re.findall(r'"(\d+)/(\d+)"', WORKFLOW.read_text(encoding="utf-8"))
        total = len(listed)
        self.assertGreater(total, 1)
        self.assertEqual(listed, [(str(index), str(total)) for index in range(1, total + 1)])


if __name__ == "__main__":
    unittest.main()
