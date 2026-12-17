# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed file that fails in the job's scope baseline tree goes back to its designer, as a veto does.

The design runs as in test_leaf_test_design (its repository, its scripted designer and reviewer); the scope
baseline tree is stood in for by a callable, as a job gives one (execution._scope_trial), and the run of
designed files in a real tree is tested on a tree of its own."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import test_leaf_test_design as design
from nanolize import leaf_test_design, scope_baseline, verification

DIRECTORY = "tests/nanolize_contracts/extra/"
WHY = [leaf_test_design.OUT_OF_SCOPE, "This file passes on the original and fails without the removed capabilities."]


class ReturnTests(unittest.TestCase):
    setUp = design.LeafTestDesignTests.setUp
    runner = design.LeafTestDesignTests.runner
    design = design.LeafTestDesignTests.design

    def scope(self, refuses):
        """A scope trial that refuses the files ``refuses(test)`` says; ``asked`` keeps what it was given."""
        self.asked, self.beside = [], []

        def trial(tests, shown, beside):
            self.asked.append(sorted(test["path"].rsplit("/", 1)[-1] for test in tests))
            self.beside.append(sorted(test["path"].rsplit("/", 1)[-1] for test in beside))
            self.assertTrue(all(Path(shown[test["check"]["name"]]).is_file() for test in tests))  # each with its oracle
            return {test["path"]: list(WHY) for test in tests if refuses(test)}
        return trial

    def entries(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_a_file_that_fails_without_the_removed_capabilities_goes_back_once_to_be_corrected(self):
        reviewer = {"runner_argv": self.runner("job"), "run_timeout": 60}  # a reviewer that accepts every file
        unrevised = []
        # The file is refused until it also asserts what the leaf does with one (the scripted correction).
        refuses = lambda test: "zero" in test["path"] and "export(1)" not in test["content"]
        accepted, rejected, failures, _ = self.design("revise", time.time() + 600, reviewer, unrevised=unrevised,
                                                      scope=self.scope(refuses))
        self.assertEqual(([test["path"] for test in accepted], failures,
                          [(item["round"], item["path"], item["reasons"]) for item in rejected]),
                         ([DIRECTORY + "test_export.py", DIRECTORY + "test_zero.py"], [],
                          [("scope", DIRECTORY + "test_zero.py", WHY)]))
        entries = self.entries()
        self.assertEqual([entry["mode"] for entry in entries], ["revise", "job", "revise", "job"])
        # No reviewer read the refused file: the first review got the other one alone.
        self.assertEqual([[test["path"] for test in entry["payload"]["tests"]] for entry in entries if entry["mode"] == "job"],
                         [[DIRECTORY + "test_export.py"], [DIRECTORY + "test_zero.py"]])
        # Its designer was asked once more, to correct that file alone, with the reason it was refused for.
        second = [entry for entry in entries if entry["mode"] == "revise"][1]
        self.assertEqual({key: second["payload"][key] for key in ("wanted", "revise", "feedback")},
                         {"wanted": "revision", "revise": [DIRECTORY + "test_zero.py"],
                          "feedback": [{"path": DIRECTORY + "test_zero.py", "reasons": WHY}]})
        # What it wrote was tried without the removed capabilities too, then reviewed, and is accepted as corrected.
        self.assertEqual(self.asked, [["test_export.py", "test_zero.py"], ["test_zero.py"]])
        # The design's other accepted files are in the tree while a file is tried (it may import from one).
        self.assertEqual(self.beside, [[], ["test_export.py"]])
        self.assertTrue(accepted[1]["content"].endswith("    assert extra.export(1) == '2'\n"))
        self.assertEqual(unrevised, [])

    def test_a_leaf_whose_only_file_is_refused_is_asked_for_tests_again_and_a_second_refusal_is_final(self):
        reviewer = {"runner_argv": self.runner("job"), "run_timeout": 60}
        unrevised = []
        # "zero" answers with the same file every time: refused, given back, refused again, dropped.
        accepted, rejected, failures, _ = self.design("zero", time.time() + 600, reviewer, unrevised=unrevised,
                                                      scope=self.scope(lambda test: True))
        self.assertEqual((accepted, failures, [(item["round"], item["reasons"]) for item in rejected]),
                         ([], [], [("scope", WHY), ("scope-2", WHY)]))
        entries = self.entries()
        self.assertEqual([entry["mode"] for entry in entries], ["zero", "zero"])  # no review of a refused file
        self.assertEqual([entry["payload"]["feedback"] for entry in entries],
                         [[], [{"path": DIRECTORY + "test_zero.py", "reasons": WHY}]])
        # The second refusal was given to nobody: nothing checks what the file checked, which is counted.
        self.assertEqual([(item["round"], item["path"].rsplit("/", 1)[-1], item["cases"]) for item in unrevised],
                         [("scope-2", "test_zero.py", 1)])

    def test_a_design_without_a_scope_trial_is_as_it_was(self):
        reviewer = {"runner_argv": self.runner("job"), "run_timeout": 60}
        accepted, rejected, failures, _ = self.design("good", time.time() + 600, reviewer)
        self.assertEqual(([test["path"].rsplit("/", 1)[-1] for test in accepted], rejected, failures),
                         (["test_export.py", "test_zero.py"], [], []))
        self.assertEqual([entry["mode"] for entry in self.entries()], ["good", "job"])


CHECK = "import sys\nfrom core import run\n%s\nprint(run(2))\n"


class DesignedRunTests(unittest.TestCase):
    """scope_baseline.designed on a tree of its own: the files are written, run as a candidate's checks
    are, compared with what their trial showed, and taken out again."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.original, self.tree = self.base / "original", self.base / "tree"
        for root, files in ((self.original, {"core.py": "def run(value):\n    return value * 2\n",
                                             "extra.py": "def export(value):\n    return str(value)\n"}),
                            (self.tree, {"core.py": "def run(value):\n    return value * 2\n"})):
            root.mkdir()
            for name, text in files.items():
                (root / name).write_text(text)
            for arguments in (["init", "--quiet", "--initial-branch=main"], ["add", "--all"],
                              ["-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "--quiet", "-m", "tree"]):
                subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True)

    def designed(self):
        files = {"checks/uses_core.py": CHECK % "", "checks/uses_extra.py": CHECK % "import extra"}
        return [{"path": path, "content": content, "capability": "core",
                 "check": {"name": "designed-" + Path(path).stem, "argv": [sys.executable, "-B", path],
                           "env": {"PYTHONPATH": "."}, "compare": "output", "inputs": [path]}}
                for path, content in files.items()]

    def baseline(self, tests):
        """What a trial keeps of the files on the original: a sealed baseline of their checks."""
        for test in tests:
            (self.original / test["path"]).parent.mkdir(exist_ok=True)
            (self.original / test["path"]).write_text(test["content"])
        record = verification.capture_baseline(self.original, [test["check"] for test in tests],
                                               output=self.base / "baseline.json", allow_execution=True)
        self.assertEqual((record["status"], record["issues"]), ("baseline_captured", []))
        return {test["check"]["name"]: str(self.base / "baseline.json") for test in tests}

    def test_a_file_that_needs_what_the_tree_lacks_is_found_and_the_tree_is_left_as_it_was(self):
        tests = self.designed()
        failed = scope_baseline.designed(self.tree, tests, self.baseline(tests))
        self.assertEqual(sorted(failed), ["checks/uses_extra.py"])
        self.assertIsNone(failed["checks/uses_extra.py"]["cases"])
        self.assertIn("No module named 'extra'", failed["checks/uses_extra.py"]["output"])
        self.assertFalse((self.tree / "checks").exists())
        self.assertEqual(subprocess.run(["git", "-C", str(self.tree), "status", "--porcelain"], capture_output=True,
                                        text=True).stdout, "")

    def test_the_other_accepted_files_are_in_the_tree_while_a_file_runs(self):
        helper = {"path": "checks/helper.py", "content": "VALUE = 4\n"}
        user = {"path": "checks/uses_helper.py", "capability": "core",
                "content": "import sys\nsys.path.insert(0, 'checks')\nfrom helper import VALUE\nfrom core import run\nprint(run(2) == VALUE)\n",
                "check": {"name": "designed-uses_helper", "argv": [sys.executable, "-B", "checks/uses_helper.py"],
                          "env": {"PYTHONPATH": "."}, "compare": "output", "inputs": ["checks/uses_helper.py"]}}
        (self.original / "checks").mkdir()
        (self.original / helper["path"]).write_text(helper["content"])
        shown = self.baseline([user])
        self.assertEqual(sorted(scope_baseline.designed(self.tree, [user], shown)), ["checks/uses_helper.py"])  # alone: fails
        self.assertEqual(scope_baseline.designed(self.tree, [user], shown, [helper]), {})                      # beside: passes
        self.assertFalse((self.tree / "checks").exists())

    def test_a_path_the_tree_holds_already_is_not_written_over_and_not_tried(self):
        tests = self.designed()
        shown = self.baseline(tests)
        (self.tree / "checks").mkdir()
        (self.tree / "checks/uses_extra.py").write_text("kept\n")
        self.assertEqual(scope_baseline.designed(self.tree, tests, shown), {})
        self.assertEqual((self.tree / "checks/uses_extra.py").read_text(), "kept\n")


if __name__ == "__main__":
    unittest.main()
