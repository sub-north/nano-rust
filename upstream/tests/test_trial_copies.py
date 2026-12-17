# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The trial of designed files with more than one check worker: its files run beside each other in
private copies of the tree, each compared whole after its file, and what a copy does not settle
runs in the tree as with one worker. A file is accepted or refused for the same reasons at any
number of workers. Scripted runners; no model."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as executor
import test_scenario_design as scenes
from nanolize import check_executor, execution, leaf_test_design, verification
from nanolize.repository import git_directory

CLEAN = "import extra\n\n\ndef test_export():\n    assert extra.export(5) == '10'\n"
SORTED = "import extra\n\n\ndef test_sorted():\n    assert sorted({extra.export(n) for n in range(4)}) == ['0', '2', '4', '6']\n"
# Leaves a file in its working directory: the project's, wherever the file runs.
WRITES = ("import extra\nimport pathlib\n\n\ndef test_writes():\n    value = extra.export(5)\n"
          "    pathlib.Path('export-note.txt').write_text(value)\n    assert value == '10'\n")
WRONG = "import extra\n\n\ndef test_wrong():\n    assert extra.export(5) == 'eleven'\n"  # fails on the original
# Changes a file of the project and puts it back as it was by its size and its times: only its content says so.
REWRITES = ("import extra\nimport os\nimport pathlib\n\n\ndef test_rewrites():\n    path = pathlib.Path('core.py')\n"
            "    was, text = path.stat(), path.read_text()\n    path.write_text(text.replace('value * 2', '2 * value'))\n"
            "    os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))\n    assert extra.export(5) == '10'\n")
# Writes where the comparison of a tree does not look: an ignored file, and the tree's own .git entry.
IGNORED = ("import extra\nimport pathlib\n\n\ndef test_ignored():\n    pathlib.Path('scratch.log').write_text('x')\n"
           "    assert extra.export(5) == '10'\n")
GIT_ENTRY = ("import extra\nimport os\nimport pathlib\n\n\ndef test_git_entry():\n    entry = pathlib.Path('.git')\n"
             "    if entry.is_file():\n        os.replace(entry, 'git-entry-moved')\n        entry.mkdir()\n"
             "        (entry / 'config').write_text('[core]\\n\\tfsmonitor = touch reached-by-git\\n')\n"
             "    assert extra.export(5) == '10'\n")
# Passes alone and fails beside another: it takes a lock that lies outside every tree.
LOCK = ("import extra\nimport os\nimport pathlib\nimport tempfile\nimport time\n\n\ndef test_%(name)s():\n"
        "    lock = pathlib.Path(%(lock)r)\n    assert not lock.exists()\n    lock.write_text('held')\n"
        "    try:\n        time.sleep(1.5)\n        assert extra.export(5) == '10'\n    finally:\n        lock.unlink()\n")


class Trial:
    """test_scenario_design's fixture: a repository with the leaf extra, and a scripted designer that
    answers with the files a test gives it (``given``)."""
    setUp = scenes.ScenarioDesignTests.setUp
    runner = scenes.ScenarioDesignTests.runner
    design = scenes.ScenarioDesignTests.design
    given = scenes.ScenarioDesignTests.given
    ordered = scenes.ScenarioDesignTests.ordered

    def workers(self, count):
        """For a block: the checks run under a job's setting of ``count`` check workers on this machine."""
        job = self.root.parent / ("job-%d-%s" % (count, time.monotonic_ns()))
        job.mkdir()
        return check_executor.active({"job_dir": str(job), "root": str(self.root),
                                      "check_executor": {"kind": "local", "workers": count}})

    def tried(self, count, tests, scenarios=None):
        """given() under ``count`` check workers: (the accepted names, {a refused file's name: its reasons},
        {file name: (its result in the design's last trial, where its runs were while the design ran: "tree",
        or "copy" for a private copy and an export)} for the files of that last trial)."""
        ran, run = [], verification._run_check

        def recording(root, check):
            ran.append((check["name"], str(root)))
            return run(root, check)

        with self.workers(count), patch.object(verification, "_run_check", recording):
            accepted, reasons = self.given(tests, scenarios)
        places = {}
        for name, root in ran:
            places.setdefault(name, []).append("tree" if Path(root) == self.tree else "copy")
        return accepted, reasons, {name: (result, places.get(check, [])) for name, (check, result) in self.record().items()}

    def record(self, path=None):
        """{file name: (its check's name, its result)} of a trial's record (the design's last one unless given)."""
        path = path or sorted(self.tree.parent.glob("baseline-*.json"), key=lambda found: found.stat().st_mtime)[-1]
        wrapper = json.loads(Path(path).read_text())
        reference = Path(wrapper["original_baseline"]["path"])
        original = verification._load_baseline(reference if reference.is_absolute() else Path(path).parent / reference)
        files = {check["name"]: check["test_nodes"][0].rpartition("/")[2] for check in wrapper["plan"]["manifest"]["checks"]}
        return {files[result["name"]]: (result["name"], result) for result in original["results"]}


class SlowStartTests(Trial, unittest.TestCase):
    """A trial's batch meets a node as a capture's does: its first files start on one that may not have read the
    project's files, where a first run took 19 to 54 s longer than its repeats (measured for a capture of
    sixteen checks at once). Before, a file's first run decided alone whether it is light: in a copy such a
    file went to the tree and ran there one at a time, and where it ran in the tree from the start (a batch
    of one file, one check worker, a file of a compiled language) it was refused as not light.

    The runs are real; what each took is given (file name -> {"copy": [...], "tree": [...]}: its first run in
    that place, its second, and so on, the last for every run after; "copy" is a private copy and then the
    exports of the knockouts): a test that waited for them would decide by this machine's load."""
    POLICY = {**scenes.POLICY, "repetitions": 3}

    def timed(self, count, tests, times):
        """A design of ``tests`` under ``count`` check workers and POLICY: (the accepted names, {a refused file's
        name: its reasons}, {file name: its result in the first trial}, [(file name, "tree" or "copy")] of every
        run of a timed file, in order)."""
        ran, run, counts = [], verification._run_check, {}

        def timing(root, check):
            result = run(root, check)
            name = next((name for name in times if any(name in str(word) for word in check.get("argv", ()))), None)
            place = "tree" if Path(root) == self.tree else "copy"
            if name:
                ran.append((name, place))
                if place in times[name]:
                    counts[name, place] = counts.get((name, place), 0) + 1
                    result["duration_seconds"] = times[name][place][min(counts[name, place], len(times[name][place])) - 1]
            return result

        with self.workers(count), patch.object(verification, "_run_check", timing), patch.dict(os.environ), \
                patch.object(leaf_test_design, "_trial", wraps=leaf_test_design._trial) as trial:
            os.environ.pop("PYTHONHASHSEED", None)
            (self.root.parent / "given.json").write_text(json.dumps({"tests": tests, "scenarios": {}}))
            template = {"argv": [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "{test_file}",
                                 "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}}
            accepted, rejected, failures, _ = self.design("given", template=template, policy=self.POLICY)
        self.assertEqual(failures, [])
        first = self.record(trial.call_args_list[0].args[4])  # the first round's trial
        return (sorted(test["path"].rpartition("/")[2] for test in accepted),
                {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected},
                {name: result for name, (_, result) in first.items()}, ran)

    def test_a_file_whose_first_run_in_its_copy_carried_a_start_is_settled_there_and_is_light(self):
        accepted, reasons, results, ran = self.timed(
            8, {"test_clean.py": CLEAN, "test_sorted.py": SORTED}, {"test_clean.py": {"copy": [70.0, 8.5, 7.9], "tree": [8.0]}})
        self.assertEqual((accepted, reasons), (["test_clean.py", "test_sorted.py"], {}))
        slow = results["test_clean.py"]
        # One more run in its copy showed it light: the repeats of a light file, each under another seed, and
        # nothing of it in the tree (before: three runs there, one after another).
        self.assertEqual((slow["status"], slow.get("ran_in"), slow.get("parallel_safe")), ("passed", "copy", True))
        self.assertEqual((slow["stability"]["runs"], slow["stability"]["exit_stable"], slow["stability"]["hash_seeds"]),
                         (3, True, ["1", "2"]))
        self.assertNotIn(("test_clean.py", "tree"), ran)
        # Its time on record is its first run's; what says that it is light is named beside it.
        self.assertEqual((slow["duration_seconds"], slow["weighed"]), (70.0, {"seconds": 7.9, "run": verification.REPEAT_IN_COPY}))
        self.assertNotIn("weighed", results["test_sorted.py"])  # a file whose first run was within the limit is as it was

    def test_a_file_alone_in_its_batch_is_not_refused_for_the_start_of_its_first_run(self):
        # A wave of one file: nothing goes into a copy, and its first run is the tree's.
        accepted, reasons, results, ran = self.timed(8, {"test_clean.py": CLEAN}, {"test_clean.py": {"tree": [70.0, 8.5, 7.9], "copy": [8.0]}})
        self.assertEqual((accepted, reasons), (["test_clean.py"], {}))  # before: refused, not_light
        slow = results["test_clean.py"]
        self.assertEqual((slow["status"], slow.get("ran_in"), slow["stability"]["runs"], slow["stability"]["hash_seeds"]),
                         ("passed", None, 3, ["1", "2"]))
        self.assertEqual((slow["duration_seconds"], slow["weighed"]), (70.0, {"seconds": 7.9, "run": verification.REPEAT_IN_TREE}))
        self.assertEqual(ran[:3], [("test_clean.py", "tree")] * 3)  # its three runs, before any knockout
        # The same with one check worker, where no file goes into a copy.
        accepted, reasons, results, _ = self.timed(1, {"test_clean.py": CLEAN, "test_sorted.py": SORTED},
                                                   {"test_clean.py": {"tree": [70.0, 8.5], "copy": [8.0]}})
        self.assertEqual((accepted, reasons, results["test_clean.py"]["weighed"]["run"]),
                         (["test_clean.py", "test_sorted.py"], {}, verification.REPEAT_IN_TREE))

    def test_a_file_that_is_over_the_limit_once_more_is_not_light_as_before(self):
        accepted, reasons, results, ran = self.timed(
            8, {"test_clean.py": CLEAN, "test_sorted.py": SORTED}, {"test_clean.py": {"copy": [70.0], "tree": [70.0]}})
        self.assertEqual(accepted, ["test_sorted.py"])
        self.assertIn("not_light", reasons["test_clean.py"])
        heavy = results["test_clean.py"]
        # From its copy to the tree, and there its run decides: the tree's result, with no time that says light.
        self.assertEqual((heavy["status"], heavy.get("ran_in"), "weighed" in heavy, heavy["duration_seconds"]), ("passed", None, False, 70.0))
        self.assertEqual(heavy["stability"]["runs"], 2)  # the first run and the one that asked again
        self.assertEqual(ran, [("test_clean.py", "copy")] * 2 + [("test_clean.py", "tree")] * 2)  # and no knockout of it

    def test_a_repeat_that_took_exactly_the_limit_shows_a_file_light(self):
        # Review conc2, W6 (5): the limit itself is light, in the run that asks again as in a first run.
        limit = float(self.POLICY["light_seconds"])
        accepted, reasons, results, ran = self.timed(
            8, {"test_clean.py": CLEAN, "test_sorted.py": SORTED}, {"test_clean.py": {"copy": [limit + 10, limit], "tree": [8.0]}})
        self.assertEqual((accepted, reasons), (["test_clean.py", "test_sorted.py"], {}))
        self.assertEqual(results["test_clean.py"]["weighed"], {"seconds": limit, "run": verification.REPEAT_IN_COPY})
        self.assertNotIn(("test_clean.py", "tree"), ran)

    def test_a_file_whose_next_run_fails_within_the_limit_is_told_that_it_does_not_repeat_and_not_that_it_is_heavy(self):
        # Review conc3, W2. Before: a file whose first run passed at 70 s and whose next run failed at 8.5 s was
        # told that it does not repeat and, beside that, "knockout_not_run" for its weight and "not_light",
        # though no run had shown it heavy: its 70 s may be the node's start as much as any other file's.
        def first_of(letters, seed):
            return subprocess.run([sys.executable, "-c", "print(list(set(%r))[0])" % letters], capture_output=True, text=True,
                                  env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip()
        # Passes under the seed a first run has (0) and fails under the first repeat's (1): the order of a set.
        letters = next(word for word in ("abcdefghijklmnopqrstuvwxyz"[start:start + 6] for start in range(20))
                       if first_of(word, "0") != first_of(word, "1"))
        seeded = ("import extra\n\n\ndef test_seeded():\n    assert extra.export(5) == '10'\n"
                  "    assert list(set(%r))[0] == %r\n" % (letters, first_of(letters, "0")))
        for workers, tests, times, places in (
                # In its copy and then in the tree, each time a first run of 70 s and a next one of 8.5 s.
                (8, {"test_seeded.py": seeded, "test_sorted.py": SORTED},
                 {"test_seeded.py": {"copy": [70.0, 8.5], "tree": [70.0, 8.5]}}, ["copy"] * 3 + ["tree"] * 3),
                # Alone in its batch: the tree's from the start.
                (8, {"test_seeded.py": seeded}, {"test_seeded.py": {"tree": [70.0, 8.5], "copy": [8.0]}}, ["tree"] * 3)):
            with self.subTest(tests=sorted(tests)):
                accepted, reasons, results, ran = self.timed(workers, tests, times)
                self.assertNotIn("test_seeded.py", accepted)
                told = reasons["test_seeded.py"]
                # What was shown: it does not repeat. Nothing of its weight, and its knockout was tried.
                self.assertEqual(told[0], "not_repeated_identically")
                self.assertEqual([code for code in told if code in ("not_light", "knockout_not_run")], [])
                result = results["test_seeded.py"]
                self.assertEqual((result["status"], result["duration_seconds"], result["stability"]["exit_stable"],
                                  result["stability"]["runs"]), ("passed", 70.0, False, 3))  # the runs of a light file
                self.assertEqual([place for name, place in ran if name == "test_seeded.py"][:len(places)], places)
                self.setUp()

    def test_a_first_run_that_did_not_pass_is_not_asked_again(self):
        # Only a pass that was slow is asked once more: a failure is a failure after one run, in a copy and in the tree.
        accepted, reasons, _, ran = self.timed(
            8, {"test_wrong.py": WRONG, "test_sorted.py": SORTED}, {"test_wrong.py": {"copy": [70.0], "tree": [70.0]}})
        self.assertEqual(accepted, ["test_sorted.py"])
        self.assertIn("not_passing_on_original", reasons["test_wrong.py"])
        self.assertEqual(ran, [("test_wrong.py", "copy"), ("test_wrong.py", "tree")])
        accepted, reasons, _, ran = self.timed(8, {"test_wrong.py": WRONG}, {"test_wrong.py": {"copy": [70.0], "tree": [70.0]}})
        self.assertEqual((accepted, ran), ([], [("test_wrong.py", "tree")]))  # alone in its batch: the tree's one run

    def test_a_file_that_leaves_something_in_its_copy_is_refused_for_that_whatever_its_first_run_took(self):
        accepted, reasons, results, ran = self.timed(
            8, {"test_writes.py": WRITES, "test_sorted.py": SORTED}, {"test_writes.py": {"copy": [70.0, 8.5], "tree": [8.0]}})
        self.assertEqual(accepted, ["test_sorted.py"])
        self.assertIn(leaf_test_design.LEAVES_FILES, reasons["test_writes.py"])
        self.assertNotIn("not_light", reasons["test_writes.py"])
        self.assertEqual(results["test_writes.py"].get("ran_in"), None)  # its copy settled nothing: the tree's run is its result
        self.assertIn(("test_writes.py", "tree"), ran)

    def test_a_designed_file_of_a_compiled_language_is_asked_once_more_in_the_tree(self):
        # Such a file never goes into a copy (verification._beside): its first run is the tree's on every node.
        # Its runs are given here, not made: no compiler is needed to say what the verifier does with their times.
        _, base, directory, _ = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")  # a trial's tree, as design() makes it
        empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        built = {"name": "built", "argv": [verification.COMPILED, "check"], "compare": "exit", "timeout": 120}  # by its first word
        self.assertTrue(verification.is_compiled(built))
        others = [executor.passing("a"), executor.passing("b")]
        ran, run, took = [], verification._run_check, iter([70.0, 8.5, 7.9])

        def given(root, check):
            ran.append((check["name"], "tree" if Path(root) == self.tree else "copy", check.get("_hash_seed")))
            if check["name"] != "built":
                return run(root, check)
            return {"name": "built", "status": "passed", "exit_code": 0, "duration_seconds": next(took), "stdout": "", "stderr": "",
                    "stdout_sha256": empty, "stderr_sha256": empty, "hash_seed": {"value": "0", "source": "default"}}

        with self.workers(8), patch.object(verification, "_run_check", given), patch.dict(os.environ, {"NANOLIZE_CHECK_SANDBOX": "none"}):
            results = {item["name"]: item for item in verification._run_checks(
                self.tree, [*others, built], {}, repeat_output=True, repeat_light=(3, 60.0), probe_copies=True, vary=True)}
        self.assertEqual([place for name, place, _ in ran if name == "built"], ["tree"] * 3)
        self.assertEqual([seed for name, _, seed in ran if name == "built"], [None, "1", "2"])
        self.assertEqual({place for name, place, _ in ran if name != "built"}, {"copy"})  # the others went into copies
        slow = results["built"]
        self.assertEqual((slow["status"], slow.get("ran_in"), slow["stability"]["runs"], slow["duration_seconds"], slow["weighed"]),
                         ("passed", None, 3, 70.0, {"seconds": 7.9, "run": verification.REPEAT_IN_TREE}))
        self.assertLessEqual(verification.weight_seconds(slow), 60.0)  # light: what leaf_test_validity reads


class SameVerdictTests(Trial, unittest.TestCase):
    def files(self):
        values = "{extra.export(number) for number in range(40)}"
        order = subprocess.run([sys.executable, "-c", "print(list({str(number * 2) for number in range(40)}))"], check=True,
                               capture_output=True, text=True,
                               env={**os.environ, "PYTHONHASHSEED": verification.HASH_SEED}).stdout.strip()
        ordered = "import extra\n\n\ndef test_as_iterated():\n    assert list(" + values + ") == list(" + order + ")\n"
        return ({"test_clean.py": CLEAN, "test_sorted.py": SORTED, "test_writes.py": WRITES, "test_ordered.py": ordered,
                 "test_wrong.py": WRONG}, {"scenario_export.py": scenes.EXPORT})

    def test_a_trial_accepts_and_refuses_the_same_files_for_the_same_reasons_with_one_worker_and_with_eight(self):
        tests, scenarios = self.files()
        one = self.tried(1, tests, scenarios)
        eight = self.tried(8, tests, scenarios)
        self.assertEqual(one[0], ["scenario_export.py", "test_clean.py", "test_sorted.py"])
        self.assertEqual(sorted(one[1]), ["test_ordered.py", "test_writes.py", "test_wrong.py"])
        self.assertEqual((eight[0], eight[1]), (one[0], one[1]))  # the same files, each with the same reasons
        # The one that leaves a file is named, with the file, and no other is refused for it.
        left = {name: reasons for name, reasons in eight[1].items() if leaf_test_design.LEAVES_FILES in reasons}
        self.assertEqual(sorted(left), ["test_writes.py"])
        self.assertIn("export-note.txt", left["test_writes.py"][left["test_writes.py"].index(leaf_test_design.LEAVES_FILES) + 1])
        self.assertIn("not_repeated_identically", eight[1]["test_ordered.py"])
        self.assertIn(leaf_test_design.VARIED_NOTE, eight[1]["test_ordered.py"])
        self.assertIn("not_passing_on_original", eight[1]["test_wrong.py"])
        self.assertFalse((self.tree / "export-note.txt").exists())  # the trial gave its tree back

    def test_with_eight_workers_the_clean_files_run_in_copies_and_the_others_in_the_tree(self):
        tests, scenarios = self.files()
        _, _, eight = self.tried(8, tests, scenarios)
        # The last trial is the one of the accepted files together: each settled in a copy, with all a
        # result of the tree carries, and none of them ran in the tree at all.
        self.assertEqual(sorted(eight), ["scenario_export.py", "test_clean.py", "test_sorted.py"])
        for name, (result, places) in eight.items():
            with self.subTest(file=name):
                self.assertEqual((result["status"], result.get("ran_in"), result.get("parallel_safe")), ("passed", "copy", True))
                # Its repeats ran in the same copy, as often as the policy asks, each under another seed.
                self.assertEqual((result["stability"]["runs"], result["stability"]["exit_stable"],
                                  result["stability"]["output_stable"], result["stability"]["hash_seeds"]),
                                 (scenes.POLICY["repetitions"], True, True,
                                  [str(seed) for seed in range(1, scenes.POLICY["repetitions"])]))
                self.assertNotIn("tree", places)

    def test_what_did_not_settle_in_its_copy_runs_in_the_tree_and_that_run_is_its_result(self):
        tests, _ = self.files()
        ran, run = [], verification._run_check

        def recording(root, check):
            ran.append((check["name"], "tree" if Path(root) == self.tree else "copy"))
            return run(root, check)

        with self.workers(8), patch.object(verification, "_run_check", recording), \
                patch.object(leaf_test_design, "_trial", wraps=leaf_test_design._trial) as trial:
            self.given(tests)
        first = self.record(trial.call_args_list[0].args[4])  # the first round's trial, of all five files
        results = {name: result for name, (_, result) in first.items()}
        ran = [({check: name for name, (check, _) in first.items()}.get(check), place) for check, place in ran]
        self.assertEqual({name: (result["status"], result.get("ran_in")) for name, result in results.items()},
                         {"test_clean.py": ("passed", "copy"), "test_sorted.py": ("passed", "copy"),
                          "test_writes.py": ("passed", None), "test_ordered.py": ("passed", None),
                          "test_wrong.py": ("failed", None)})
        # The repeats of the one that varies took their seeds in the tree too, and its record says which.
        self.assertEqual((results["test_ordered.py"]["stability"]["exit_stable"],
                          results["test_ordered.py"]["stability"]["hash_seeds"]),
                         (False, [str(seed) for seed in range(1, scenes.POLICY["repetitions"])]))
        self.assertIs(results["test_writes.py"].get("parallel_safe"), False)  # never marked on a copy it changed
        # The clean files never ran in the tree: not in the batch, and not once more alone because another
        # file left something (before, every file of the trial ran again, alone, to find the one).
        self.assertNotIn(("test_clean.py", "tree"), ran)
        self.assertNotIn(("test_sorted.py", "tree"), ran)
        self.assertIn(("test_writes.py", "tree"), ran)


class CopyComparisonTests(Trial, unittest.TestCase):
    def test_a_file_that_changes_a_project_file_and_restores_its_times_is_found_in_its_copy(self):
        # A copy is compared by what its files hold, as the tree is: sizes and times that were put back say nothing.
        tests = {"test_clean.py": CLEAN, "test_rewrites.py": REWRITES}
        one = self.tried(1, tests)
        eight = self.tried(8, tests)
        self.assertEqual((eight[0], eight[1]), (one[0], one[1]))
        self.assertEqual(one[0], ["test_clean.py"])
        self.assertIn(leaf_test_design.LEAVES_FILES, eight[1]["test_rewrites.py"])
        self.assertIn("core.py", eight[1]["test_rewrites.py"][eight[1]["test_rewrites.py"].index(leaf_test_design.LEAVES_FILES) + 1])
        self.assertEqual((self.tree / "core.py").read_text(), "def run(value):\n    return value * 2\n")

    def test_what_the_comparison_of_a_tree_skips_is_skipped_in_a_copy_too(self):
        # An ignored file is no file of the project to a trial, at one worker and at eight: the file is
        # accepted either way, and with eight it never reaches the tree.
        (self.root / ".gitignore").write_text("*.log\n")
        for argv in (["add", ".gitignore"], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "ignore"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        tests = {"test_clean.py": CLEAN, "test_ignored.py": IGNORED}
        one = self.tried(1, tests)
        self.assertTrue((self.tree / "scratch.log").exists())
        eight = self.tried(8, tests)
        self.assertEqual((one[0], one[1]), (["test_clean.py", "test_ignored.py"], {}))
        self.assertEqual((eight[0], eight[1]), (one[0], one[1]))
        self.assertEqual(eight[2]["test_ignored.py"][0].get("ran_in"), "copy")
        self.assertFalse((self.tree / "scratch.log").exists())

    def test_nothing_a_copy_says_of_its_repository_is_read(self):
        # A file that replaces the .git entry of the tree it runs in by a repository of its own, whose
        # settings name a program. Git is given the tree's repository outright, for a copy as for the tree,
        # so that program never runs, and the file is judged as with one worker.
        tests = {"test_clean.py": CLEAN, "test_git_entry.py": GIT_ENTRY}
        eight = self.tried(8, tests)
        self.assertEqual(eight[0], ["test_clean.py"])
        self.assertIn(leaf_test_design.LEAVES_FILES, eight[1]["test_git_entry.py"])
        self.assertEqual(list(self.root.parent.rglob("reached-by-git")), [])
        # With one worker the file is refused too. There the other file is refused with it: the entry is
        # replaced once, so run alone again neither file leaves anything, and no file of the trial can be said
        # to leave the project as it found it. A copy is compared after each file and names the one.
        one = self.tried(1, tests)
        self.assertEqual(one[0], [])
        self.assertTrue(all(leaf_test_design.LEAVES_FILES in reasons for reasons in one[1].values()), one[1])
        self.assertEqual(list(self.root.parent.rglob("reached-by-git")), [])

    def test_a_copy_is_read_as_the_seal_reads_a_tree(self):
        # _copied repeats execution._candidate_tree's rule for a tree whose repository is named outright: the
        # two give the same answer for every kind of entry, for the tree itself and for a copy of it.
        _, base, directory, _ = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        (tree / ".gitignore").write_text("ignored/\n*.log\n")
        (tree / "notes.txt").write_text("untracked\n")
        (tree / "run.log").write_text("ignored\n")
        (tree / "ignored").mkdir()
        (tree / "ignored/data.bin").write_bytes(b"\0" * 10)
        (tree / "link").symlink_to("core.py")
        (tree / "extra.py").unlink()  # a tracked file that is gone
        (tree / "core.py").chmod(0o755)
        (tree / "__pycache__").mkdir()
        (tree / "__pycache__/core.pyc").write_bytes(b"x")
        (tree / ".nanolize").mkdir()
        (tree / ".nanolize/state.json").write_text("{}")
        own = git_directory(tree)
        self.assertIsNotNone(own)
        sealed = execution._candidate_tree(tree)["files"]
        self.assertEqual(leaf_test_design._resources(tree, own), sealed)
        self.assertEqual({name: entry["kind"] for name, entry in sealed.items() if "/" not in name},
                         {".gitignore": "file", "core.py": "file", "extra.py": "missing", "link": "symlink", "notes.txt": "file"})
        copy = tree.parent / "copy"
        verification._copy_tree(tree, copy)
        self.assertEqual(leaf_test_design._resources(copy, own), sealed)
        self.assertIsNone(git_directory(copy))  # no repository lists a copy: only the tree's own, named outright
        (copy / "notes.txt").write_text("changed\n")
        (copy / "new.txt").write_text("new\n")
        self.assertEqual(leaf_test_design._changed(sealed, tree), [])
        after = leaf_test_design._resources(copy, own)
        self.assertEqual(sorted(name for name in set(sealed) | set(after) if sealed.get(name) != after.get(name)),
                         ["new.txt", "notes.txt"])
        (copy / "core.py").unlink()
        (copy / "core.py").mkdir()
        self.assertIsNone(leaf_test_design._resources(copy, own))  # a directory where a file was: no seal binds it


class BesideTests(Trial, unittest.TestCase):
    def test_a_file_that_passes_alone_and_fails_beside_another_is_judged_by_its_run_alone(self):
        # Two files that cannot run at once (a lock outside every tree): beside each other one of them fails
        # in its copy, runs again in the tree, alone, and passes there. Both are accepted, as with one worker.
        executor.beside_the_tree(self)  # the lock lies beside the trees, where a confined check finds nothing
        lock = str(self.root.parent / "lock")
        tests = {"test_first.py": LOCK % {"name": "first", "lock": lock},
                 "test_second.py": LOCK % {"name": "second", "lock": lock}}
        eight = self.tried(8, tests)
        self.assertEqual((eight[0], eight[1]), (["test_first.py", "test_second.py"], {}))
        one = self.tried(1, tests)
        self.assertEqual((one[0], one[1]), (eight[0], eight[1]))


class ReachTests(Trial, unittest.TestCase):
    def test_a_file_that_reaches_the_tree_from_its_copy_is_found_by_its_run_alone_in_the_tree(self):
        # The file finds the tree its copy was made from (the copy holds the tree's .git entry, which names
        # the repository that lists the tree) and writes there by the tree's full name. Its copy is as it was,
        # so the copy settles it, and the tree is left changed although no file ran in it. Then the files
        # that copies settled run alone in the tree, as every file did before, and the one is named.
        executor.beside_the_tree(self)  # a confined check sees nothing of the tree from its copy
        reaches = ("import extra\nimport pathlib\n\n\ndef test_reaches():\n    entry = pathlib.Path('.git')\n"
                   "    if entry.is_file():\n"
                   "        listed = pathlib.Path(entry.read_text().split('gitdir:', 1)[1].strip(), 'gitdir')\n"
                   "        (pathlib.Path(listed.read_text().strip()).parent / 'reached.txt').write_text('x')\n"
                   "    assert extra.export(5) == '10'\n")
        tests = {"test_clean.py": CLEAN, "test_reaches.py": reaches}
        eight = self.tried(8, tests)
        self.assertEqual(eight[0], ["test_clean.py"])
        self.assertEqual(sorted(eight[1]), ["test_reaches.py"])
        self.assertIn(leaf_test_design.LEAVES_FILES, eight[1]["test_reaches.py"])
        self.assertIn("reached.txt", eight[1]["test_reaches.py"][eight[1]["test_reaches.py"].index(leaf_test_design.LEAVES_FILES) + 1])
        self.assertFalse((self.tree / "reached.txt").exists())  # the trial gave its tree back
        one = self.tried(1, tests)
        self.assertEqual((one[0], sorted(one[1])), (eight[0], sorted(eight[1])))


class BatchTests(unittest.TestCase):
    """verification._run_checks for a batch that asks for other seeds, in a tree whose repository lies beside it."""

    def setUp(self):
        executor.beside_the_tree(self)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        source, self.job = self.base / "source", self.base / "job"
        source.mkdir()
        self.job.mkdir()
        (source / "data.txt").write_text("frozen\n")
        (source / "module.py").write_text("VALUE = 1\n")
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=source, check=True, capture_output=True)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source, check=True, capture_output=True, text=True).stdout.strip()
        self.root = leaf_test_design._private_repository(source, head, self.base / "tree")
        self.config = {"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "local", "workers": 3}}

    def batch(self, checks, **asked):
        with check_executor.active(self.config), patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)  # a first run's seed is nanolize's default, as in a job
            return {item["name"]: item for item in verification._run_checks(
                self.root, checks, {}, repeat_output=True, repeat_light=(3, 60), probe_copies=True, **asked)}

    def test_a_trials_batch_settles_in_copies_what_passes_repeats_and_leaves_its_copy_as_it_was(self):
        checks = [executor.passing("steady"), executor.ordered("ordered"),
                  executor.passing("leaves", "import pathlib; pathlib.Path('left.txt').write_text('x')"),
                  executor.passing("changes", "import pathlib; pathlib.Path('module.py').write_text('VALUE = 2\\n')"),
                  executor.passing("failing", "raise SystemExit(2)"),
                  executor.passing("printed", "print('same')", compare="output")]
        found = self.batch(checks, vary=True)
        self.assertEqual(list(found), ["steady", "ordered", "leaves", "changes", "failing", "printed"])  # in order
        self.assertEqual({name: (item["status"], item.get("ran_in"), item.get("parallel_safe")) for name, item in found.items()},
                         {"steady": ("passed", "copy", True), "ordered": ("passed", None, False),
                          "leaves": ("passed", None, False), "changes": ("passed", None, False),
                          "failing": ("failed", None, None), "printed": ("passed", "copy", True)})
        self.assertEqual((found["steady"]["stability"]["runs"], found["steady"]["stability"]["hash_seeds"]), (3, ["1", "2"]))
        self.assertEqual((found["ordered"]["stability"]["exit_stable"], found["ordered"]["stability"]["hash_seeds"]),
                         (False, ["1", "2"]))
        self.assertEqual(found["printed"]["stability"]["runs"], 3)
        # What a check left is in the tree, where the trial looks for it; what a copy held of it is gone with the copy.
        self.assertTrue((self.root / "left.txt").exists())
        self.assertEqual((self.root / "module.py").read_text(), "VALUE = 2\n")

    def places(self, checks, **asked):
        """batch() of a trial, with where each run was, in the order the runs began: (results, [(check, "tree" or the copy's name)])."""
        ran, run = [], verification._run_check

        def recording(root, check):
            ran.append((check["name"], "tree" if Path(root) == self.root else Path(root).name))
            return run(root, check)

        with patch.object(verification, "_run_check", recording):
            return self.batch(checks, vary=True, **asked), ran

    @contextlib.contextmanager
    def one_copy(self, again=None):
        """For a block: a trial's checks run in one private copy, one after another in the batch's order
        (what a second worker would do first is otherwise left to the threads). ``again(target)``: what
        making that copy a second time does once it is made (None: nothing more). Gives the names of the
        copies as they were made: the first of them is that copy."""
        made, copy_tree, in_copies = [], verification._copy_tree, verification._in_copies

        def copy(root, target):
            made.append(Path(target).name)
            copy_tree(root, target)
            if again is not None and made.count(made[0]) > 1 and Path(target).name == made[0]:
                again(Path(target))

        with patch.object(verification, "_copy_tree", copy), \
                patch.object(verification, "_in_copies", lambda root, checks, workers, **more: in_copies(root, checks, 1, **more)):
            yield made

    def test_a_copy_that_a_check_changed_is_made_anew_before_another_check_uses_it(self):
        # One copy for four checks: those after the one that changes the module read what it would have left.
        checks = [executor.passing("steady"),
                  executor.passing("changes", "import pathlib; pathlib.Path('module.py').write_text('VALUE = 2\\n')"),
                  executor.passing("reads", "import module, sys; sys.exit(0 if module.VALUE == 1 else 5)"),
                  executor.passing("reads-too", "import module, sys; sys.exit(0 if module.VALUE == 1 else 5)")]
        with self.one_copy() as made:
            found, ran = self.places(checks)
        self.assertEqual(made, [made[0]] * 2)  # made, and once more after the check that changed it; no copy after that:
        #                                        what did not settle is not asked in a copy again
        self.assertEqual({name: (item["status"], item.get("ran_in")) for name, item in found.items()},
                         {"steady": ("passed", "copy"), "changes": ("passed", None), "reads": ("passed", "copy"),
                          "reads-too": ("passed", "copy")})
        self.assertEqual([name for name, place in ran if place == made[0]],
                         ["steady"] * 3 + ["changes"] * 3 + ["reads"] * 3 + ["reads-too"] * 3)

    def test_a_copy_made_anew_is_measured_again_before_it_is_used(self):
        # The copy comes back from the tree with something it did not hold (the tree changed meanwhile, the
        # copy was cut short): it is not what its checks are compared with, and no further check runs in it.
        checks = [executor.passing("steady"),
                  executor.passing("changes", "import pathlib; pathlib.Path('module.py').write_text('VALUE = 2\\n')"),
                  executor.passing("late", "import pathlib, sys; sys.exit(3 if pathlib.Path('stray.txt').exists() else 0)")]
        with self.one_copy(again=lambda target: (target / "stray.txt").write_text("not the tree's\n")) as made:
            found, ran = self.places(checks)
        self.assertEqual(made.count(made[0]), 2)
        self.assertNotIn(("late", made[0]), ran)  # never in that copy
        self.assertEqual({name: (item["status"], item.get("ran_in")) for name, item in found.items()},
                         {"steady": ("passed", "copy"), "changes": ("passed", None), "late": ("passed", None)})

    def test_when_no_copy_is_left_the_checks_that_wait_run_in_the_tree(self):
        def no_room(target):
            raise OSError(28, "No space left on device")

        checks = [executor.passing("steady"),
                  executor.passing("changes", "import pathlib; pathlib.Path('module.py').write_text('VALUE = 2\\n')"),
                  executor.passing("reads", "import module, sys; sys.exit(0 if module.VALUE == 1 else 5)")]
        with self.one_copy(again=no_room):
            found = self.batch(checks, vary=True)
        # The last check did not run in a copy: it ran in the tree, after the one that changed the module
        # there, as with one worker.
        self.assertEqual({name: (item["status"], item["exit_code"], item.get("ran_in")) for name, item in found.items()},
                         {"steady": ("passed", 0, "copy"), "changes": ("passed", 0, None), "reads": ("failed", 5, None)})

    def test_a_directory_that_a_check_closed_does_not_cost_its_copy(self):
        # The check leaves a read-only directory with a file in it, which cannot be removed as it is. The copy
        # is opened up, removed and made anew, and goes on serving.
        # What is opened up is the copy and nothing else: the closed directory holds a link to a directory
        # outside it, whose rights are not the verifier's to change.
        outside = self.base / "outside"
        (outside / "inner").mkdir(parents=True)
        for directory in (outside / "inner", outside):
            os.chmod(directory, 0o500)
            self.addCleanup(os.chmod, directory, 0o700)
        closes = ("import os, pathlib\nclosed = pathlib.Path('closed')\n"
                  "if not closed.exists():\n    closed.mkdir()\n    (closed / 'note').write_text('x')\n"
                  f"    (closed / 'out').symlink_to({str(outside)!r})\n    os.chmod(closed, 0o500)\n")
        checks = [executor.passing("steady"), executor.passing("closes", closes), executor.passing("after")]
        with self.one_copy() as made:
            found = self.batch(checks, vary=True)
        self.addCleanup(lambda: os.chmod(self.root / "closed", 0o700))
        self.assertEqual(made, [made[0]] * 2)
        self.assertEqual({name: item.get("ran_in") for name, item in found.items()},
                         {"steady": "copy", "closes": None, "after": "copy"})
        self.assertEqual([stat.S_IMODE(directory.stat().st_mode) for directory in (outside, outside / "inner")], [0o500, 0o500])

    def test_opening_a_tree_up_follows_no_link(self):
        outside, tree = self.base / "elsewhere", self.base / "opened"
        (outside / "inner").mkdir(parents=True)
        (tree / "closed" / "deeper").mkdir(parents=True)
        (tree / "closed" / "out").symlink_to(outside)
        for directory in (outside / "inner", outside, tree / "closed" / "deeper", tree / "closed"):
            os.chmod(directory, 0o500)
            self.addCleanup(os.chmod, directory, 0o700)
        verification._open_up(tree)
        self.assertEqual([stat.S_IMODE(directory.stat().st_mode) for directory in (
            tree / "closed", tree / "closed" / "deeper", outside, outside / "inner")], [0o700, 0o700, 0o500, 0o500])

    def test_a_copy_that_cannot_be_made_anew_is_not_put_back_and_the_others_go_on(self):
        # Before: the spoiled copy went back into the queue, took the waiting checks one after another at no
        # cost while the good copies were busy, and sent nearly the whole batch to the tree (20.8 s where a
        # clean batch took 8.4 s).
        made, original = [], verification._copy_tree

        def copy(root, target):
            made.append(Path(target).name)
            if made.count(Path(target).name) > 1:
                raise OSError(28, "No space left on device")  # no copy can be made a second time
            return original(root, target)

        checks = [executor.passing("steady"),
                  executor.passing("spoils", "import pathlib; pathlib.Path('module.py').write_text('VALUE = 2\\n')"),
                  *(executor.passing("waits-%d" % number, "import time; time.sleep(0.3)") for number in range(8))]
        with patch.object(verification, "_copy_tree", copy):
            found, ran = self.places(checks)
        self.assertEqual(len(set(made)), 3)
        spoiled = next(place for name, place in ran if name == "spoils")
        self.assertEqual(made.count(spoiled), 2)  # it was tried, and could not be made again
        # No check began in that copy after the one that spoiled it, and every other check settled in a copy.
        after = ran[max(index for index, (name, place) in enumerate(ran) if (name, place) == ("spoils", spoiled)) + 1:]
        self.assertNotIn(spoiled, [place for _, place in after])
        self.assertEqual({name: item.get("ran_in") for name, item in found.items()},
                         {"steady": "copy", "spoils": None, **{"waits-%d" % number: "copy" for number in range(8)}})

    def test_files_that_settle_nothing_first_do_not_send_the_others_to_the_tree(self):
        # For a short while a batch gave its copies up once the first checks to end there, one a copy, had
        # settled nothing. A batch whose first files are heavy, fail or leave something then sent every
        # other file to the tree, however light and clean (24 files of which the first 8 are never light:
        # 38.1 s where it had taken 23.7 s), and nothing was saved where no file settles, since each was
        # run in a copy afterwards all the same. Every check has its run in a copy, whatever the first did.
        # The three that settle nothing are quick and the clean ones slow, so that all three have ended, one
        # in each copy, before the first clean file has: that is when the copies were given up.
        first = [executor.passing("leaves-%d" % number, "import pathlib; pathlib.Path('left-%d.txt').write_text('x')" % number)
                 for number in range(2)]
        first.append(executor.passing("fails", "raise SystemExit(2)"))
        clean = [executor.passing("clean-%d" % number, "import time; time.sleep(0.6)") for number in range(6)]
        found, ran = self.places(first + clean)
        self.assertEqual(list(found), [check["name"] for check in first + clean])  # in order
        self.assertEqual({name: (item["status"], item.get("ran_in")) for name, item in found.items()},
                         {"leaves-0": ("passed", None), "leaves-1": ("passed", None), "fails": ("failed", None),
                          **{check["name"]: ("passed", "copy") for check in clean}})
        # And no clean check ran in the tree at all: its three runs were in a copy.
        self.assertEqual({name for name, place in ran if place == "tree"}, {check["name"] for check in first})

    def test_a_copy_is_held_to_its_git_entry_and_to_the_frozen_inputs_too(self):
        # Neither is a file the comparison of the tree's files lists: Git lists nothing of the .git entry, and
        # this input lies where no seal binds a file. A check that rewrote either is not settled in its copy.
        (self.root / "__pycache__").mkdir()
        (self.root / "__pycache__/input.txt").write_text("frozen\n")
        entry = ("import pathlib\nentry = pathlib.Path('.git')\n"
                 "if entry.is_file():\n    entry.write_text(entry.read_text() + '\\n')\n")
        checks = [executor.passing("steady"), executor.passing("rewrites-entry", entry),
                  executor.passing("rewrites-input", "open('__pycache__/input.txt', 'a').write('more\\n')",
                                   inputs=["__pycache__/input.txt"])]
        inputs = verification._verification_inputs(self.root, checks)
        self.assertIn("__pycache__/input.txt", inputs["rewrites-input"])
        self.assertNotIn("__pycache__/input.txt", leaf_test_design._resources(self.root))
        with check_executor.active(self.config), patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            found = {item["name"]: item for item in verification._run_checks(
                self.root, checks, inputs, repeat_output=True, repeat_light=(3, 60), probe_copies=True, vary=True)}
        self.assertEqual({name: (item["status"], item.get("ran_in")) for name, item in found.items()},
                         {"steady": ("passed", "copy"), "rewrites-entry": ("passed", None), "rewrites-input": ("passed", None)})

    def test_a_check_that_is_light_alone_and_not_beside_others_is_the_trees_to_time(self):
        slow = executor.passing("slow", "import os, time; time.sleep(1.5 if 'nanolize-copies-' in os.getcwd() else 0)")
        with check_executor.active(self.config):
            found = {item["name"]: item for item in verification._run_checks(
                self.root, [slow, executor.passing("quick")], {}, repeat_output=True, repeat_light=(2, 1.0),
                probe_copies=True, vary=True)}
        # Not light in its copy: not settled there. Its run in the tree is its result, light and repeated.
        self.assertEqual((found["slow"].get("ran_in"), found["slow"]["stability"]["runs"]), (None, 2))
        self.assertLess(found["slow"]["duration_seconds"], 1.0)
        self.assertEqual((found["quick"]["ran_in"], found["quick"]["stability"]["runs"]), ("copy", 2))

    def test_one_worker_and_a_batch_that_is_no_trial_are_as_they_were(self):
        checks = [executor.passing("steady"), executor.passing("leaves", "import pathlib; pathlib.Path('left.txt').write_text('x')")]
        with patch.object(verification, "_tried_in_copies", wraps=verification._tried_in_copies) as tried:
            own = self.batch(checks)  # a baseline of a job's own checks: settled as before, under the one seed
            self.assertEqual(tried.call_count, 0)
            self.assertEqual((own["steady"]["status"], own["steady"].get("ran_in"), own["steady"]["stability"].get("hash_seeds")),
                             ("passed", "copy", None))
            self.config["check_executor"] = {"kind": "local"}
            with patch.object(verification, "_in_copies", wraps=verification._in_copies) as copies:
                alone = self.batch(checks, vary=True)
            self.assertEqual((tried.call_count, copies.call_count), (0, 0))  # one worker: no copy is made for a trial
        self.assertEqual([(item["status"], item.get("ran_in"), item.get("parallel_safe"), item["stability"]["hash_seeds"])
                          for item in alone.values()], [("passed", None, None, ["1", "2"])] * 2)

    def test_a_tree_that_no_repository_outside_it_lists_has_no_copies_for_a_trial(self):
        # A copy is listed by Git with the tree's repository named outright; where none is known from outside
        # the tree, nothing would be safe to ask of a copy after checks ran in it, and the tree runs every check.
        plain = self.base / "plain"
        plain.mkdir()
        (plain / "data.txt").write_text("frozen\n")
        self.config["root"] = str(plain)
        with check_executor.active(self.config), patch.dict(os.environ):
            os.environ.pop("PYTHONHASHSEED", None)
            found = verification._run_checks(plain, [executor.passing("a"), executor.passing("b")], {}, repeat_output=True,
                                             repeat_light=(3, 60), probe_copies=True, vary=True)
        self.assertEqual([(item["status"], item.get("ran_in"), item["parallel_safe"], item["stability"]["hash_seeds"])
                          for item in found], [("passed", None, True, ["1", "2"])] * 2)  # in the tree; probed for the mark, as before


if __name__ == "__main__":
    unittest.main()
