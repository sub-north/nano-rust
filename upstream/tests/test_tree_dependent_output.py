# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An output check whose output depends on the tree it runs in. The freeze of a job whose candidates
run in another tree asks: one more run in a private copy of the tree, a second look alone and in the
tree before anything is called tree dependence, then the result's mark, an issue and an event of the
job. A comparison leaves a difference that is all paths unverified where it would have called it a
regression. A capture by hand and a fixed job ask nothing, and nothing is normalised: the digests
are those of what the check printed."""

from __future__ import annotations

import functools
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor as executor
import test_execution as fixture
import test_next_acceptance as accepted
from nanolize import capability_verification as scoped
from nanolize import check_executor, execution, job_debug, verification, verification_bundle
from nanolize.assertion_feedback import TREE, TREE_AS_PRINTED, rerooted, without_tree
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze, invoke
from nanolize.repair_policy import (TREE_DEPENDENT, classify_verification_failures, differs_with_tree_alone,
                                    tree_dependent_checks, tree_dependent_streams, unstable_checks)

# Prints the same to standard output everywhere, and a warning that names its working directory.
WARNS = "import os, sys; print('ok'); sys.stderr.write('warning: reading ' + os.getcwd() + '/data.txt\\n')"
NAMED = "import os; print('first line'); print(os.path.basename(os.getcwd()))"  # differs with the place, by no path
SCENARIO = "import os\n\n\ndef scenario_where():\n    return os.getcwd()\n"
# A value and the tree's path on one stream: the stream differs with the tree, the value does not.
VALUE = "import app; print('default is', app.answer()); print('config read from ' + app.home())"
APP = "import os\n\n\ndef answer():\n    return 7\n\n\ndef home():\n    return os.getcwd()\n"


class MarkTests(unittest.TestCase):
    """What a baseline's batch marks when its candidates run in another tree
    (verification._run_checks with ``probe_copies`` and ``elsewhere``)."""

    def setUp(self):
        executor.beside_the_tree(self)  # two of these checks keep something beside the trees
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root, self.job = self.base / "tree", self.base / "job"
        self.root.mkdir()
        self.job.mkdir()
        (self.root / "data.txt").write_text("frozen\n")
        (self.root / "scenario_where.py").write_text(SCENARIO)
        self.checks = [
            executor.passing("warns", WARNS, compare="output"),
            executor.passing("steady", "print('same')", compare="output"),
            executor.passing("named", NAMED, compare="output"),
            executor.passing("random", "import uuid; print(uuid.uuid4())", compare="output"),
            executor.passing("exit-only", "import os; print(os.getcwd())"),  # compared by its exit: what it prints is not
            executor.passing("failing", "import os, sys; print(os.getcwd()); sys.exit(3)", compare="output"),
            verification._checks([{"name": "scenario", "argv": [sys.executable, "-B", "scenario_where.py"], "timeout": 30,
                                   "compare": "output", "scenario": True}])[0]]

    def baseline(self, workers, checks=None, elsewhere=None):
        """The results of a baseline's batch; unless said otherwise it asks as a job's freeze does, which
        knows the tree its candidate is compared in (``self.candidate``)."""
        setting = {"kind": "local", **({"workers": workers} if workers > 1 else {})}
        with check_executor.active({"job_dir": str(self.job), "root": str(self.root), "check_executor": setting}):
            return {item["name"]: item for item in verification._run_checks(
                self.root, self.checks if checks is None else checks, {}, repeat_output=True, probe_copies=True,
                elsewhere=str(self.candidate) if elsewhere is None else elsewhere)}

    @property
    def candidate(self):
        return self.root.parent / "worktree"

    def look(self):
        """What a mark says of a look made in a copy as long as the candidate's tree."""
        length = verification.path_length(self.candidate)
        return {"copy_path_length": length, "candidate_path_length": length, "as_long_as_the_candidates": True}

    def test_a_baseline_marks_the_output_checks_that_print_something_else_in_a_copy_of_the_tree(self):
        for workers in (1, 3):
            with self.subTest(workers=workers):
                found = self.baseline(workers)
                self.assertEqual({name: sorted(item.get("tree_dependent", {}).get("streams", [])) for name, item in found.items()},
                                 {"warns": ["stderr"], "steady": [], "named": ["stdout"], "random": [], "exit-only": [],
                                  "failing": [], "scenario": []})
                # Which stream and line, that the two lines differ only in what is masked, and that the whole
                # difference is a path.
                self.assertEqual(found["warns"]["tree_dependent"], {
                    "streams": ["stderr"], "paths_alone": True, "look": self.look(), "stream": "stderr", "line": 1,
                    "not_shown": True, "lines": ["warning: reading <path>", "warning: reading <path>"]})
                named = found["named"]["tree_dependent"]
                self.assertEqual((named["stream"], named["line"], "not_shown" in named, named["paths_alone"]),
                                 ("stdout", 2, False, False))
                self.assertIn("tree", named["lines"])
                # The scenario returned its tree's path, which its runner replaces: both runs show the same.
                self.assertEqual(found["scenario"]["status"], "passed")
                # An output that differs from run to run in one tree is unstable, and nothing is laid to the tree.
                self.assertIs(found["random"]["stability"]["output_stable"], False)
                # The digests are those of what the check printed in the tree: nothing was replaced.
                self.assertIn(str(self.root), found["warns"]["stderr"])
                self.assertEqual(tree_dependent_checks(list(found.values()), []), {"named", "warns"})
                self.assertFalse(any("tree_not_asked" in item for item in found.values()))
        self.assertNotIn("parallel_safe", self.baseline(1)["steady"])  # one worker: no check is marked for copies
        self.assertEqual((self.baseline(3)["steady"]["parallel_safe"], self.baseline(3)["warns"]["parallel_safe"]), (True, False))

    def test_only_a_baseline_whose_candidates_run_in_another_tree_asks(self):
        # A capture by hand and a fixed job compare in the tree the baseline ran in: the path is the same on
        # both sides. With one worker such a baseline makes no copy at all, as before the question existed.
        with patch.object(verification, "_copy_tree", wraps=verification._copy_tree) as copied:
            alone = self.baseline(1, elsewhere=False)
        self.assertEqual(copied.call_count, 0)
        self.assertFalse(any("tree_dependent" in item or "tree_not_asked" in item for item in alone.values()))
        # With several workers its checks run in copies as they did, for the parallel_safe mark alone: the
        # check that names its tree is not marked for it, and is run alone in the tree for every candidate.
        beside = self.baseline(3, elsewhere=False)
        self.assertFalse(any("tree_dependent" in item or "tree_not_asked" in item for item in beside.values()))
        self.assertEqual((beside["steady"]["parallel_safe"], beside["warns"]["parallel_safe"], beside["named"]["parallel_safe"]),
                         (True, False, False))
        self.assertEqual(beside["warns"]["stability"]["runs"], 2)  # and nothing ran once more in the tree

    def test_one_worker_makes_one_copy_and_runs_only_the_output_checks_that_passed_there_once(self):
        with patch.object(verification, "_copy_tree", wraps=verification._copy_tree) as copied, \
                patch.object(verification, "_in_copies", wraps=verification._in_copies) as copies, \
                patch.object(verification, "_run_check", wraps=verification._run_check) as run:
            self.baseline(1)
        self.assertEqual(copied.call_count, 1)
        (asked,) = copies.call_args_list
        # Not the one that failed, the unstable one, the one compared by its exit, or the scenario.
        self.assertEqual(([check["name"] for check in asked.args[1]], asked.args[2]), (["warns", "steady", "named"], 1))
        # The two whose copy printed something else ran once more in the tree, after the copy's run: three
        # runs there, where the steady one has its two.
        here = [call.args[1]["name"] for call in run.call_args_list if call.args[0] == self.root]
        self.assertEqual((here.count("warns"), here.count("named"), here.count("steady")), (3, 3, 2))
        self.assertEqual(here[-2:], ["warns", "named"])
        # Without such a check nothing is copied and nothing runs once more: a job with one worker pays for
        # this only where it has an output check to ask it of.
        with patch.object(verification, "_copy_tree", wraps=verification._copy_tree) as copied, \
                patch.object(verification, "_run_check", wraps=verification._run_check) as run:
            self.baseline(1, [check for check in self.checks if check["name"] in ("exit-only", "failing", "scenario", "random")])
        self.assertEqual(copied.call_count, 0)
        # Each once in the tree, and the passing output checks a second time there (their repeat), as before.
        self.assertEqual(sorted((call.args[1]["name"], call.args[0] == self.root) for call in run.call_args_list),
                         [("exit-only", True), ("failing", True), ("random", True), ("random", True),
                          ("scenario", True), ("scenario", True)])
        # A trial of designed files (a batch that asks for other seeds) asks nothing either.
        with check_executor.active({"job_dir": str(self.job), "root": str(self.root), "check_executor": {"kind": "local"}}), \
                patch.object(verification, "_in_copies", wraps=verification._in_copies) as copies:
            tried = verification._run_checks(self.root, self.checks[:2], {}, repeat_output=True, probe_copies=True, vary=True,
                                             elsewhere=True)
        self.assertEqual((copies.call_count, ["tree_dependent" in item for item in tried]), (0, [False, False]))

    def test_a_check_that_no_copy_could_run_was_not_asked_and_its_result_says_so(self):
        with patch.object(verification, "_copy_tree", side_effect=OSError(28, "No space left")):
            for workers in (1, 3):
                found = self.baseline(workers)
                self.assertFalse(any("tree_dependent" in item for item in found.values()))
                # Those the question is for, and no other: the passing, stable output checks that are no scenario.
                self.assertEqual(sorted(name for name, item in found.items() if item.get("tree_not_asked") is True),
                                 ["named", "steady", "warns"])
        # Another exit code in the copy is no word about what the check prints: no mark. The question had no
        # answer, and the result says that too (it said nothing, as if the check had printed the same there).
        there = executor.passing("there", "import os, sys; print(os.getcwd()); "
                                 f"sys.exit(0 if os.getcwd() == {str(self.root)!r} else 4)", compare="output")
        for workers in (1, 3):
            found = self.baseline(workers, [there, self.checks[1]])
            self.assertEqual({name: ("tree_dependent" in item, item.get("tree_not_asked")) for name, item in found.items()},
                             {"there": (False, True), "steady": (False, None)})
        # Nor are other cases there (the cases are compared before anything is said of the output).
        cases = {"status": "passed", "exit_code": 0, "case_status": {"a": "passed"}, "stdout_sha256": "a", "stderr_sha256": "b"}
        self.assertEqual(verification._differs_in_copy(there, cases, {**cases, "stdout_sha256": "c"}), ["stdout"])
        self.assertIsNone(verification._differs_in_copy(there, cases, {**cases, "stdout_sha256": "c", "case_status": {"a": "failed"}}))
        self.assertIsNone(verification._differs_in_copy(there, cases, None))

    def test_the_path_of_the_tree_is_taken_out_as_the_exact_string_it_is(self):
        # A tree under a directory with a space in its name, and a path that follows a letter (-I<tree>/include):
        # a pattern for "something that reads as an absolute path" ends at the space and does not begin after
        # a letter, so these were "more than a path" and regressed on every candidate. The tree's own path is
        # known, and is replaced as it stands.
        self.root = self.base / "My Runs" / "the tree"
        self.root.mkdir(parents=True)
        compiles = "import os, sys; sys.stderr.write('cc -O2 -I' + os.getcwd() + '/include -c x.c\\n')"
        checks = [executor.passing("warns", WARNS, compare="output"), executor.passing("compiles", compiles, compare="output"),
                  executor.passing("named", NAMED, compare="output")]
        for workers in (1, 3):
            found = self.baseline(workers, checks)
            self.assertEqual({name: (item["tree_dependent"]["streams"], item["tree_dependent"]["paths_alone"])
                              for name, item in found.items()},
                             {"warns": (["stderr"], True), "compiles": (["stderr"], True), "named": (["stdout"], False)})
        # What is taken out: the path as given and as resolved, and an object's address; nothing that only
        # reads as a path, and no other number.
        self.assertEqual(without_tree("-I/work/a tree/include at /work/a tree, not /work/b; <X at 0x7f3a2c1d9e50> 0x401000",
                                      "/work/a tree"),
                         "-I" + TREE + "/include at " + TREE + ", not /work/b; <X at 0x…> 0x401000")
        link = self.base / "link"
        link.symlink_to(self.root)
        self.assertEqual(without_tree("in %s and in %s" % (link, self.root), link), "in " + TREE + " and in " + TREE)
        self.assertEqual(without_tree("/usr/bin and /", "/"), "/usr/bin and /")
        # One spelling of a tree may hold the other: a link whose name begins the name it leads to, and a
        # directory behind a link whose resolved path ends with the path as given (/var/x, /private/var/x).
        # The longer is taken where both begin, and nothing that was put in is read again.
        longer = self.base / "link.real"
        longer.mkdir()
        (self.base / "short").symlink_to(longer)  # not a beginning of its target
        (self.base / "link.re").symlink_to(longer)  # "<base>/link.re" begins "<base>/link.real"
        self.assertEqual(without_tree("%s/a %s/b" % (longer, self.base / "link.re"), self.base / "link.re"),
                         TREE + "/a " + TREE + "/b")
        inner = Path(str(self.base / "private") + str(self.base)) / "var"
        (inner / "x").mkdir(parents=True)
        (self.base / "var").symlink_to(inner)
        given = self.base / "var" / "x"
        self.assertTrue(str(inner / "x").endswith(str(given)))
        self.assertEqual(without_tree("%s/a %s/b" % (inner / "x", given), given), TREE + "/a " + TREE + "/b")
        # What a comparison reads: the one tree where the other stood, spelling for spelling, and the
        # characters of the token as any others.
        self.assertEqual(rerooted("-I/b/wt/include at /b/wt, not /b/w; <X at 0x7f3a2c1d9e50> " + TREE, "/b/wt", "/a/the tree"),
                         "-I/a/the tree/include at /a/the tree, not /b/w; <X at 0x…> " + TREE)
        self.assertEqual(rerooted("%s/a %s/b" % (inner / "x", given), given, link),
                         "%s/a %s/b" % (self.root, link))
        self.assertEqual(without_tree("at /b/wt, printed " + TREE, "/b/wt"), "at " + TREE + ", printed " + TREE_AS_PRINTED)

    def test_a_look_alone_that_gave_no_answer_is_said(self):
        # Several workers: the first look differed beside the others, and the look alone has no copy (no room
        # by then), or ends otherwise there. Nothing settled why the first look differed: the result says that
        # the check was not asked, where it said nothing.
        made, original = [], verification._copy_tree

        def copy(root, target):
            made.append(target)
            if len(made) > 3:
                raise OSError(28, "No space left on device")
            return original(root, target)

        with patch.object(verification, "_copy_tree", copy):
            found = self.baseline(3, self.checks[:3])
        self.assertEqual(len(made), 4)  # three for the checks beside each other, one that could not be made
        self.assertEqual({name: (item.get("tree_not_asked"), "tree_dependent" in item) for name, item in found.items()},
                         {"warns": (True, False), "steady": (None, False), "named": (True, False)})
        counter = self.base / "runs"
        fails_later = ("import os, pathlib, sys\n"
                       f"runs = pathlib.Path({str(counter)!r})\n"
                       "count = int(runs.read_text()) if runs.exists() else 0\n"
                       "runs.write_text(str(count + 1))\nprint(os.getcwd())\nsys.exit(3 if count == 3 else 0)\n")
        found = self.baseline(3, [executor.passing("fails-alone", fails_later, compare="output"),
                                  executor.passing("steady", "print('same')", compare="output")])
        # Its fourth run is the look alone (the tree twice, the copy beside the other check, the copy alone).
        self.assertEqual((int(counter.read_text()), found["fails-alone"].get("tree_not_asked"), "tree_dependent" in found["fails-alone"]),
                         (4, True, False))
        # With one worker the one run in the copy is the look, and one that ends otherwise there says as little.
        counter.write_text("1")  # the tree twice, then the copy
        found = self.baseline(1, [executor.passing("fails-alone", fails_later, compare="output"),
                                  executor.passing("steady", "print('same')", compare="output")])
        self.assertEqual({name: (item.get("tree_not_asked"), "tree_dependent" in item) for name, item in found.items()},
                         {"fails-alone": (True, False), "steady": (None, False)})

    def test_an_output_laid_out_by_the_length_of_the_path_shows_in_a_copy_as_long_as_the_candidates_tree(self):
        # A copy lay at a path of any length (about 120 characters in a job); a candidate's worktree lies 9
        # characters short of the original's. A column padded to a least width between those two, or a list
        # that a pretty printer breaks at such a width: the original and its long copy printed alike but for
        # their paths, the mark said "paths alone", and every candidate regressed on spaces or a line break
        # that no author can change. The look is made in a copy whose path is as long as the candidate's.
        self.root = self.base / ("original-" + "tree" * 12)  # longer than the candidate's by more than a few
        self.root.mkdir()
        short, long = verification.path_length(self.candidate), verification.path_length(self.root)
        self.assertLess(short + 8, long)
        width = short + 4  # the candidate's path is shorter than it, the original's longer
        program = "import os, pprint, sys; "
        checks = [executor.passing("warns", WARNS, compare="output"),
                  executor.passing("padded", program + "sys.stderr.write('%%-%ds|ok\\n' %% os.getcwd())" % width, compare="output"),
                  executor.passing("listed", program + "pprint.pprint([os.getcwd(), 1], width=%d)" % (width + 7), compare="output"),
                  # No path at all, only what its length decides: every look is made at the candidate's
                  # length, the first one beside the other checks too, or this check would never be asked twice.
                  executor.passing("sized", program + "print('wide' if len(os.getcwd()) > %d else 'narrow')" % width, compare="output")]
        for workers in (1, 3):
            found = self.baseline(workers, checks)
            self.assertEqual({name: (item["tree_dependent"]["paths_alone"], item["tree_dependent"]["look"])
                              for name, item in found.items()},
                             {"warns": (True, self.look()), "padded": (False, self.look()), "listed": (False, self.look()),
                              "sized": (False, self.look())})
        # A caller that does not say where a candidate is compared: the look is made in a copy of any length,
        # which shows nothing of a layout by length, so no mark says "paths alone".
        found = self.baseline(1, checks, elsewhere=True)
        self.assertEqual({name: item["tree_dependent"]["paths_alone"] for name, item in found.items() if "tree_dependent" in item},
                         {"warns": False, "padded": False, "listed": False})
        look = found["warns"]["tree_dependent"]["look"]
        self.assertEqual((look["candidate_path_length"], look["copy_path_length"] > width, look["as_long_as_the_candidates"]),
                         (None, True, False))
        # Nor where no copy of that length can be made: the directory the copies lie in has a longer path.
        found = self.baseline(3, checks[:1], elsewhere="/w")
        look = found["warns"]["tree_dependent"]["look"]
        self.assertEqual((found["warns"]["tree_dependent"]["paths_alone"], look["candidate_path_length"],
                          look["copy_path_length"] > 2, look["as_long_as_the_candidates"]), (False, 2, True, False))

    def test_a_place_for_a_copy_has_a_path_of_exactly_the_length_asked_for(self):
        base = os.path.realpath(tempfile.gettempdir())
        self.assertIsNone(verification._copy_place(len(base) + 2))  # no room for a directory of its own and a name
        self.assertIsNone(verification._copy_place(3))
        for more, word in ((4, ""), (9, ""), (19, "nl-copy-"), (40, "nanolize-copy-"), (700, "nanolize-copy-")):
            top, tree = verification._copy_place(len(base) + more)
            self.addCleanup(shutil.rmtree, top, True)
            # What a killed process leaves behind says what it is, where the length leaves room to say it.
            self.assertTrue(top.name.startswith(word) and len(top.name) - len(word) >= (8 if word else 1), top.name)
            self.assertEqual((len(str(tree)), tree.is_dir(), list(tree.iterdir()), os.path.realpath(tree)),
                             (len(base) + more, True, [], str(tree)))
            # In a directory of its own that no other account enters, directly where the copies lie.
            self.assertEqual((top.parent, stat.S_IMODE(top.stat().st_mode), top in [tree, *tree.parents]),
                             (Path(base), 0o700, True))
            self.assertTrue(all(len(part) <= 255 for part in tree.parts))
        # Each copy of a batch has such a place of its own, and they go with the batch.
        places = {}
        checks = [executor.passing("one", "print('x')", compare="output"), executor.passing("two", "print('x')", compare="output")]
        wanted = len(base) + 30
        verification._in_copies(self.root, checks, 2, places=places, length=wanted)
        self.assertEqual((sorted(len(place) for place in places.values()), len(set(places.values())),
                          [place for place in places.values() if os.path.exists(place) or os.path.exists(Path(place).parent)]),
                         ([wanted, wanted], 2, []))
        # The temporary directory may lie behind a link. A place is made by the path a process there reads,
        # and so is the length of a copy told that was made as any other.
        real = self.base / ("temporary-" + "x" * 30)
        real.mkdir()
        (self.base / "tmp").symlink_to(real)
        with patch.object(tempfile, "tempdir", str(self.base / "tmp")):
            top, tree = verification._copy_place(len(str(real)) + 12)
            self.addCleanup(shutil.rmtree, top, True)
            self.assertEqual((len(str(tree)), top.parent), (len(str(real)) + 12, real))
            found = self.baseline(1, [executor.passing("warns", WARNS, compare="output")], elsewhere=True)
        self.assertEqual(found["warns"]["tree_dependent"]["look"],  # <temporary>/nanolize-copies-<8 characters>/<32>
                         {"copy_path_length": len(str(real)) + 1 + 24 + 1 + 32, "candidate_path_length": None,
                          "as_long_as_the_candidates": False})

    def test_a_check_is_not_marked_for_what_ran_beside_it(self):
        # Three output checks that share something of the machine (here a file beside the trees; in a job a
        # port for checks that keep the network, a cache of the account): whichever finds it taken prints
        # another line. One after another, in the tree, each prints the same twice. Beside each other in
        # their copies two of them find it taken. Before: those two were marked as depending on the tree,
        # the baseline had the issue, and the event told the owner to look for a path.
        lock = self.base / "taken"
        shared = ("import pathlib, time\n"
                  f"lock = pathlib.Path({str(lock)!r})\n"
                  "try:\n    lock.mkdir()\nexcept FileExistsError:\n    print('the default place is taken, using another')\n"
                  "else:\n    time.sleep(1.5)\n    lock.rmdir()\n    print('using the default place')\n")
        checks = [executor.passing("shares-%d" % number, shared, compare="output") for number in range(3)]
        with patch.object(verification, "_in_copies", wraps=verification._in_copies) as copies:
            found = self.baseline(3, checks)
        self.assertFalse(any("tree_dependent" in item or "tree_not_asked" in item for item in found.values()), found)
        self.assertTrue(all(item["stability"]["output_stable"] for item in found.values()))
        # Two of them did print something else beside the others, which costs them the parallel_safe mark as
        # it always did; those two were asked once more, one at a time in one copy, and printed the tree's output.
        disturbed = sorted(name for name, item in found.items() if not item["parallel_safe"])
        self.assertEqual(len(disturbed), 2, found)
        self.assertEqual([(sorted(check["name"] for check in call.args[1]), call.args[2]) for call in copies.call_args_list],
                         [(sorted(found), 3), (disturbed, 1)])
        self.assertEqual(unstable_checks(list(found.values()), []), (set(), set()))

    def test_an_output_that_follows_the_moment_is_unstable_and_not_laid_to_the_tree(self):
        # An output that holds the time is the same in two runs that follow each other at once and another
        # one later, when the copy runs. Here a counter beside the trees stands for the clock: the first two
        # runs print "early", every later one "late". Before: marked as depending on the tree.
        counter = self.base / "runs"
        later = ("import pathlib\n"
                 f"runs = pathlib.Path({str(counter)!r})\n"
                 "count = int(runs.read_text()) if runs.exists() else 0\n"
                 "runs.write_text(str(count + 1))\nprint('early' if count < 2 else 'late')\n")
        for workers, runs in ((1, 4), (3, 5)):
            with self.subTest(workers=workers):
                counter.unlink(missing_ok=True)
                found = self.baseline(workers, [executor.passing("clock", later, compare="output"),
                                                executor.passing("steady", "print('same')", compare="output")])
                clock = found["clock"]
                self.assertNotIn("tree_dependent", clock)
                # Its run in the tree after the copy's no longer printed what the first printed: that run is on
                # its record, and the baseline finds the check unstable.
                self.assertEqual((clock["stability"]["runs"], clock["stability"]["exit_stable"], clock["stability"]["output_stable"],
                                  [repeat.get("differs") for repeat in clock["stability"]["repeats"]]),
                                 (3, True, False, [None, ["stdout"]]))
                self.assertEqual(unstable_checks(list(found.values()), []), ({"clock"}, set()))
                # The tree twice, the copy (with three workers once beside the other check and once alone), the tree again.
                self.assertEqual(int(counter.read_text()), runs)
                self.assertEqual(tree_dependent_streams(list(found.values()), []), {})


class ComparisonTests(unittest.TestCase):
    CHECK = {"name": "warns", "compare": "output"}
    ORIGINAL = {"status": "passed", "exit_code": 0, "stdout_sha256": "a" * 64, "stderr_sha256": "b" * 64}

    def compared(self, check=None, placed=("warns",), **changed):
        return verification.compare_result(check or self.CHECK, self.ORIGINAL, {**self.ORIGINAL, **changed}, placed=set(placed))

    def test_an_output_that_differs_is_unverified_for_such_a_check_and_a_regression_for_any_other(self):
        self.assertEqual(self.compared(stderr_sha256="c" * 64), ("unverified", "tree_dependent_output"))
        self.assertEqual(self.compared(stdout_sha256="c" * 64), ("unverified", "tree_dependent_output"))
        self.assertEqual(self.compared(placed=(), stderr_sha256="c" * 64), ("regressed", None))  # a baseline without the mark
        self.assertEqual(TREE_DEPENDENT, "tree_dependent_output")

    def test_a_stream_the_original_printed_the_same_in_both_trees_is_still_compared(self):
        # The baseline's mark names the streams that differed in the copy. A warning on standard error that
        # names the tree does not excuse a candidate whose standard output changed.
        marked = {"name": "warns", **self.ORIGINAL, "tree_dependent": {"streams": ["stderr"]}}
        placed = tree_dependent_streams([marked], [{"code": "tree_dependent_output", "checks": ["warns"]}])
        self.assertEqual(placed, {"warns": frozenset({"stderr"})})

        def compared(**changed):
            return verification.compare_result(self.CHECK, self.ORIGINAL, {**self.ORIGINAL, **changed}, placed=placed)

        self.assertEqual(compared(stderr_sha256="c" * 64), ("unverified", "tree_dependent_output"))
        self.assertEqual(compared(stdout_sha256="c" * 64), ("regressed", None))
        self.assertEqual(compared(stdout_sha256="c" * 64, stderr_sha256="c" * 64), ("regressed", None))
        self.assertEqual(compared(), ("passed", None))
        self.assertTrue(differs_with_tree_alone({"stderr"}, self.ORIGINAL, {**self.ORIGINAL, "stderr_sha256": "c" * 64}))
        self.assertFalse(differs_with_tree_alone({"stderr"}, self.ORIGINAL, self.ORIGINAL))  # nothing differs
        # A record that kept the issue alone, and no stream with it, does not say which: either may differ.
        issue_only = tree_dependent_streams([{"name": "warns", **self.ORIGINAL}], [{"code": "tree_dependent_output", "checks": ["warns"]}])
        self.assertEqual(issue_only, {"warns": frozenset()})
        self.assertEqual(verification.compare_result(self.CHECK, self.ORIGINAL, {**self.ORIGINAL, "stdout_sha256": "c" * 64},
                                                     placed=issue_only), ("unverified", "tree_dependent_output"))

    def test_within_such_a_stream_each_side_is_read_without_its_own_tree(self):
        # The check prints a value and its tree on one stream. First: any change of that stream was set aside,
        # and a candidate that printed another value was delivered with the general gap. Then: the two texts
        # were compared with everything that reads as an absolute path masked, which hid a change inside any
        # other path and missed the tree's own where it follows a letter or holds a space. Now each side is
        # read without the tree it ran in, as the exact string.
        def run(text, **more):
            return {"status": "passed", "exit_code": 0, "stdout": text, "stdout_sha256": verification.hashlib.sha256(
                text.encode()).hexdigest(), "stderr": "", "stderr_sha256": "e" * 64, "output_truncated": False, **more}

        printed = ("default is 7\nconfig read from %(tree)s/conf.ini\ncc -I%(tree)s/include -o /var/cache/app/x.o\n"
                   "<Reader object at 0x%(address)s>\n")
        trees = ("/jobs/a b/original", "/jobs/a b/worktree")
        original = run(printed % {"tree": trees[0], "address": "7f3a2c1d9e50"},
                       tree_dependent={"streams": ["stdout"], "paths_alone": True})
        placed = {"warns": frozenset({"stdout"})}

        def compared(current, previous=original, trees=trees):
            return verification.compare_result(self.CHECK, previous, current, placed=placed, trees=trees)

        def candidate(**changed):
            return run((changed.pop("text", printed)) % {"tree": trees[1], "address": "7f11aa0c4410", **changed})

        self.assertEqual(compared(candidate()), ("unverified", "tree_dependent_output"))  # its own tree and an address
        for text in (printed.replace("default is 7", "default is 8"),                        # a value beside the path
                     printed.replace("conf.ini", "other.ini"),                               # another file of the tree
                     printed.replace("/var/cache/app", "/etc/other"),                        # another path outside it
                     printed.replace("cc -I", "cc -O2 -I"),
                     "default is 7\n"):                                                      # lines less
            self.assertEqual(compared(candidate(text=text)), ("regressed", None), text)
        # A candidate that prints the original's tree where its own belongs reads as the original (no author
        # knows that path); beside another difference it has regressed like any other.
        self.assertEqual(compared(run(printed % {"tree": trees[0], "address": "1" * 12})), ("unverified", "tree_dependent_output"))
        self.assertEqual(compared(run(printed.replace("default is 7", "default is 8") % {"tree": trees[0], "address": "1" * 12})),
                         ("regressed", None))
        # No word stands for a tree. While each side's tree was replaced by one token, a candidate that
        # printed the token where the original printed its tree read as the original, and so did one
        # that printed its tree where the original printed those characters; an author was shown the
        # token in the two lines of a difference, so printing it was the way there.
        self.assertEqual(compared(candidate(text=printed.replace("config read from %(tree)s", "config read from " + TREE))),
                         ("regressed", None))
        literal = "config read from %(tree)s; " + TREE + " has 3 nodes\n"
        named = run(literal % {"tree": trees[0]}, tree_dependent={"streams": ["stdout"], "paths_alone": True})
        self.assertEqual(compared(run(literal % {"tree": trees[1]}), named), ("unverified", "tree_dependent_output"))
        self.assertEqual(compared(run(literal.replace(TREE, "%(tree)s") % {"tree": trees[1]}), named), ("regressed", None))
        self.assertEqual(compared(run(original["stdout"])), ("passed", None))  # byte for byte, whatever the trees
        # Where the original's own two outputs differ by more than their tree (its mark says so), nothing a
        # candidate prints in that stream can be held against it: the stream decides, as before.
        beyond = {**original, "tree_dependent": {"streams": ["stdout"], "paths_alone": False}}
        self.assertEqual(compared(candidate(text=printed.replace("default is 7", "default is 8")), beyond),
                         ("unverified", "tree_dependent_output"))
        # And so it does where the two texts cannot be read so: the trees are not known, an output was cut,
        # a record holds digests alone (a portable bundle), the record has no mark.
        wrong = candidate(text=printed.replace("default is 7", "default is 8"))
        self.assertEqual(compared(wrong, trees=None), ("unverified", "tree_dependent_output"))
        self.assertEqual(compared({**wrong, "output_truncated": True}), ("unverified", "tree_dependent_output"))
        digests = {key: value for key, value in wrong.items() if key not in ("stdout", "stderr")}
        self.assertEqual(compared(digests), ("unverified", "tree_dependent_output"))
        self.assertEqual(compared(wrong, {key: value for key, value in original.items() if key != "tree_dependent"}),
                         ("unverified", "tree_dependent_output"))
        # Nor does a mark that does not say it: the first marks said which streams and no more.
        self.assertEqual(compared(wrong, {**original, "tree_dependent": {"streams": ["stdout"]}}),
                         ("unverified", "tree_dependent_output"))
        # The classification follows the comparison: the wrong value is a failed check to repair, the tree is none.
        plan = {"selection": {"kept": ["core"]}, "manifest": {"checks": [{**self.CHECK, "capabilities": ["core"],
                                                                          "argv": [sys.executable, "-c", "pass"]}]}}

        def decided(current, status, reason=None, kept=True, before=original):
            texts = {} if kept else {"stdout": None}
            report = {"status": "checks_passed", "checks": [{
                "name": "warns", "scope": "retained", "status": status, **({"reason": reason} if reason else {}),
                "trees": list(trees), "baseline": {**before, **texts}, "current": {**current, **texts}}]}
            found = classify_verification_failures(plan, report, assertions=True)
            return ([item["failure_kind"] for item in found["failed_checks"]], [item["reason"] for item in found["not_criteria"]],
                    [item.get("output_difference") for item in found["failed_checks"]])

        self.assertEqual(decided(candidate(), "unverified", TREE_DEPENDENT)[:2], ([], [TREE_DEPENDENT]))
        kinds, aside, told = decided(wrong, "regressed")
        self.assertEqual((kinds, aside), (["output_mismatch"], []))
        # What the repair is told is the first line that still differs with the trees taken out: the value.
        # The line with the tree's path is none, and no line shown holds the original worktree's path.
        self.assertEqual(told, [{"stream": "stdout", "line": 1, "lines": ["default is 7", "default is 8"]}])
        kinds, aside, told = decided(candidate(text=printed.replace("cc -I", "cc -O2 -I")), "regressed")
        self.assertEqual((kinds, told[0]["line"]), (["output_mismatch"], 3))
        self.assertTrue(all(TREE + "/include" in line and trees[0] not in line and trees[1] not in line for line in told[0]["lines"]),
                        told)
        # A candidate that printed the characters of the token where its tree belongs: the line shown says
        # so, and the two lines never read alike.
        kinds, aside, told = decided(candidate(text=printed.replace("config read from %(tree)s", "config read from " + TREE)),
                                     "regressed")
        self.assertEqual((kinds, told[0]["line"], told[0]["lines"]),
                         (["output_mismatch"], 2, ["config read from " + TREE_AS_PRINTED + "/conf.ini",
                                                   "config read from " + TREE + "/conf.ini"]))
        # Also for a record that no longer holds what was printed: what the comparison read and called a
        # regression stands.
        self.assertEqual(decided(wrong, "regressed", kept=False)[:2], (["output_mismatch"], []))
        self.assertEqual(decided(candidate(), "unverified", TREE_DEPENDENT, kept=False)[:2], ([], [TREE_DEPENDENT]))
        # A check whose own outputs differ by more: set aside whatever it prints there, and nothing is told of
        # that stream. Where it has regressed for the other stream, the line shown is that stream's.
        self.assertEqual(decided(wrong, "unverified", TREE_DEPENDENT, before=beyond)[:2], ([], [TREE_DEPENDENT]))
        kinds, aside, told = decided({**wrong, "stderr": "warning: slow\n", "stderr_sha256": "f" * 64}, "regressed", before=beyond)
        self.assertEqual((kinds, aside, told[0]["stream"], told[0]["line"]), (["output_mismatch"], [], "stderr", 1))
        self.assertIn("warning: slow", told[0]["lines"])
        self.assertNotIn("default is", str(told))

    def test_a_comparison_reads_by_the_mark_only_in_a_tree_as_long_as_the_one_the_look_was_made_for(self):
        # The look that found "nothing but the path differs" ran in a copy whose path was that long. In a
        # tree of another length (a fork of the job, the scope baseline's tree) an output laid out by the
        # path's length was never shown, so the verifiers give the comparison no trees there, and the
        # stream decides.
        trees = ("/jobs/1/original-worktree", "/jobs/1/worktree")
        marked = lambda **look: {"tree_dependent": {"streams": ["stdout"], "paths_alone": True, **({"look": look} if look else {})}}
        fits = marked(copy_path_length=len(trees[1]), candidate_path_length=len(trees[1]))
        self.assertEqual(verification.trees_for(fits, trees), trees)
        self.assertIsNone(verification.trees_for(fits, (trees[0], "/forks/of-job-1/worktree")))
        # Nor for a mark that says the outputs differ by more: nothing is read by the trees there, and the
        # record of such a comparison does not say it was.
        self.assertIsNone(verification.trees_for({"tree_dependent": {**fits["tree_dependent"], "paths_alone": False}}, trees))
        self.assertIsNone(verification.trees_for(marked(copy_path_length=118, candidate_path_length=None), trees))
        self.assertIsNone(verification.trees_for(marked(), trees))  # a mark that does not say how the look was made
        self.assertIsNone(verification.trees_for({}, trees))
        self.assertIsNone(verification.trees_for(fits, None))

    def test_the_exit_code_and_the_cases_are_compared_as_any_checks(self):
        self.assertEqual(self.compared(status="failed", exit_code=1, stderr_sha256="c" * 64), ("regressed", None))
        self.assertEqual(self.compared(exit_code=2), ("regressed", None))
        original = {**self.ORIGINAL, "case_status": {"a": "passed", "b": "passed"}}
        lost = verification.compare_result(self.CHECK, original, {**original, "case_status": {"a": "passed", "b": "failed"},
                                                                    "stderr_sha256": "c" * 64}, placed={"warns"})
        self.assertEqual(lost, ("regressed", "baseline_cases_failed"))

    def test_an_output_that_is_the_originals_has_passed(self):
        self.assertEqual(self.compared(), ("passed", None))

    def test_an_unstable_or_flaky_original_keeps_its_own_reason_and_a_scenario_is_never_set_aside_for_its_tree(self):
        changed = {**self.ORIGINAL, "stderr_sha256": "c" * 64}
        self.assertEqual(verification.compare_result(self.CHECK, self.ORIGINAL, changed, {"warns"}, set(), {"warns"}),
                         ("unverified", "unstable_baseline_output"))
        self.assertEqual(verification.compare_result(self.CHECK, self.ORIGINAL, changed, set(), {"warns"}, {"warns"}),
                         ("unverified", "flaky_baseline_check"))
        self.assertEqual(self.compared({**self.CHECK, "scenario": True}, stdout_sha256="c" * 64), ("regressed", None))

    def test_a_record_that_dropped_the_mark_keeps_the_fact_and_the_streams_by_the_baselines_issue(self):
        # A portable bundle keeps a result's digests and the issues with their checks and streams. Before:
        # the issue named the checks alone, either stream counted as the tree's, and a bundle passed a
        # change of standard output that the job's own comparison called a regression.
        results = [{"name": "warns", **self.ORIGINAL}, {"name": "steady", **self.ORIGINAL}]
        self.assertEqual(tree_dependent_checks(results, []), set())
        issues = [{"code": "tree_dependent_output", "checks": ["warns"], "streams": {"warns": ["stderr"]}},
                  {"code": "unstable_baseline_output", "checks": ["steady"]}]
        self.assertEqual(tree_dependent_checks(results, issues), {"warns"})
        self.assertEqual(tree_dependent_streams(results, issues), {"warns": frozenset({"stderr"})})
        self.assertEqual(tree_dependent_checks([{**results[0], "tree_dependent": {"streams": ["stderr"]}}, results[1]], []), {"warns"})
        placed = tree_dependent_streams(results, issues)
        self.assertEqual(verification.compare_result(self.CHECK, self.ORIGINAL, {**self.ORIGINAL, "stdout_sha256": "c" * 64},
                                                     placed=placed), ("regressed", None))
        self.assertEqual(verification.compare_result(self.CHECK, self.ORIGINAL, {**self.ORIGINAL, "stderr_sha256": "c" * 64},
                                                     placed=placed), ("unverified", "tree_dependent_output"))
        # What a bundle keeps of an issue: its code, its checks and the streams, by name.
        from nanolize.verification_bundle import _issues
        kept, = _issues([{"code": "tree_dependent_output", "detail": "a sentence", "checks": ["warns"],
                          "streams": {"warns": ["stderr"]}}])
        self.assertEqual((kept["checks"], kept["streams"]), (["warns"], {"warns": ["stderr"]}))
        self.assertEqual(tree_dependent_streams(results, [kept]), {"warns": frozenset({"stderr"})})


class OneCheckout(unittest.TestCase):
    """A repository with one commit, and beside it a second worktree of it for a candidate elsewhere."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "checkout"
        self.root.mkdir()
        (self.root / "app.py").write_text(APP)
        self.commit()
        self.checks = [{"name": "value", "compare": "output", "argv": [sys.executable, "-B", "-c", VALUE]},
                       {"name": "steady", "compare": "output", "argv": [sys.executable, "-B", "-c", "import app; print('ok')"]}]

    def commit(self):
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def other(self):
        other = self.base / "other"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(other)], cwd=self.root, check=True, capture_output=True)
        return other

    @staticmethod
    def off_by_one(tree):
        """An edit that changes the value the check prints beside the path."""
        (tree / "app.py").write_text(APP.replace("return 7", "return 8"))

    @staticmethod
    def moved(tree):
        """An edit that changes nothing but the path the check prints: a program that reads its
        configuration from another place."""
        (tree / "app.py").write_text(APP.replace("os.getcwd()", "'/srv/elsewhere'"))


class StandAloneTests(OneCheckout):
    """capture_baseline and verify_repository by hand."""

    def asked(self, output):
        """A baseline of the checkout captured as a job's freeze captures one: its candidates run elsewhere."""
        asking = functools.partial(verification.observe_baseline, elsewhere=str(self.base / "other"))
        with patch.object(verification, "observe_baseline", asking):
            return verification.capture_baseline(self.root, self.checks, output=output, allow_execution=True)

    def verified(self, tree, baseline):
        report = verification.verify_repository(tree, baseline, allow_execution=True)
        return (report["status"], {item["name"]: (item["status"], item.get("reason")) for item in report["checks"]},
                [issue["code"] for issue in report["issues"]])

    def test_a_capture_by_hand_asks_nothing_and_is_ready_as_before(self):
        # The stand-alone flow captures a checkout, edits it in place and verifies it there: the path is the
        # same on both sides. Before (for a short while): the capture copied the whole checkout, reported
        # tree_dependent_output and was "unverified" where it had been "ready", so `baseline` exited 1.
        with patch.object(verification, "_copy_tree", wraps=verification._copy_tree) as copied:
            captured = verification.capture_baseline(self.root, self.checks, output=self.base / "baseline.json", allow_execution=True)
        self.assertEqual((copied.call_count, captured["issues"], captured["verification_status"]), (0, [], "ready"))
        self.assertFalse(any("tree_dependent" in check or "tree_not_asked" in check for check in captured["checks"]))
        self.assertEqual(self.verified(self.root, self.base / "baseline.json"),
                         ("checks_passed", {"value": ("passed", None), "steady": ("passed", None)}, []))
        self.off_by_one(self.root)
        self.assertEqual(self.verified(self.root, self.base / "baseline.json")[:2],
                         ("regressed", {"value": ("regressed", None), "steady": ("passed", None)}))

    def test_a_mark_counts_for_nothing_in_the_baselines_own_tree(self):
        captured = self.asked(self.base / "asked.json")
        issue, = captured["issues"]
        self.assertEqual((issue["code"], issue["checks"], issue["streams"], captured["verification_status"]),
                         ("tree_dependent_output", ["value"], {"value": ["stdout"]}, "unverified"))
        for word in ("copy of the tree", "another tree", "unverified"):
            self.assertIn(word, issue["detail"])
        # In the tree the baseline was captured in, the baseline's issue is no issue of the comparison, an
        # unchanged program passes, and an edit in place that changes the value beside the path has regressed.
        self.assertEqual(self.verified(self.root, self.base / "asked.json"),
                         ("checks_passed", {"value": ("passed", None), "steady": ("passed", None)}, []))
        self.off_by_one(self.root)
        self.assertEqual(self.verified(self.root, self.base / "asked.json"),
                         ("regressed", {"value": ("regressed", None), "steady": ("passed", None)}, []))
        # So has one that makes the program print another path: here the path is the same on both sides, so
        # another one is the program's doing.
        self.moved(self.root)
        self.assertEqual(self.verified(self.root, self.base / "asked.json"),
                         ("regressed", {"value": ("regressed", None), "steady": ("passed", None)}, []))

    def test_in_another_tree_the_path_is_unverified_and_the_value_beside_it_regresses(self):
        self.asked(self.base / "asked.json")
        other = self.other()
        # The same program at another path: unverified, with the reason, where it was a regression before.
        self.assertEqual(self.verified(other, self.base / "asked.json"),
                         ("unverified", {"value": ("unverified", "tree_dependent_output"), "steady": ("passed", None)},
                          ["tree_dependent_output"]))
        # Another value on the line beside the path: the candidate's, a regression.
        self.off_by_one(other)
        self.assertEqual(self.verified(other, self.base / "asked.json")[1],
                         {"value": ("regressed", None), "steady": ("passed", None)})
        # A path that is not the tree's is the program's doing here too: what is taken out is each side's
        # own tree, and "/srv/elsewhere" is neither. (While everything that reads as a path was masked, this
        # was unverified.)
        self.moved(other)
        self.assertEqual(self.verified(other, self.base / "asked.json")[1],
                         {"value": ("regressed", None), "steady": ("passed", None)})
        # In a tree whose path has another length than the look was made for, nothing was shown of how the
        # program lays its lines out there: the stream decides, also for the value beside the path.
        longer = self.base / "another-worktree"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(longer)], cwd=self.root, check=True, capture_output=True)
        self.off_by_one(longer)
        self.assertEqual(self.verified(longer, self.base / "asked.json")[1],
                         {"value": ("unverified", "tree_dependent_output"), "steady": ("passed", None)})

    def test_a_baseline_made_before_the_mark_compares_as_it_did(self):
        captured = verification.capture_baseline(self.root, self.checks, output=self.base / "old.json", allow_execution=True)
        self.assertEqual((captured["issues"], captured["verification_status"]), ([], "ready"))
        self.assertEqual(self.verified(self.other(), self.base / "old.json")[1],
                         {"value": ("regressed", None), "steady": ("passed", None)})


class ScopedStandAloneTests(OneCheckout):
    """capture_capability_baseline and verify_capability_scope by hand (`scope-baseline`, `scope-verify`)."""

    def setUp(self):
        super().setUp()
        (self.root / "tests").mkdir()
        (self.root / "tests/test_app.py").write_text("from app import answer\nassert answer() in (7, 8)\n")
        self.commit()
        output = {"compare": "output", "capabilities": ["core"]}
        self.manifest = {
            "schema_version": 1, "name": "A small application", "goal": "Keep the answer",
            "capabilities": [{"id": "app", "label": "Application", "parent": None, "required": True},
                             {"id": "core", "label": "Answer", "parent": "app", "required": True, "paths": ["app.py"]}],
            "checks": [{"name": "value", "argv": [sys.executable, "-B", "-c", VALUE], **output},
                       {"name": "tested", "inputs": ["tests/test_app.py"], **output, "argv": [
                           sys.executable, "-B", "-c", "import runpy; runpy.run_path('tests/test_app.py', run_name='__main__')"]}]}
        self.plan = plan_capabilities(self.root, self.manifest)

    def verified(self, tree, baseline):
        report = scoped.verify_capability_scope(tree, baseline["baseline_path"], allow_execution=True)
        return (report["status"], {item["name"]: (item["status"], item.get("reason")) for item in report["checks"]},
                report["not_criteria"], sorted(issue["code"] for issue in report["issues"]))

    def test_a_capture_by_hand_asks_nothing_and_an_edit_in_place_regresses_as_before(self):
        # README's flow: scope-baseline, edit the checkout in place, scope-verify. Before (for a short while):
        # the capture copied the checkout and was "unverified", and the verification passed an edit that
        # made the value beside the path off by one (checks_passed, exit 0, where main says regressed).
        with patch.object(verification, "_copy_tree", wraps=verification._copy_tree) as copied:
            baseline = scoped.capture_capability_baseline(self.root, self.plan, output=self.base / "scoped.json",
                                                          allow_execution=True)
        self.assertEqual((copied.call_count, baseline["issues"], baseline["verification_status"]), (0, [], "ready"))
        self.assertEqual(self.verified(self.root, baseline),
                         ("checks_passed", {"value": ("passed", None), "tested": ("passed", None)}, [], []))
        self.off_by_one(self.root)
        self.assertEqual(self.verified(self.root, baseline)[:3],
                         ("regressed", {"value": ("regressed", None), "tested": ("passed", None)}, []))

    def test_a_mark_counts_for_nothing_in_the_baselines_own_tree_and_elsewhere_only_for_the_path(self):
        baseline = scoped.capture_capability_baseline(self.root, self.plan, output=self.base / "asked.json",
                                                      allow_execution=True, _elsewhere=str(self.base / "other"))
        self.assertEqual([(issue["code"], issue["checks"], issue["streams"]) for issue in baseline["issues"]],
                         [("tree_dependent_output", ["value"], {"value": ["stdout"]})])
        # Elsewhere, an unchanged program: unverified for the path, a criterion by its exit status.
        other = self.other()
        self.assertEqual(self.verified(other, baseline),
                         ("checks_passed", {"value": ("unverified", "tree_dependent_output"), "tested": ("passed", None)},
                          [{"name": "value", "reason": "tree_dependent_output"}], ["tree_dependent_output"]))
        # Elsewhere, the value beside the path changed: a regression, and a repair is asked.
        self.off_by_one(other)
        report = scoped.verify_capability_scope(other, baseline["baseline_path"], allow_execution=True)
        self.assertEqual((report["status"], next(item["status"] for item in report["checks"] if item["name"] == "value")),
                         ("regressed", "regressed"))
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(([item["failure_kind"] for item in decision["failed_checks"]], decision["not_criteria"]),
                         (["output_mismatch"], []))
        # In the baseline's own tree the mark and the issue count for nothing: unchanged passes as any check
        # (no criterion set aside, no issue of the comparison), and the same edit in place regresses.
        self.assertEqual(self.verified(self.root, baseline),
                         ("checks_passed", {"value": ("passed", None), "tested": ("passed", None)}, [], []))
        self.off_by_one(self.root)
        self.assertEqual(self.verified(self.root, baseline),
                         ("regressed", {"value": ("regressed", None), "tested": ("passed", None)}, [], []))
        # And so does one that changes nothing but the path the program prints: in this tree that is no
        # difference of place.
        self.moved(self.root)
        self.assertEqual(self.verified(self.root, baseline),
                         ("regressed", {"value": ("regressed", None), "tested": ("passed", None)}, [], []))


class BundleTests(OneCheckout):
    """A portable bundle of a baseline that a job captured, verified at another path (`verify-bundle`)."""

    WARNS = ("import app, os, sys; print('default is', app.answer()); "
             "sys.stderr.write('warning: reading ' + os.getcwd() + ' with fallback %d\\n' % app.fallback())")
    FALLBACK = "\n\ndef fallback():\n    return 5\n"

    def candidate(self, body):
        """A plain copy of the checkout at a third path with ``body`` as its app.py, committed there."""
        third = self.base / "third"
        if third.exists():
            shutil.rmtree(third)
        shutil.copytree(self.root, third, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        (third / "app.py").write_text(body)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "candidate"]):
            subprocess.run(["git", *argv], cwd=third, check=True, capture_output=True)
        return third

    def captured(self, compared_in=True):
        """The baseline of a job's capture (``_elsewhere``) for a check that prints a value on standard
        output and, on standard error, its tree and a second value."""
        (self.root / "app.py").write_text(APP + self.FALLBACK)
        self.commit()
        output = {"compare": "output", "capabilities": ["core"]}
        manifest = {
            "schema_version": 1, "name": "A small application", "goal": "Keep the answer",
            "capabilities": [{"id": "app", "label": "Application", "parent": None, "required": True},
                             {"id": "core", "label": "Answer", "parent": "app", "required": True, "paths": ["app.py"]}],
            "checks": [{"name": "warns", "argv": [sys.executable, "-B", "-c", self.WARNS], **output},
                       {"name": "steady", "argv": [sys.executable, "-B", "-c", "import app; print('ok')"], **output}]}
        captured = scoped.capture_capability_baseline(self.root, plan_capabilities(self.root, manifest),
                                                      output=self.base / "scoped.json", allow_execution=True,
                                                      _elsewhere=compared_in)
        self.assertEqual([(issue["code"], issue["streams"]) for issue in captured["issues"]],
                         [("tree_dependent_output", {"warns": ["stderr"]})])
        return captured

    def test_a_verifier_that_says_its_baseline_was_made_elsewhere_gives_no_tree_to_read_it_with(self):
        # The root in the record a bundle's verifier hands on is the candidate's own. Whatever such a record
        # holds of what the original printed cannot be read without the original's tree, which nobody knows
        # there: no pair of trees is given, and the stream decides. (Here the record does hold the text, the
        # root is the original's and the look was made for a tree as long as this one: with a pair the value
        # beside the path would be a regression.)
        captured = self.captured(str(self.root))
        (self.root / "app.py").write_text(APP + self.FALLBACK.replace("5", "6"))
        report = scoped.verify_capability_scope(self.root, captured["baseline_path"], allow_execution=True, _elsewhere=True)
        self.assertEqual({item["name"]: (item["status"], item.get("reason"), "trees" in item) for item in report["checks"]},
                         {"warns": ("unverified", "tree_dependent_output", False), "steady": ("passed", None, False)})

    def test_a_bundles_baseline_is_read_as_one_made_elsewhere(self):
        # The verifier of a bundle hands the comparison a baseline whose root is the candidate's own: where
        # the original ran is not in a bundle. While "the same root" was read as "the baseline's own tree",
        # no mark of a bundle counted, and an unchanged candidate regressed on every check that names its
        # tree, at any path, as before the baseline asked at all.
        self.captured()
        exported = verification_bundle.export_verification_bundle(self.root, self.base / "scoped.json", self.base / "bundle.json")
        bundle = json.loads((self.base / "bundle.json").read_text())
        self.assertEqual([(issue["code"], issue["streams"]) for issue in bundle["baseline"]["issues"]],
                         [("tree_dependent_output", {"warns": ["stderr"]})])

        def verified(body):
            report = verification_bundle.verify_verification_bundle(
                self.candidate(body), self.base / "bundle.json", exported["bundle_sha256"], allow_execution=True)
            return report["status"], {item["name"]: (item["status"], item.get("reason")) for item in report["checks"]}

        self.assertEqual(verified(APP + self.FALLBACK),
                         ("checks_passed", {"warns": ("unverified", "tree_dependent_output"), "steady": ("passed", None)}))
        # A change on the stream the original printed the same in both trees is the candidate's.
        self.assertEqual(verified(APP.replace("return 7", "return 8") + self.FALLBACK),
                         ("regressed", {"warns": ("regressed", None), "steady": ("passed", None)}))
        # So is another exit status.
        self.assertEqual(verified(APP + "\n\ndef fallback():\n    raise SystemExit(4)\n")[1]["warns"], ("regressed", None))
        # A bundle holds digests and no output: within the stream that names the tree nothing can be read
        # without the tree, so a value beside the path there stays unverified (the stream decides).
        self.assertEqual(verified(APP + self.FALLBACK.replace("5", "6")),
                         ("checks_passed", {"warns": ("unverified", "tree_dependent_output"), "steady": ("passed", None)}))


class JobTests(accepted.NextJob, unittest.TestCase):
    """A controller job whose manifest holds an output check that names its tree."""

    def placed(self):
        self.manifest["checks"].append({
            "name": "placed-contract", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import core, os, sys; print(core.read({}, 'x', 7)); "
                                                  "sys.stderr.write('warning: reading ' + os.getcwd() + '\\n')"]})

    def same_stream(self):
        """A check that prints a value and its tree on one stream."""
        self.manifest["checks"].append({
            "name": "placed-contract", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import core, os; print('default is', core.read({}, 'x', 7)); "
                                                  "print('config read from ' + os.getcwd())"]})

    def said(self, config, code):
        return [event["message"] for event in execution._read(Path(config["job_dir"]) / "public.json")["events"]
                if event.get("codes") == [code]]

    def test_a_wrong_value_on_the_stream_that_names_the_tree_is_a_regression_and_is_repaired(self):
        # Before: the whole stream was set aside. A candidate that printed "default is 8" where the original
        # prints "default is 7" was behavior-accepted and delivered with the general gap, without a word
        # about that line.
        self.same_stream()
        _, config = self.job()
        (event,) = self.said(config, "tree_dependent_output")
        # The event says the rule: the original's tree where the candidate printed its own, in the streams that
        # differed, and nothing else.
        for words in ("1 output check prints something else in a copy of the original's tree",
                      "Its output is read with the path of the original's tree where it printed the path of its own",
                      "what still differs in the streams that differed in the copy is a regression"):
            self.assertIn(words, event)
        self.assertNotIn("cannot be read so", event)  # this check's whole difference is its tree's path
        good = self.save(config, fixture.GOOD)
        report = self.compare(config)
        check = next(item for item in report["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check["reason"], check["criterion"], report["status"]),
                         ("unverified", "tree_dependent_output", "exit_status", "checks_passed"))
        self.assertTrue(good)
        self.save(config, "def read(config, key, default):\n    return config.get(key, 8 if default == 7 else default)\n")
        report = self.compare(config)
        by_name = {item["name"]: item for item in report["checks"]}
        self.assertEqual((by_name["core-contract"]["status"], by_name["placed-contract"]["status"],
                          by_name["placed-contract"].get("reason"), report["status"]), ("passed", "regressed", None, "regressed"))
        decision = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
        self.assertEqual(([(item["id"], item["failure_kind"]) for item in decision["failed_checks"]], decision["not_criteria"],
                          decision["repairable"]), ([("check-2", "output_mismatch")], [], True))
        # What the repair is told: the line with the value, found with each side's tree taken out. The line
        # after it, which names the tree, is none, and nothing an author is given holds a tree's path.
        self.assertEqual(decision["failed_checks"][0]["output_difference"],
                         {"stream": "stdout", "line": 1, "lines": ["default is 7", "default is 8"]})
        trees = by_name["placed-contract"]["trees"]
        self.assertEqual([Path(tree).name for tree in trees], ["original-worktree", "worktree"])
        self.assertFalse([tree for tree in trees if tree in json.dumps(decision)])
        # Only the record of a check that was read with them holds the two trees: every other comparison's
        # record is what it was.
        self.assertNotIn("trees", by_name["core-contract"])
        # The look was made in a copy whose path is as long as this job's candidate worktree's.
        baseline = execution._read(Path(config["job_dir"]) / "baseline-result.json")
        length = verification.path_length(Path(config["job_dir"]) / "worktree")
        self.assertEqual([check["tree_dependent"]["look"] for check in baseline["checks"] if "tree_dependent" in check],
                         [{"copy_path_length": length, "candidate_path_length": length, "as_long_as_the_candidates": True}])

    def test_a_candidate_that_prints_the_token_where_its_tree_belongs_has_regressed(self):
        # The check asks the program for the place it reads from, which the original answers with its tree.
        # While each side's tree was replaced by the token "<tree>", a candidate that answered with those
        # characters read as the original: unverified, no repair, delivered with the general gap.
        self.manifest["checks"].append({
            "name": "placed-contract", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import core, os, sys; print(core.read({}, 'x', 7)); "
                     "sys.stderr.write('warning: reading ' + core.read({}, 'where', os.getcwd()) + '/data.txt\\n')"]})
        _, config = self.job()
        self.save(config, "def read(config, key, default):\n    return '" + TREE + "' if key == 'where' else config.get(key, default)\n")
        report = self.compare(config)
        check = next(item for item in report["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check.get("reason"), report["status"]), ("regressed", None, "regressed"))
        decision = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
        self.assertEqual([(item["id"], item["failure_kind"], item["output_difference"]) for item in decision["failed_checks"]],
                         [("check-2", "output_mismatch", {"stream": "stderr", "line": 1, "lines": [
                             "warning: reading " + TREE_AS_PRINTED + "/data.txt", "warning: reading " + TREE + "/data.txt"]})])
        # The fixture's own candidate, which answers with its tree, is unverified as before.
        self.save(config, fixture.GOOD)
        check = next(item for item in self.compare(config)["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check.get("reason")), ("unverified", "tree_dependent_output"))

    def test_an_output_laid_out_by_the_length_of_the_path_is_judged_by_how_it_ends(self):
        # A job's candidate worktree lies 9 characters short of its original's. One check pads its tree's
        # path to a width between the two, the other prints a list that a pretty printer breaks at such a
        # width. The copy the baseline asked in lay at a longer path than both, so it printed as the original
        # did but for the path: "paths alone", and the fixture's correct candidate regressed on five spaces
        # and on a line break, three repairs that no author can win. The copy is as long as the candidate's
        # worktree now, the layout shows there, and the stream decides.
        length = verification.path_length(self.state / "jobs" / ("0" * 32) / "worktree")
        program = "import os, pprint, sys; "
        self.manifest["checks"] += [
            {"name": "padded", "compare": "output", "capabilities": ["core"],
             "argv": [sys.executable, "-B", "-c", program + "sys.stderr.write('%%-%ds|ok\\n' %% os.getcwd())" % (length + 5)]},
            {"name": "listed", "compare": "output", "capabilities": ["core"],
             "argv": [sys.executable, "-B", "-c", program + "pprint.pprint([os.getcwd(), 1], width=%d)" % (length + 7 + 5)]}]
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        self.assertEqual((verification.path_length(job_dir / "worktree"), verification.path_length(job_dir / "original-worktree")),
                         (length, length + 9))
        baseline = execution._read(job_dir / "baseline-result.json")
        look = {"copy_path_length": length, "candidate_path_length": length, "as_long_as_the_candidates": True}
        self.assertEqual({check["name"]: (check["tree_dependent"]["paths_alone"], check["tree_dependent"]["look"])
                          for check in baseline["checks"] if "tree_dependent" in check},
                         {"padded": (False, look), "listed": (False, look)})
        (event,) = self.said(config, "tree_dependent_output")
        self.assertIn("2 of them cannot be read so: in a copy whose path is as long as a candidate's the original's own "
                      "output differed by more than that path", event)
        self.assertNotIn("could not be looked at", event)  # the look was made: these outputs do differ by more
        self.save(config, fixture.GOOD)
        report = self.compare(config)
        by_name = {item["name"]: item for item in report["checks"]}
        self.assertEqual({name: (by_name[name]["status"], by_name[name].get("reason")) for name in ("padded", "listed")},
                         {"padded": ("unverified", "tree_dependent_output"), "listed": ("unverified", "tree_dependent_output")})
        # What the candidate printed is what the copy showed: other white space, and one line where there were two.
        original = {check["name"]: check for check in baseline["checks"]}
        self.assertEqual((original["padded"]["stderr"].count(" "), by_name["padded"]["current"]["stderr"].count(" "),
                          original["listed"]["stdout"].count("\n"), by_name["listed"]["current"]["stdout"].count("\n")),
                         (0, 5, 2, 1))
        decision = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
        self.assertEqual((decision["failed_checks"], sorted(item["reason"] for item in decision["not_criteria"]), report["status"]),
                         ([], [TREE_DEPENDENT, TREE_DEPENDENT], "checks_passed"))

    def test_where_no_copy_as_long_as_the_candidates_tree_can_be_made_the_event_says_so_and_what_helps(self):
        # The copy must lie where the job makes its copies, at a path as long as the candidate's worktree. A
        # temporary directory with a longer path than that (a scheduler's, a session's, a per-user one) leaves
        # no room: no look can show how the output is laid out in a candidate's tree, every such check of the
        # job is judged by its stream, and a changed value beside the path passes without a repair. The
        # event counted these with the checks whose outputs really differ by more, and nothing told the
        # owner that it was the place of the job's directories, which can be changed.
        self.same_stream()
        long = self.base / ("temporary-" + "t" * 120)
        long.mkdir()
        with patch.object(tempfile, "tempdir", str(long)):
            _, config = self.job()
        length = verification.path_length(Path(config["job_dir"]) / "worktree")
        self.assertLess(length, len(str(long)))
        baseline = execution._read(Path(config["job_dir"]) / "baseline-result.json")
        (mark,) = [check["tree_dependent"] for check in baseline["checks"] if "tree_dependent" in check]
        self.assertEqual((mark["paths_alone"], mark["look"]["candidate_path_length"], mark["look"]["as_long_as_the_candidates"],
                          mark["look"]["copy_path_length"] > len(str(long))), (False, length, False, True))
        (event,) = self.said(config, "tree_dependent_output")
        self.assertIn("1 could not be looked at so: no copy could be made whose path is as long as the candidate's tree's "
                      "(%d characters), because the directory in which the job makes its copies has a path as long "
                      "already. A shorter temporary directory, or a job directory with a longer path, lets the job "
                      "compare it." % length, event)
        self.assertNotIn("of them cannot be read so", event)  # nothing says that this output differs by more
        self.assertIn("this check is judged by exit status and cases alone", event)
        self.assertNotIn(str(long), event)
        # What that costs, in this job: the wrong value beside the path is not held against the candidate.
        self.save(config, "def read(config, key, default):\n    return config.get(key, 8 if default == 7 else default)\n")
        check = next(item for item in self.compare(config)["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check.get("reason"), "trees" in check), ("unverified", "tree_dependent_output", False))

    def test_a_check_that_differs_by_more_than_its_trees_path_is_judged_by_how_it_ends(self):
        # The check prints a value and the base name of its tree on one stream: the original's own two
        # outputs (in its tree, in a copy) differ by more than the path of the tree, so no candidate can
        # print what the original printed. While the two outputs were compared with their paths masked,
        # every candidate regressed on such a check and the job spent its repairs on it, as it did before
        # the baseline asked at all. Now the stream decides, and the event counts the check.
        self.manifest["checks"].append({
            "name": "placed-contract", "compare": "output", "capabilities": ["core"],
            "argv": [sys.executable, "-B", "-c", "import core, os; print('default is', core.read({}, 'x', 7)); "
                                                  "print('project: ' + os.path.basename(os.getcwd()))"]})
        _, config = self.job()
        (event,) = self.said(config, "tree_dependent_output")
        self.assertIn("1 of them cannot be read so", event)
        self.assertIn("this check is judged by exit status and cases alone and no repair is asked for what it prints there", event)
        baseline = execution._read(Path(config["job_dir"]) / "baseline-result.json")
        self.assertEqual([(check["tree_dependent"]["paths_alone"], check["tree_dependent"]["look"]["as_long_as_the_candidates"])
                          for check in baseline["checks"] if "tree_dependent" in check], [(False, True)])
        for body in (fixture.GOOD, "def read(config, key, default):\n    return config.get(key, 8 if default == 7 else default)\n"):
            self.save(config, body)
            report = self.compare(config)
            by_name = {item["name"]: item for item in report["checks"]}
            self.assertEqual((by_name["placed-contract"]["status"], by_name["placed-contract"].get("reason"),
                              by_name["placed-contract"]["criterion"]), ("unverified", "tree_dependent_output", "exit_status"))
            self.assertNotIn("trees", by_name["placed-contract"])  # the stream decided: nothing was read by the trees
            decision = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
            self.assertEqual(([item["id"] for item in decision["failed_checks"] if item["id"] == "check-2"],
                              [item["reason"] for item in decision["not_criteria"]]), ([], [TREE_DEPENDENT]))
        # No other check prints that value: the second candidate is not caught here, and the gap is what a
        # delivery reports.
        self.assertEqual((by_name["core-contract"]["status"], report["status"]), ("passed", "checks_passed"))
        # A candidate that ends otherwise has regressed on the check, as on any.
        self.save(config, "def read(config, key, default):\n    raise SystemExit(3)\n")
        by_name = {item["name"]: item for item in self.compare(config)["checks"]}
        self.assertEqual((by_name["placed-contract"]["status"], by_name["placed-contract"].get("reason")), ("regressed", None))

    def test_in_a_fork_the_stream_decides(self):
        # A fork holds a copy of the baseline in which every path of the job is the fork's own, in what the
        # original printed too: the paths there are as long as the fork's, the lines are laid out as the
        # job's original laid them out, and the look was made for a tree as long as the job's candidate
        # worktree. Nothing was shown of a tree as long as the fork's, so its comparison reads nothing by
        # the mark: the check is unverified whatever it prints on that stream, and never regressed for it.
        self.same_stream()
        _, config = self.job()
        self.save(config, fixture.GOOD)
        fork = execution._read(Path(job_debug.fork(config["job_dir"], self.base / "fork")["fork"]) / "config.json")
        self.assertNotEqual(verification.path_length(Path(fork["job_dir"]) / "worktree"),
                            verification.path_length(Path(config["job_dir"]) / "worktree"))

        def placed():
            check = next(item for item in self.compare(fork)["checks"] if item["name"] == "placed-contract")
            return check["status"], check.get("reason"), "trees" in check

        self.assertEqual(placed(), ("unverified", "tree_dependent_output", False))
        self.save(fork, "def read(config, key, default):\n    return config.get(key, 8 if default == 7 else default)\n")
        self.assertEqual(placed(), ("unverified", "tree_dependent_output", False))
        # Another exit status is a regression there as anywhere.
        self.save(fork, "def read(config, key, default):\n    raise SystemExit(3)\n")
        self.assertEqual(placed()[:2], ("regressed", None))

    def test_an_event_says_which_checks_could_not_be_asked(self):
        # No private copy of the tree could be made (no room, a file the account cannot read). Before: no
        # mark, no issue and no word, and the owner read silence as "no check names its tree".
        self.placed()
        with patch.object(verification, "_copy_tree", side_effect=OSError(28, "No space left on device")):
            _, config = self.job()
        (event,) = self.said(config, "tree_dependence_not_asked")
        self.assertTrue(event.startswith("2 output checks were not asked whether what they print depends on the tree: "
                                         "no run in a private copy of the original's tree gave an answer"), event)
        self.assertNotIn("placed-contract", event)
        baseline = execution._read(Path(config["job_dir"]) / "baseline-result.json")
        self.assertEqual(([check.get("tree_not_asked") for check in baseline["checks"]], self.said(config, "tree_dependent_output")),
                         ([True, True], []))
        self.assertEqual([issue["code"] for issue in baseline["issues"]], [])  # nothing is claimed of the original

    def test_an_unusable_baseline_is_said_once_by_the_capture_that_ran_its_checks_before_the_seal(self):
        # Extra's leaf has no valid test under strict validation: the baseline is no usable oracle.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core; print('ok')"]
        self.manifest["checks"][0]["inputs"] = []
        policy = {"strict": True, "design": False, "repetitions": 2, "budget_seconds": 300}
        _, config = self.job(freeze=False, check_validation=policy)
        for name in ("create_workspace", "capture_baseline"):
            self.assertNotEqual(invoke(config, name)["outcome"], "blocked", name)
        self.assertEqual(len(self.said(config, "baseline_unusable")), 1)
        # A second capture before the seal finds the saved baseline still holding and runs no check: what was
        # said when the checks ran is not said again.
        again = invoke(config, "capture_baseline")
        self.assertEqual((again["reused"], again["usable"], len(self.said(config, "baseline_unusable"))), (True, False, 1))
        for name in ("design_leaf_tests", "seal_contract"):
            self.assertNotEqual(invoke(config, name)["outcome"], "blocked", name)
        # After the seal a capture that runs its checks again says nothing either: the seal's event has said
        # what the contract was sealed on.
        forced = invoke(config, "capture_baseline", {"force": True})
        self.assertEqual((forced["reused"], forced["usable"]), (False, False))
        self.assertEqual((len(self.said(config, "baseline_unusable")), len(self.said(config, "contract_sealed"))), (1, 1))

    def test_the_capture_says_it_in_an_event_and_no_candidate_regresses_or_is_repaired_for_it(self):
        self.placed()
        _, config = self.job()
        job_dir = Path(config["job_dir"])
        # When the capture ends: how many, never which (the baseline's record names them).
        (event,) = self.said(config, "tree_dependent_output")
        self.assertTrue(event.startswith("1 output check prints something else in a copy of the original's tree"), event)
        self.assertNotIn("placed-contract", event)
        baseline = execution._read(job_dir / "baseline-result.json")
        issue = next(issue for issue in baseline["issues"] if issue["code"] == "tree_dependent_output")
        self.assertEqual(issue["checks"], ["placed-contract"])
        self.assertEqual(baseline["verification_status"], "unverified")
        marked = next(check for check in baseline["checks"] if check["name"] == "placed-contract")["tree_dependent"]
        self.assertEqual((marked["streams"], marked["not_shown"], marked["paths_alone"]), (["stderr"], True, True))
        # The other output check is a stable oracle, so the baseline is still a usable one, and the seal says nothing more.
        self.assertEqual(self.said(config, "baseline_unusable"), [])
        self.assertEqual(freeze.baseline_problems(config, baseline), [])
        # A good candidate, in its own worktree: the check is unverified by its output and a criterion by its
        # exit status; nothing regressed, and nothing is a repair's to do.
        candidate = self.save(config, fixture.GOOD)
        self.select(config, candidate)
        report = self.compare(config)
        check = next(item for item in report["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check["reason"], check["criterion"]), ("unverified", "tree_dependent_output", "exit_status"))
        self.assertNotEqual(check["baseline"]["stderr_sha256"], check["current"]["stderr_sha256"])  # nothing was normalised
        self.assertEqual(report["not_criteria"], [{"name": "placed-contract", "reason": "tree_dependent_output"}])
        self.assertEqual(report["status"], "checks_passed")
        decision = classify_verification_failures(report["plan"], report, errors=True, assertions=True)
        self.assertEqual((decision["repairable"], decision["failed_checks"], decision["unverified_checks"],
                          [item["reason"] for item in decision["not_criteria"]]), (False, [], [], ["tree_dependent_output"]))
        # The delivery reports it: the original baseline is not ready for this check, by its alias and why.
        self.journal_op(config, "check_installation", "installation", accepted.INSTALLED)
        delivery = invoke(config, "evaluate_acceptance", {"profile": "delivery"})
        self.assertIn("original_coverage_incomplete", delivery["gaps"])
        detail = delivery["details"]["original_coverage_incomplete"]
        self.assertEqual((detail["baseline_checks"], detail["closable"]), ({"tree_dependent_output": ["check-2"]}, False))
        self.assertEqual(invoke(config, "deliver", {"reason": "Nothing more can be closed", "require": "best_reachable"})["outcome"],
                         "completed_with_gaps")

    def test_a_candidate_that_breaks_such_a_check_has_regressed(self):
        self.placed()
        _, config = self.job()
        self.save(config, "def read(config, key, default):\n    raise KeyError(key)\n")
        report = self.compare(config)
        check = next(item for item in report["checks"] if item["name"] == "placed-contract")
        self.assertEqual((check["status"], check.get("reason"), report["status"]), ("regressed", None, "regressed"))
        decision = classify_verification_failures(report["plan"], report)
        self.assertIn("check-2", [item["id"] for item in decision["failed_checks"]])

    def test_a_candidate_whose_standard_output_changed_is_not_excused_by_the_warning_that_names_the_tree(self):
        # The check prints a value to standard output, the same in every tree, and its warning to standard
        # error. This candidate passes the other check and prints another value: a regression of this one,
        # which a repair is asked for, where setting the whole output aside would have hidden it.
        self.placed()
        _, config = self.job()
        self.save(config, "def read(config, key, default):\n    return config.get(key, 8 if default == 7 else default)\n")
        report = self.compare(config)
        by_name = {item["name"]: item for item in report["checks"]}
        self.assertEqual(by_name["core-contract"]["status"], "passed")
        self.assertEqual((by_name["placed-contract"]["status"], by_name["placed-contract"].get("reason")), ("regressed", None))
        self.assertNotEqual(by_name["placed-contract"]["baseline"]["stdout_sha256"], by_name["placed-contract"]["current"]["stdout_sha256"])
        decision = classify_verification_failures(report["plan"], report)
        self.assertEqual(([(item["id"], item["failure_kind"]) for item in decision["failed_checks"]], decision["not_criteria"],
                          decision["repairable"]), ([("check-2", "output_mismatch")], [], True))

    def test_a_baseline_whose_only_output_check_names_its_tree_is_no_usable_oracle_and_says_why_at_once(self):
        # The one output check of the fixture itself: then no output comparison is left that a candidate could
        # pass, which the capture says when it ends and the seal says again, each naming the kinds.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core, os, sys; sys.stderr.write(os.getcwd())"]
        self.manifest["checks"][0]["inputs"] = []
        _, config = self.job()
        kinds = ("1 problem, named in this step's result: no_stable_output_comparison for 1 check; "
                 "issues of the baseline: tree_dependent_output for 1 check")
        (captured,) = self.said(config, "baseline_unusable")
        self.assertEqual(captured, "The original baseline as it was captured is no usable oracle (" + kinds + "). The job goes "
                         "on: unless a later capture is usable, the contract is sealed on this one and the job can at most "
                         "deliver with gaps.")
        (sealed,) = self.said(config, "contract_sealed")
        self.assertTrue(sealed.endswith(" The original baseline is no usable oracle (" + kinds + ")."), sealed)
        codes = [event["codes"][0] for event in execution._read(Path(config["job_dir"]) / "public.json")["events"]
                 if event.get("codes") and event["codes"][0] in ("tree_dependent_output", "baseline_unusable", "contract_sealed")]
        self.assertEqual(codes, ["tree_dependent_output", "baseline_unusable", "contract_sealed"])
        problems = freeze.baseline_problems(config, execution._read(Path(config["job_dir"]) / "baseline-result.json"))
        self.assertEqual(problems, ["No stable output comparison remains: the original output checks differed between "
                                    "repeated baseline runs or with the tree they ran in (core-contract)"])


class FixedJobTests(unittest.TestCase):
    """A fixed job keeps one worktree: it holds the original until the first candidate, and the
    candidate afterwards. What a check prints of the tree's path is the same on both sides, so the
    job's baseline asks nothing of a copy and such a check is the oracle it always was."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    direct_job = fixture.ExecutionTests.direct_job
    private = fixture.ExecutionTests.private

    def frozen(self, **options):
        """A fixed job whose only output check names its tree, frozen: (its directory, its baseline, how
        often its checks went to private copies)."""
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "-c", "import core, os, sys; sys.stderr.write(os.getcwd())"]
        self.manifest["checks"][0]["inputs"] = []
        _, config = self.direct_job(self.controller(strategy="fixed", **options))
        job_dir = Path(config["job_dir"])
        with patch.object(verification, "_in_copies", wraps=verification._in_copies) as copies:
            for tool in freeze.order(config):
                self.assertNotEqual(invoke(config, tool)["outcome"], "blocked", tool)  # were it asked: BaselineUnusable
        return job_dir, execution._read(job_dir / "baseline-result.json"), copies.call_count

    def untouched(self, job_dir, baseline):
        self.assertEqual((baseline["issues"], baseline["verification_status"]), ([], "ready"))
        self.assertFalse("tree_dependent" in baseline["checks"][0] or "tree_not_asked" in baseline["checks"][0])
        events = [event.get("codes") for event in execution._read(job_dir / "public.json")["events"]]
        self.assertFalse(["tree_dependent_output"] in events or ["tree_dependence_not_asked"] in events)
        # The candidate runs in the same worktree: the same path, the same output, a pass.
        report = execution.scoped.verify_capability_scope(job_dir / "worktree", baseline["baseline_path"], allow_execution=True)
        self.assertEqual([(item["name"], item["status"]) for item in report["checks"]], [("core-contract", "passed")])
        self.assertIn(str(job_dir / "worktree"), report["checks"][0]["current"]["stderr"])

    def test_a_fixed_job_whose_only_output_check_names_its_tree_freezes_and_compares_as_before(self):
        job_dir, baseline, copies = self.frozen()
        self.assertEqual(copies, 0)  # one worker: no copy of the tree is made
        self.untouched(job_dir, baseline)

    def test_a_fixed_job_with_several_check_workers_is_not_asked_either(self):
        # Its checks run in private copies for the parallel_safe mark, as they did: the run that would say
        # "depends on the tree" of a job with a worktree for its original says nothing here.
        job_dir, baseline, copies = self.frozen(check_executor={"kind": "local", "workers": 3})
        self.assertEqual((copies, baseline["checks"][0]["parallel_safe"]), (1, False))
        self.untouched(job_dir, baseline)


if __name__ == "__main__":
    unittest.main()
