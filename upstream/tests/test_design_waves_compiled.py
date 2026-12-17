# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A design that tries its files as their designers end (design_tests' ``waves``), for leaves of a compiled
language, built for real: a C library with a ``sources`` build shell, a Rust crate and a Go module. Each
wave's trial builds its files in the design's tree against what the build before it left there: the
project's own code is built once, before the first session, and no wave builds it again (the verifier's
compiles are counted for C, the crate's compiled library is one file throughout for Rust, and the build cache
in the tree keeps every file it had for Go).

The sessions are ordered by what happens, never by a clock: the designer of a leaf that is to end later waits
until the first wave's trial has begun (the stand-in for a designer waits for a file the test writes then).
The classes skip themselves where the toolchain of their language is not on PATH."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_compiled_design_job as real

from nanolize import compiled, leaf_test_design, verification

FOLDER = real.FOLDER
TWICE_TEST = real.HEAD + "NANOLIZE_TEST(twice_two) { NANOLIZE_CHECK(twice(2) == 4); }\n"
# The stand-in for a designer and its reviewer (as test_compiled_design_job's, without a build of the drafts): a
# designer writes the files its leaf has in the test's plan and lists them; the designer of a leaf that the
# test makes wait answers only when the gate file is there (at most five minutes later: a run that broke ends).
DESIGNER = """import json, os, sys, time
files, result, log, waiting, gate = sys.argv[1:6]
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith("{"))
if "leaf" in payload:
    leaf = payload["leaf"]["id"]
    until = time.time() + 300
    while leaf in json.load(open(waiting)) and not os.path.exists(gate) and time.time() < until:
        time.sleep(0.05)
    os.makedirs(payload["directory"], exist_ok=True)
    answer = {"tests": [], "scenarios": []}
    for name, text in json.load(open(files)).get(leaf, {}).items():
        open(payload["directory"] + name, "w").write(text)
        answer["scenarios" if name.startswith("scenario_") else "tests"].append(
            {"path": payload["directory"] + name, "features": [], "knowledge_ids": []})
    entry = {"leaf": leaf, "waited": os.path.exists(gate), "existing_paths": payload["existing_paths"],
             "feedback": payload["feedback"],
             "tree": sorted(os.path.join(top, name)[2:] for top, _, names in os.walk(".") for name in names
                            if "nanolize_contracts" in top)}
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]}
    entry = {"reviewed": sorted(test["path"] for test in payload["tests"])}
with open(log, "a") as stream:
    stream.write(json.dumps(entry) + "\\n")
with open(result, "w") as stream:
    json.dump(answer, stream)
"""


class Waved:
    """What the classes below share: a design in waves whose sessions end in the order the test gives, with a
    record of every trial and of every process the verifier started, in the order they began."""

    def setUp(self):
        super().setUp()
        (self.base / "leaf.py").write_text(DESIGNER)
        self.waiting, self.gate = self.base / "waiting.json", self.base / "first-trial-began"
        self.events = []  # ("trial", the baseline file's name, the files' names) and ("run", the tree, argv)
        self.seen = []  # what look() found in the design's tree when each trial began

    def leaf_runner(self):
        return [sys.executable, "-B", str(self.base / "leaf.py"), str(self.files), "{result_path}", str(self.log),
                str(self.waiting), str(self.gate)]

    def waved(self, targets, later=(), waves=True, **more):
        """design_tests for ``targets``; the designers of the leaves ``later`` answer once the first trial began."""
        self.waiting.write_text(json.dumps(list(later)))
        trial, run = leaf_test_design._trial, verification._run_process

        def tried(tree, plan, tests, policy, output, label, *arguments, **options):
            self.events.append(("trial", Path(output).name, sorted(test["path"].rpartition("/")[2] for test in tests)))
            self.seen.append(self.look(Path(tree)))
            self.gate.touch()
            return trial(tree, plan, tests, policy, output, label, *arguments, **options)

        def started(root, check, **options):
            self.events.append(("run", os.path.realpath(root), list(check["argv"])))
            return run(root, check, **options)
        # (A trial repeats as the policy says: the seven runs of a design with waves are test_design_waves'.)
        with patch.object(leaf_test_design, "_trial", tried), patch.object(verification, "_run_process", started), \
                patch.object(leaf_test_design, "TRIAL_REPETITIONS", 1):
            return self.design(targets, reviewer=False, waves=waves, together=not waves, **more)

    def look(self, tree):
        """What a class wants to know of the design's tree when a trial begins (and once more at the end)."""
        return None

    def trials(self):
        return [event[1:] for event in self.events if event[0] == "trial"]

    def built(self, *sources, tree=True):
        """Where in the order of what happened the verifier compiled one of ``sources`` (the ends of the words of
        a command) in the design's tree (``tree`` False: anywhere else, which is a knockout's export)."""
        here = os.path.realpath(self.tree)
        return [(position, next(source.rpartition("/")[2] for source in sources for word in event[2] if word.endswith(source)))
                for position, event in enumerate(self.events)
                if event[0] == "run" and (event[1] == here) == tree and any(word.endswith(sources) for word in event[2])]

    def began(self, name):
        """Where in that order the trial that wrote the baseline file ``name`` began."""
        return next(position for position, event in enumerate(self.events) if event[:2] == ("trial", name))


@unittest.skipUnless(real.COMPILER, "no C and C++ compiler on PATH")
class CWaveTests(Waved, real.CProject):
    def test_the_second_wave_builds_its_file_against_what_the_first_built_and_not_the_project_again(self):
        self.wrote({"sum": {"test_sum.cpp": real.SUM_TEST}, "twice": {"test_twice.cpp": TWICE_TEST}})
        accepted, rejected, failures, _ = self.waved(["sum", "twice"], later=["twice"])
        self.assertEqual((sorted(test["path"] for test in accepted), rejected, failures),
                         ([FOLDER + "sum/test_sum.cpp", FOLDER + "twice/test_twice.cpp"], [], []))
        # Two trials: the file that was there while the other designer still wrote, then the other's.
        self.assertEqual(self.trials(), [("baseline-1.json", ["test_sum.cpp"]), ("baseline-1-w2.json", ["test_twice.cpp"])])
        first, second = self.began("baseline-1.json"), self.began("baseline-1-w2.json")
        # The project's own sources are compiled in the design's tree once, by the build before any session.
        own = self.built("lib/sum.c", "lib/twice.c")
        self.assertEqual(sorted(name for _, name in own), ["sum.c", "twice.c"], self.events)
        self.assertTrue(all(position < first for position, _ in own), own)
        # Each designed file is compiled there in its own wave's trial and in no other.
        files = self.built("test_sum.cpp", "test_twice.cpp")
        self.assertEqual({name for position, name in files if first < position < second}, {"test_sum.cpp"}, files)
        self.assertEqual({name for position, name in files if position > second}, {"test_twice.cpp"}, files)
        # (A knockout builds an export of its own, each time: that the counter sees those too shows it counts.)
        self.assertTrue(self.built("lib/sum.c", "lib/twice.c", tree=False))
        # What the tree's build left is in the tree and in no session's workspace, and the later session's copy
        # of the tree held no file of the round: it was made before anything was settled.
        self.assertTrue((self.tree / compiled.RUNTIME).is_dir())
        self.assertEqual({entry["leaf"]: (entry["waited"], entry["tree"]) for entry in self.told()},
                         {"sum": (False, [FOLDER + "sum/test_sum.cpp"]), "twice": (True, [FOLDER + "twice/test_twice.cpp"])})


@unittest.skipUnless(real.CARGO, "no cargo, rustc and cc on PATH")
class RustWaveTests(Waved, real.RustProject):
    def look(self, tree):
        # The crate as cargo compiled it in the tree's own build directory: a file that is written anew when the
        # crate is compiled again, and left alone while it is not.
        return {str(path.relative_to(tree)): (path.stat().st_ino, path.stat().st_mtime_ns)
                for path in (tree / compiled.RUNTIME).rglob("libcalc-*.rlib")}

    def test_the_second_wave_builds_its_file_beside_the_crate_the_first_built(self):
        self.wrote({"add": {"test_add.rs": real.RUST_TEST}, "mul": {"test_mul.rs": real.RUST_ELSEWHERE}})
        accepted, rejected, failures, _ = self.waved(["add", "mul"], later=["mul"])
        self.assertEqual((sorted(test["path"] for test in accepted), rejected, failures),
                         ([FOLDER + "add/test_add.rs", FOLDER + "mul/test_mul.rs"], [], []))
        self.assertEqual(self.trials(), [("baseline-1.json", ["test_add.rs"]), ("baseline-1-w2.json", ["test_mul.rs"])])
        # The crate was compiled by the build before any session, and it is that very file when the first
        # wave's trial begins, when the second's begins and when the design has ended: no wave compiled it again.
        before, between = self.seen
        self.assertTrue(before, "the build before the sessions left no compiled crate in the tree")
        self.assertEqual((between, self.look(self.tree)), (before, before))


@unittest.skipUnless(real.GO, "no go on PATH")
class GoWaveTests(Waved, real.GoProject):
    def look(self, tree):
        # The build cache of the tree's own build directory, where a check names none: what go compiled lies
        # there by its content, and a build that finds it compiles nothing again.
        return {str(path.relative_to(tree)): path.stat().st_ino
                for path in (tree / compiled.RUNTIME).rglob("go-cache/*/*") if path.is_file()}

    def test_the_second_wave_builds_with_the_cache_the_first_left_in_the_tree(self):
        self.wrote({"add": {"add_test.go": real.GO_TEST}, "mul": {"mul_test.go": real.GO_ELSEWHERE}})
        accepted, rejected, failures, _ = self.waved(["add", "mul"], later=["mul"])
        self.assertEqual((sorted(test["path"] for test in accepted), rejected, failures),
                         ([FOLDER + "add/add_test.go", FOLDER + "mul/mul_test.go"], [], []))
        self.assertEqual(self.trials(), [("baseline-1.json", ["add_test.go"]), ("baseline-1-w2.json", ["mul_test.go"])])
        # What the build before the sessions compiled is there when the first wave's trial begins, and every file
        # of it is the same file when the second's begins and when the design has ended.
        before, between = self.seen
        after = self.look(self.tree)
        self.assertTrue(before, "the build before the sessions left no build cache in the tree")
        self.assertEqual(({name: between.get(name) for name in before}, {name: after.get(name) for name in between}),
                         (before, between))


if __name__ == "__main__":
    unittest.main()
