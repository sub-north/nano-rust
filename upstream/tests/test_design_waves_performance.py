# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark files in a design that tries its files as their designers end (design_tests' ``waves``), in a job
that has performance acceptance on. A benchmark file is timed where the job's checks run: a wave times its own
where a node takes that batch, and where the timing runs on this machine, beside the designers that still
write, the round's benchmark files wait for the settling that follows its last session.

The sessions end in the order a test gives, by what happens and never by a clock: the designer of the leaf
that ends later answers once a file is there that the test writes when the first trial of tests, or the first
timing, has begun. The timing itself is the measurement kernel's: here it answers as the test says."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_validity import POLICY
from nanolize import check_executor, effort_runner, execution, leaf_test_design, performance
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/"
BENCH = ('import %(module)s\n\n\ndef bench_%(name)s():\n    """Calling %(name)s with the number 7 a thousand times."""\n'
         "    for turn in range(1000):\n        %(module)s.%(name)s(7)\n")
# A benchmark file with a function that the scripted timing finds a criterion and one it does not (bench_idle).
PARTIAL = BENCH + ('\n\ndef bench_idle():\n    """Doing nothing of the leaf a thousand times."""\n'
                   "    for turn in range(1000):\n        pass\n")
COUNT = ('import %(module)s\n\n\ndef test_one_call_for_each_number():\n    """Ten calls read each number at most once."""\n'
         "    seen = []\n\n    class Number(int):\n        def __mul__(self, other):\n            seen.append(self)\n"
         "            return int(self) * other\n\n    for value in range(10):\n        %(module)s.%(name)s(Number(value))\n"
         "    assert len(seen) <= 10\n")
FILES = {
    "extra": {"tests": {"test_export.py": "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '4'\n"},
              "performance": {"bench_export.py": BENCH % {"module": "extra", "name": "export"}}},
    "more": {"tests": {"test_twice.py": "import more\n\n\ndef test_twice():\n    assert more.twice(2) == 4\n"},
             "performance": {"bench_twice.py": BENCH % {"module": "more", "name": "twice"}}},
}
# The stand-in for a designer: the tests and the performance files its leaf has in the test's plan. The designer
# of a leaf among ``later`` answers only once the event the plan names for it has begun (a file the test writes
# then; at most five minutes later). Asked again (with feedback, or for performance files alone) it gives what
# it gave, or nothing where the plan says so.
DESIGNER = """import json, os, sys, time
plan, result, log, events = sys.argv[1:5]
plan = json.load(open(plan))
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))
leaf, until = payload['leaf']['id'], time.time() + 300
while leaf in plan['later'] and not os.path.exists(os.path.join(events, plan['later'][leaf])) and time.time() < until:
    time.sleep(0.05)
mine, folder = plan['files'].get(leaf, {}), payload['directory']
with open(log, 'a') as stream:
    stream.write(json.dumps({'leaf': leaf, 'wanted': payload.get('wanted'), 'existing_paths': payload['existing_paths'],
                             'feedback': [[item.get('path'), item['reasons'][0]] for item in payload['feedback']]}) + '\\n')
answer = {'tests': [{'path': folder + name, 'content': text, 'features': [], 'knowledge_ids': []}
                    for name, text in sorted(mine.get('tests', {}).items())]}
if plan['again'] == 'nothing' and (payload['feedback'] or payload.get('wanted') == 'performance'):
    answer = {'tests': []}
elif 'performance' in payload:
    answer['performance'] = [{'path': folder + name, 'content': text, 'kind': 'count' if name.startswith('count') else 'time'}
                             for name, text in sorted(mine.get('performance', {}).items())]
open(result, 'w').write(json.dumps(answer))
"""
SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}


class Shifted:
    """The module ``time`` as leaf_test_design sees it, with a clock that a test moves forward."""
    def __init__(self):
        self.offset = 0.0

    def time(self):
        return time.time() + self.offset

    def __getattr__(self, name):
        return getattr(time, name)


@unittest.skipUnless(importlib.util.find_spec("pytest"), "this interpreter has no pytest")
class TimedWaveTests(unittest.TestCase):
    def design(self, waves=True, here=True, later=("more",), gate="trial", files=FILES, rounds=1, shift=0,
               targets=("extra", "more"), place="local", again="same"):
        """A design of the leaves ``targets`` with performance on. ``here``: the timing runs on this machine
        (what _timed_here answers; None: the function itself is asked, of a job whose batches a node takes).
        The designers of ``later`` answer once the first ``gate`` has begun (the first trial of tests, or the
        first timing), or each once the event the dictionary names for it has (``trial-2``: the second trial).
        ``place``: where the scripted timing says it ran. ``again``: what a designer gives that is asked again."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "repo"
            for name, text in {"core.py": "def run(value):\n    return value * 2\n",
                               "more.py": "def twice(value):\n    return value * 2\n",
                               "third.py": "def triple(value):\n    return value * 3\n",
                               "extra.py": "from core import run\n\ndef export(value):\n    return str(run(value))\n"}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            manifest = build_agent_knowledge(root, {
                "schema_version": 1, "name": "Fixture", "goal": "Design", "capabilities": [
                    {"id": "app", "label": "App", "parent": None, "required": True},
                    {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                    {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"], "depends_on": ["core"]},
                    {"id": "more", "label": "More", "parent": "app", "paths": ["more.py"]},
                    {"id": "third", "label": "Third", "parent": "app", "paths": ["third.py"]}],
                "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                            "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
            (base / "designer.py").write_text(DESIGNER)
            (base / "plan.json").write_text(json.dumps({
                "files": files, "again": again,
                "later": dict(later) if isinstance(later, dict) else {leaf: gate + "-1" for leaf in later}}))
            began, log = base / "events", base / "sessions.log"
            began.mkdir()
            # The command of one test file starts an interpreter, which also starts a benchmark file.
            template = {"argv": [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "{test_file}",
                                 "--junitxml={junit_path}"], "env": {"PYTHONPATH": "."}}
            _, commit, state, identity = leaf_test_design._setup(root, "HEAD", base / "state", "tests")
            tree = leaf_test_design._private_repository(root, commit, state / "tree")
            runner = effort_runner.normalize_runner_config({"runner_argv": [
                sys.executable, "-B", str(base / "designer.py"), str(base / "plan.json"), "{result_path}", str(log), str(began)]})
            events, real, clock = [], leaf_test_design._trial, Shifted()

            def answered():
                return sorted(json.loads(line)["leaf"] for line in log.read_text().splitlines()) if log.exists() else []

            def happened(kind):  # what the designers wait for: the first trial, the second timing, ...
                (began / ("%s-%d" % (kind, sum(event[0] == kind for event in events)))).touch()

            def trial(tree, plan, tests, policy, output, label, *arguments, **options):
                events.append(("trial", sorted(test["path"].rsplit("/", 1)[1] for test in tests), answered()))
                happened("trial")
                found = real(tree, plan, tests, policy, output, label, *arguments, **options)
                if shift and sum(event[0] == "trial" for event in events) == 1:
                    clock.offset += shift  # the first wave's trial took that long by the design's clock
                return found

            def timed(tree, plan, files, settings, policy, deadline, snapshot=None, prepared=None):
                """The kernel's trial, scripted: every function is a criterion but one named bench_idle."""
                events.append(("timed", [item["path"].rsplit("/", 1)[1] for item in files], answered()))
                happened("timed")

                def case(function):
                    found = {"function": function["name"], "measures": function["measures"], "calls": 12,
                             "original_seconds": 0.01, "noise_percent": 2.0, "allowed_percent": 20, "widened": False}
                    return ({**found, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                            if function["name"] == "bench_idle" else {**found, "criterion": True, "slowed_percent": 80.0})
                return {"files": [{"path": item["path"], "capability": item["capability"], "check": item["check"],
                                   "reason": None, "cases": [case(function) for function in item["functions"]]}
                                  for item in files], "place": {"kind": place, "node": {"machine": "x"}}, "seconds": 1.5}
            measured = {}
            # Where the timing runs: as the test says, or (``here`` None) as the function finds it of a job whose
            # batches a node takes.
            remote = check_executor.remote

            def taken():  # a node takes the batches, as _timed_here asks it; the fixture's own checks run here
                return object() if sys._getframe(1).f_code.co_name == "_timed_here" else remote()
            asked = (patch.object(leaf_test_design, "_timed_here", lambda timing=None: here) if here is not None
                     else patch.object(check_executor, "remote", taken))
            with patch.object(leaf_test_design, "_trial", trial), patch.object(performance, "trial", timed), \
                    patch.object(performance, "explained", lambda case, settings: case["function"] + ": " + case["reason"]), \
                    asked, patch.object(leaf_test_design, "time", clock), patch.object(leaf_test_design, "TRIAL_REPETITIONS", 1):
                accepted, rejected, failures, _ = leaf_test_design.design_tests(
                    tree, commit, plan_capabilities(tree, manifest, excluded=[]), list(targets), validate_policy(POLICY),
                    leaf_test_design._template(template), state, identity, runner, None, rounds, time.time() + 600,
                    performance=SETTINGS, measure=list(targets), measured=measured, waves=waves, together=not waves)
            head = subprocess.run(["git", "ls-files", "tests/nanolize_contracts"], cwd=tree, check=True, capture_output=True,
                                  text=True).stdout.split()
            return {"accepted": sorted(test["path"].rsplit("/", 1)[1] for test in accepted),
                    "rejected": sorted((item["path"].rsplit("/", 1)[1], item["round"], item["reasons"][0]) for item in rejected),
                    "failures": failures, "events": events, "tree": sorted(Path(path).name for path in head),
                    "measured": [(item["path"].rsplit("/", 1)[1], [case["function"] for case in item["cases"] if case.get("criterion")])
                                 for item in measured.get("files", [])],
                    "sessions": [json.loads(line) for line in log.read_text().splitlines()]}

    def kept(self, found):
        return found["accepted"], found["rejected"], found["failures"], found["tree"], found["measured"]

    def test_where_a_node_times_the_files_a_wave_times_its_own_while_another_designer_still_writes(self):
        found = self.design(here=False, gate="timed")
        self.assertEqual(found["events"], [("trial", ["test_export.py"], ["extra"]), ("timed", ["bench_export.py"], ["extra"]),
                                           ("trial", ["test_twice.py"], ["extra", "more"]),
                                           ("timed", ["bench_twice.py"], ["extra", "more"])])
        self.assertEqual(self.kept(found), (
            ["test_export.py", "test_twice.py"], [], [], ["bench_export.py", "bench_twice.py", "test_export.py", "test_twice.py"],
            [("bench_export.py", ["bench_export"]), ("bench_twice.py", ["bench_twice"])]))

    def test_where_the_timing_runs_on_this_machine_the_round_s_benchmark_files_wait_for_its_last_session(self):
        found = self.design(here=True)
        # The tests are tried in their wave, as before; no file is timed while a designer of the round still
        # writes, and the one timing has the round's benchmark files in the order a round reads its answers in.
        self.assertEqual(found["events"], [("trial", ["test_export.py"], ["extra"]),
                                           ("trial", ["test_twice.py"], ["extra", "more"]),
                                           ("timed", ["bench_export.py", "bench_twice.py"], ["extra", "more"])])
        # What comes of it is what comes of the same design where a node times the files, and without waves.
        elsewhere, plain = self.design(here=False, gate="timed"), self.design(waves=False, later=())
        self.assertEqual(plain["events"], [("trial", ["test_export.py", "test_twice.py"], ["extra", "more"]),
                                           ("timed", ["bench_export.py", "bench_twice.py"], ["extra", "more"])])
        self.assertEqual((self.kept(found), self.kept(elsewhere)), (self.kept(plain), self.kept(plain)))

    def test_a_file_that_waited_is_judged_beside_the_count_file_its_leaf_s_own_wave_accepted(self):
        # A benchmark file with a function that is no criterion goes back whole only where its leaf is asked
        # again; a leaf that has another performance file of the round is not, and the file is kept for the
        # functions that are criteria. The count file of the leaf was tried in its wave, the benchmark file is
        # timed in the round's last settling: the two are of one round all the same.
        files = {"extra": {"tests": FILES["extra"]["tests"],
                           "performance": {"bench_export.py": PARTIAL % {"module": "extra", "name": "export"},
                                           "count_export.py": COUNT % {"module": "extra", "name": "export"}}},
                 "more": FILES["more"]}
        plain = self.design(waves=False, later=(), files=files, rounds=2)
        waited = self.design(here=True, files=files, rounds=2)
        self.assertEqual([event[:2] for event in waited["events"]],
                         [("trial", ["count_export.py", "test_export.py"]), ("trial", ["test_twice.py"]),
                          ("timed", ["bench_export.py", "bench_twice.py"])])
        self.assertEqual(self.kept(plain), (
            ["test_export.py", "test_twice.py"], [], [],
            ["bench_export.py", "bench_twice.py", "count_export.py", "test_export.py", "test_twice.py"],
            [("count_export.py", []), ("bench_export.py", ["bench_export"]), ("bench_twice.py", ["bench_twice"])]))
        self.assertEqual(self.kept(waited), self.kept(plain))
        self.assertEqual(sorted(entry["leaf"] for entry in waited["sessions"]), ["extra", "more"])  # nobody is asked again

    def test_the_files_that_waited_are_timed_in_the_order_of_the_round_s_sessions(self):
        # The round's first leaf is the one whose designer ends later: its benchmark file is the last to pass the
        # gates and the first of the timing, as in a round without waves.
        found = self.design(here=True, later=("extra",))
        self.assertEqual(found["events"], [("trial", ["test_twice.py"], ["more"]), ("trial", ["test_export.py"], ["extra", "more"]),
                                           ("timed", ["bench_export.py", "bench_twice.py"], ["extra", "more"])])
        self.assertEqual(found["measured"], [("bench_export.py", ["bench_export"]), ("bench_twice.py", ["bench_twice"])])

    def test_the_round_s_last_settling_times_the_files_that_waited_where_it_has_none_of_its_own(self):
        # The later leaf's answer has no performance file: the file that waited is timed all the same, once, when
        # that leaf's session has ended. (Taken up only beside benchmark files of the last settling's own, it was
        # never timed, never refused, in no record, and nobody was asked for it again.)
        files = {"extra": FILES["extra"], "more": {"tests": FILES["more"]["tests"]}}
        found = self.design(here=True, files=files)
        self.assertEqual(found["events"], [("trial", ["test_export.py"], ["extra"]), ("trial", ["test_twice.py"], ["extra", "more"]),
                                           ("timed", ["bench_export.py"], ["extra", "more"])])
        self.assertEqual(self.kept(found), (["test_export.py", "test_twice.py"], [], [],
                                            ["bench_export.py", "test_export.py", "test_twice.py"],
                                            [("bench_export.py", ["bench_export"])]))

    def test_a_file_that_waited_is_refused_with_the_round_s_others_where_the_last_settling_comes_too_late(self):
        # The first wave's trial takes 700 s of the 600 s the design has: when the last session has ended it is too
        # late to try a file. The benchmark file that waited is refused for that as the files of the last
        # settling are (a round without waves refuses every file of a round that ends so), and is told.
        found = self.design(here=True, shift=700)
        self.assertEqual([event[:2] for event in found["events"]], [("trial", ["test_export.py"])])
        self.assertEqual((found["accepted"], found["rejected"], found["measured"]),
                         (["test_export.py"], [("bench_export.py", 1, "design_deadline"), ("bench_twice.py", 1, "design_deadline"),
                                               ("test_twice.py", 1, "design_deadline")], []))

    def test_the_timing_runs_here_where_no_node_takes_the_job_s_batches(self):
        with patch.object(check_executor, "remote", lambda: None):
            self.assertTrue(leaf_test_design._timed_here())
        with patch.object(check_executor, "remote", lambda: object()):
            self.assertFalse(leaf_test_design._timed_here())
            # A node takes the batches and an earlier timing of the design ran in this process all the same (the
            # node could not measure): the next one will too.
            self.assertTrue(leaf_test_design._timed_here({"place": {"kind": "worker", "node": {}}, "seconds": 1.0}))
            self.assertFalse(leaf_test_design._timed_here({"place": {"kind": "slurm", "node": {}}, "seconds": 1.0}))

        def unreadable():
            raise check_executor.CheckExecutorUnavailable("the scheduler does not answer")
        # Where the place cannot be asked the answer is no: the timing itself says what is wrong with the place.
        with patch.object(check_executor, "remote", unreadable):
            self.assertFalse(leaf_test_design._timed_here())
        # A worker's stop that comes while the place is asked is no such error, though two of the stops are
        # RuntimeErrors: it passes, or the stop would be lost and the design would go on.
        for stop in (execution.ResourceTrackingFailed, execution.JobHeld, execution.JobStopped):
            def stopped(stop=stop):
                raise stop("the worker is stopped")
            with patch.object(check_executor, "remote", stopped), self.assertRaises(stop):
                leaf_test_design._timed_here()

    def test_a_settling_asks_where_its_files_are_timed_with_what_the_timings_before_it_said(self):
        # A node takes the job's batches, and the first wave's timing ran in this process all the same (the node
        # answered that it cannot measure: the place of that timing is the worker). The second wave's benchmark
        # file then waits for the round's last settling, as it does where no node takes the batches.
        files = {**FILES, "third": {"tests": {"test_triple.py": "import third\n\n\ndef test_triple():\n    assert third.triple(2) == 6\n"},
                                    "performance": {"bench_triple.py": BENCH % {"module": "third", "name": "triple"}}}}
        found = self.design(here=None, place="worker", files=files, targets=("extra", "more", "third"),
                            later={"more": "timed-1", "third": "trial-2"})
        self.assertEqual(found["events"], [
            ("trial", ["test_export.py"], ["extra"]), ("timed", ["bench_export.py"], ["extra"]),
            ("trial", ["test_twice.py"], ["extra", "more"]), ("trial", ["test_triple.py"], ["extra", "more", "third"]),
            ("timed", ["bench_twice.py", "bench_triple.py"], ["extra", "more", "third"])])
        self.assertEqual(found["measured"], [("bench_export.py", ["bench_export"]), ("bench_twice.py", ["bench_twice"]),
                                             ("bench_triple.py", ["bench_triple"])])

    def test_the_files_the_end_of_a_design_takes_back_stand_in_the_order_of_the_round_s_sessions(self):
        # Each leaf's benchmark file has a function that is no criterion: it goes back whole while a round may
        # follow, the designer gives nothing better, and the end takes the file back for the functions that are
        # criteria. Where a node times each wave's own files the files went back wave by wave: they are taken
        # back in the order of the round's sessions all the same, as without waves.
        files = {leaf: {"tests": FILES[leaf]["tests"], "performance": {"bench_%s.py" % name: PARTIAL % {"module": leaf, "name": name}}}
                 for leaf, name in (("extra", "export"), ("more", "twice"))}
        plain = self.design(waves=False, later=(), files=files, rounds=2, again="nothing")
        self.assertEqual(plain["measured"], [("bench_export.py", ["bench_export"]), ("bench_twice.py", ["bench_twice"])])
        for late in ("more", "extra"):
            node = self.design(here=False, later=(late,), gate="timed", files=files, rounds=2, again="nothing")
            self.assertEqual([event[1] for event in node["events"] if event[0] == "timed"][:2],
                             [["bench_twice.py"], ["bench_export.py"]] if late == "extra" else [["bench_export.py"], ["bench_twice.py"]])
            self.assertEqual(self.kept(node), self.kept(plain), late)

    def test_what_a_round_accepted_is_told_to_a_later_session_tests_first_then_benchmark_files(self):
        # A node times each wave's own files, so a wave accepts its tests and its benchmark file together. The
        # third leaf has its test and no performance file, and is asked in the second round for one: what it is
        # told is taken stands as without waves, the round's tests and then its benchmark files.
        files = {**FILES, "third": {"tests": {"test_triple.py": "import third\n\n\ndef test_triple():\n    assert third.triple(2) == 6\n"}}}
        plain = self.design(waves=False, later=(), files=files, targets=("extra", "more", "third"), rounds=2, again="nothing")
        waved = self.design(here=False, gate="timed", later=("more", "third"), files=files, targets=("extra", "more", "third"),
                            rounds=2, again="nothing")
        for found in (plain, waved):
            asked = [entry for entry in found["sessions"] if entry["wanted"] == "performance"]
            self.assertEqual([(entry["leaf"], entry["existing_paths"]) for entry in asked], [("third", [
                FOLDER + "extra/test_export.py", FOLDER + "more/test_twice.py", FOLDER + "third/test_triple.py",
                FOLDER + "extra/bench_export.py", FOLDER + "more/bench_twice.py"])])


if __name__ == "__main__":
    unittest.main()
