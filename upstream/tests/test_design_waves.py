# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A design that tries its files as their designers end (design_tests' ``waves``) and does not run the accepted
ones once more together (``together`` False): what a job in parallel mode that widens asks for.

The sessions end in the order a test gives, by what happens and never by a clock: the designer of a leaf that
is to end later waits until the first trial has begun (the stand-in waits for a file the test writes then)."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_design import RUN_ONE
from test_leaf_test_validity import POLICY
from nanolize import effort_runner, execution, leaf_test_design
from nanolize.capabilities import plan_capabilities
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/"
FILES = {
    "extra": {"test_export.py": "import extra\n\n\ndef test_export():\n    assert extra.export(2) == '2'\n"},
    "more": {"test_twice.py": "import more\n\n\ndef test_twice():\n    assert more.twice(2) == 4\n",
             # refused by its trial: it passes with the leaf knocked out
             "test_nothing.py": "import more\n\n\ndef test_nothing():\n    assert more is not None\n"},
}
# A file that is refused before it runs (it reads a private name), and what a session that is asked to correct
# it writes at its path.
PRIVATE = "import extra\n\n\ndef test_private():\n    assert extra._export(2) == '2'\n"
MENDED = "import extra\n\n\ndef test_private():\n    assert extra.export(0) == '0'\n"
TRIPLE = "import third\n\n\ndef test_triple():\n    assert third.triple(2) == 6\n"
# The stand-in for a designer. It writes the files its leaf has in the test's plan (``rework``: the ones for a
# session that is asked to correct refused files) and says what it was asked. The designer of a leaf among
# ``later`` answers only once the gate file is there (at most five minutes later: a run that broke ends). The
# first session of a leaf among ``stops`` leaves its files in its workspace and ends without an answer; the
# session that is given them as drafts lists them.
DESIGNER = """import json, os, sys, time
plan, result, log, gate = sys.argv[1:5]
plan = json.load(open(plan))
payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))
leaf, until = payload['leaf']['id'], time.time() + 300
held = sorted(os.path.join(top, name)[2:] for top, _, names in os.walk('./tests/nanolize_contracts') for name in names)
while leaf in plan['later'] and not os.path.exists(gate) and time.time() < until:
    time.sleep(0.05)
files = plan['rework' if payload.get('wanted') == 'rework' else 'files'].get(leaf, {})
with open(log, 'a') as stream:
    stream.write(json.dumps({'leaf': leaf, 'wanted': payload.get('wanted'), 'earlier_files': payload.get('earlier_files'),
                             'feedback': [[item.get('path'), item['reasons'][0]] for item in payload['feedback']],
                             'existing_paths': payload['existing_paths'], 'trial_began': os.path.exists(gate),
                             'drafts': payload['drafts'], 'session_seconds': payload['session_seconds'], 'held': held}) + '\\n')
if leaf in plan['stops'] and not payload['drafts']:
    os.makedirs(payload['directory'], exist_ok=True)
    for name, text in sorted(files.items()):
        open(payload['directory'] + name, 'w').write(text)
    sys.exit(1)
open(result, 'w').write(json.dumps({'tests': [{'path': path, 'features': [], 'knowledge_ids': []} for path in payload['drafts']]
                                    or [{'path': payload['directory'] + name, 'content': text, 'features': [],
                                         'knowledge_ids': []} for name, text in sorted(files.items())]}))
"""


class Shifted:
    """The module ``time`` as leaf_test_design sees it, with a clock that a test moves forward. ``held``: from
    there on a session's thread that asks the time waits until it is ``released`` (two minutes at most): the
    session that a worker takes then has not got past its first question when the round goes on."""
    def __init__(self):
        self.offset, self.held, self.released = 0.0, threading.Event(), threading.Event()

    def time(self):
        if self.held.is_set() and threading.current_thread() is not threading.main_thread():
            self.released.wait(120)
        return time.time() + self.offset

    def __getattr__(self, name):
        return getattr(time, name)


class WaveTests(unittest.TestCase):
    def design(self, waves=False, together=True, later=(), files=FILES, rework=None, rounds=1, stops=(), shift=0,
               targets=("extra", "more"), workers=None, holds=None, light=True, over=False, room=True, during=None):
        """A design of the leaves ``targets``; the designers of ``later`` answer once the first trial has begun.
        ``stops``: leaves whose first session ends without its answer. ``shift``: the first trial takes so many
        seconds of the design's clock, once it has tried its files and a finishing session has been asked for.
        ``workers``: how many sessions run at once. ``holds``: a leaf whose session the first trial waits for
        before it returns ("finish": the session that finishes a stopped one's files). ``light``: a trial with
        waves repeats as the policy says (TRIAL_REPETITIONS is 1). ``room``: False where no copy of the tree can
        be kept for a round (a file lies where its directory would be, as where there is no room for it).
        ``during``: a leaf whose designer answers when the round's copy of the tree has begun (it is one of
        ``later``: what it waits for is there then), the copy being made only when its session has ended.
        ``over``: when the first session has ended, the time rounds start in is over, and the session a worker
        takes then is held at its first question for the time until the round has said that it goes on."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "repo"
            for name, text in {"core.py": "def run(value):\n    return value\n",
                               "more.py": "def twice(value):\n    return value * 2\n",
                               "third.py": "def triple(value):\n    return value * 3\n",
                               "extra.py": "def export(value):\n    return str(value)\n", "tests/run_one.py": RUN_ONE}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            manifest = build_agent_knowledge(root, {
                "schema_version": 1, "name": "Fixture", "goal": "Design", "capabilities": [
                    {"id": "app", "label": "App", "parent": None, "required": True},
                    {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                    {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]},
                    {"id": "more", "label": "More", "parent": "app", "paths": ["more.py"]},
                    {"id": "third", "label": "Third", "parent": "app", "paths": ["third.py"]}],
                "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                            "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
            (base / "designer.py").write_text(DESIGNER)
            (base / "plan.json").write_text(json.dumps({"files": files, "rework": rework or {}, "later": list(later),
                                                        "stops": list(stops)}))
            gate, log = base / "first-trial-began", base / "sessions.log"
            template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                        "env": {"PYTHONPATH": "."}}
            _, commit, state, identity = leaf_test_design._setup(root, "HEAD", base / "state", "tests")
            tree = leaf_test_design._private_repository(root, commit, state / "tree")
            runner = effort_runner.normalize_runner_config({"runner_argv": [
                sys.executable, "-B", str(base / "designer.py"), str(base / "plan.json"), "{result_path}", str(log), str(gate)]})
            trials, real, run, agent = [], leaf_test_design._trial, leaf_test_design._run, effort_runner.run_agent
            clock, finishing, late, limits = Shifted(), threading.Event(), [], {}

            def started(which):
                entries = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
                return any(entry["drafts"] if which == "finish" else entry["leaf"] == which for entry in entries)

            def trial(tree, plan, tests, policy, output, label, *arguments, **options):
                trials.append((Path(output).name, label, sorted(test["path"].rsplit("/", 1)[1] for test in tests),
                               policy["repetitions"]))
                gate.touch()
                found = real(tree, plan, tests, policy, output, label, *arguments, **options)
                if shift and len(trials) == 1:
                    finishing.wait(120)  # the session that finishes the stopped one's files waits for this settling
                    clock.offset += shift
                if holds and len(trials) == 1:  # the trial returns once that session has started (two minutes at most)
                    until = time.time() + 120
                    while not started(holds) and time.time() < until:
                        time.sleep(0.05)
                    late.extend([] if started(holds) else [holds])
                return found

            def running(role, tree, prompt, payload, schema, directory, *arguments, **options):
                if Path(directory).name == "finish":
                    finishing.set()
                receipt = run(role, tree, prompt, payload, schema, directory, *arguments, **options)
                if over and not clock.held.is_set():
                    clock.offset += 700
                    clock.held.set()
                return receipt

            def said(stage, round, **counts):
                stages.append((stage, round, counts))
                if over and [name for name, *_ in stages].count("designers") > 1:
                    clock.released.set()  # the round has asked its question and settled what was there

            def keeping(turns, tree, place):
                kept.append(str(place))
                if during:
                    gate.touch()  # that designer answers now, and the copy lasts until its session has ended
                    late.extend([] if wait([sessions[during]], timeout=120).done else [during])
                return keep(turns, tree, place)

            class Pool(ThreadPoolExecutor):
                def submit(self, call, unit, *more):
                    sessions[unit[0]] = super().submit(call, unit, *more)  # a leaf's session, as the round waits for it
                    return sessions[unit[0]]

            def ran(role, workspace, *arguments, config=None, **options):
                limits[Path(workspace).parent.name] = config["run_timeout"]  # the time the session is given
                return agent(role, workspace, *arguments, config=config, **options)
            unrevised, stages, kept, keep, sessions = [], [], [], leaf_test_design._Turns.keep, {}
            if not room:
                (state / "kept").write_text("")
            with patch.object(leaf_test_design, "_trial", trial), patch.object(leaf_test_design, "_run", running), \
                    patch.object(effort_runner, "run_agent", ran), patch.object(leaf_test_design, "time", clock), \
                    patch.object(leaf_test_design._Turns, "keep", keeping), \
                    patch.object(leaf_test_design, "ThreadPoolExecutor", Pool), \
                    patch.object(leaf_test_design, "TRIAL_REPETITIONS", 1 if light else leaf_test_design.TRIAL_REPETITIONS):
                accepted, rejected, failures, _ = leaf_test_design.design_tests(
                    tree, commit, plan_capabilities(tree, manifest, excluded=[]), list(targets),
                    validate_policy({**POLICY, **({"runner_workers": workers} if workers else {})}),
                    leaf_test_design._template(template), state, identity, runner, None, rounds, time.time() + 600,
                    waves=waves, together=together, unrevised=unrevised, progress=said)
            head = subprocess.run(["git", "ls-files", "tests/nanolize_contracts"], cwd=tree, check=True, capture_output=True,
                                  text=True).stdout.split()
            return {"accepted": sorted(test["path"].rsplit("/", 1)[1] for test in accepted),
                    "rejected": sorted((item["path"].rsplit("/", 1)[1], item["round"], item["reasons"][0]) for item in rejected),
                    "failures": failures, "trials": trials, "tree": sorted(Path(path).name for path in head),
                    "unrevised": sorted(item["path"].rsplit("/", 1)[1] for item in unrevised), "stages": stages,
                    "late": late, "limits": limits, "kept": len(kept), "left": (state / "kept" / "tree").exists(),
                    "sessions": [json.loads(line) for line in log.read_text().splitlines()]}

    def test_a_round_tries_the_files_that_are_there_while_another_designer_still_writes(self):
        plain = self.design(light=False)
        waved = self.design(waves=True, together=False, later=["more"], light=False)
        # Without waves: one trial of the round's three files, when the last designer has ended.
        self.assertEqual([(name, label, files) for name, label, files, _ in plain["trials"][:1]],
                         [("baseline-1.json", 1, ["test_export.py", "test_nothing.py", "test_twice.py"])])
        # With waves: the file of the designer that ended is tried while the other one writes (that one answered
        # only when the trial had begun), then the other's files, beside the file accepted before them; a light
        # file runs more often.
        self.assertEqual([(name, label, files) for name, label, files, _ in waved["trials"]],
                         [("baseline-1.json", 1, ["test_export.py"]),
                          ("baseline-1-w2.json", 1, ["test_nothing.py", "test_twice.py"])])
        self.assertEqual({entry["leaf"]: entry["trial_began"] for entry in waved["sessions"]}, {"extra": False, "more": True})
        # Where the design is, as it says it: after the first wave's trial it waits for a designer again.
        self.assertEqual(plain["stages"][:2], [("designers", 1, {"leaves": 2, "sessions": 2}), ("trial", 1, {"files": 3})])
        self.assertEqual(waved["stages"], [("designers", 1, {"leaves": 2, "sessions": 2}), ("trial", 1, {"files": 1}),
                                           ("designers", 1, {"leaves": 1, "sessions": 1}), ("trial", 1, {"files": 2})])
        self.assertEqual({repetitions for *_, repetitions in waved["trials"]}, {leaf_test_design.TRIAL_REPETITIONS})
        self.assertEqual({repetitions for *_, repetitions in plain["trials"]}, {POLICY["repetitions"]})
        # Each file ends as it ended before, and each leaf's refusal is told once.
        for found in (plain, waved):
            self.assertEqual((found["accepted"], found["rejected"], found["failures"], found["tree"]),
                             (["test_export.py", "test_twice.py"], [("test_nothing.py", 1, "no_behavioral_knockout_failure")], [],
                              ["test_export.py", "test_twice.py"]))

    def test_a_file_that_an_earlier_wave_of_the_round_refused_goes_back_for_a_rework_as_any_file_of_the_round(self):
        # A leaf that keeps an accepted file is asked in the next round to correct the files the round before
        # refused. "The round before" is the whole round: the leaf whose designer ended first is settled in the
        # round's first wave, and its refused file is one of the round's as the files of the last wave are.
        files = {"extra": {**FILES["extra"], "test_private.py": PRIVATE}, "more": {"test_twice.py": FILES["more"]["test_twice.py"]}}
        rework = {"extra": {"test_private.py": MENDED}}
        plain = self.design(files=files, rework=rework, rounds=2)
        waved = self.design(waves=True, together=False, later=["more"], files=files, rework=rework, rounds=2)
        other = self.design(waves=True, together=False, later=["extra"], files=files, rework=rework, rounds=2)
        self.assertEqual([files for _, _, files, _ in waved["trials"]], [["test_export.py"], ["test_twice.py"], ["test_private.py"]])
        self.assertEqual([files for _, _, files, _ in other["trials"]], [["test_twice.py"], ["test_export.py"], ["test_private.py"]])
        for found in (plain, waved, other):
            asked = [(entry["leaf"], entry["wanted"], entry["earlier_files"], entry["feedback"]) for entry in found["sessions"]]
            self.assertEqual(sorted(asked[:2]), [("extra", None, None, []), ("more", None, None, [])])
            self.assertEqual(asked[2:], [("extra", "rework", [FOLDER + "extra/test_private.py"],
                                          [[FOLDER + "extra/test_private.py", "private_name"]])])
            # What the round accepted stands in the order of the round's sessions, whichever designer ended first:
            # the next round's session is told the same paths in the same order (its key holds what it is told).
            self.assertEqual(found["sessions"][2]["existing_paths"], [FOLDER + "extra/test_export.py", FOLDER + "more/test_twice.py"])
            self.assertEqual((found["accepted"], found["rejected"], found["failures"], found["unrevised"]),
                             (["test_export.py", "test_private.py", "test_twice.py"], [("test_private.py", 1, "private_name")], [], []))
        # A trial of a design with waves repeats a light file TRIAL_REPETITIONS times only where the policy repeats
        # less: this fixture sets that number to 1, and the policy's two runs stand.
        self.assertEqual({repetitions for *_, repetitions in waved["trials"]}, {POLICY["repetitions"]})

    def test_a_session_that_waits_for_a_worker_does_not_wait_for_a_settling(self):
        # One worker for three leaves. The worker is free for the third leaf's session when the second leaf's has
        # ended, which is while the first wave is tried (the second designer answers when that trial has begun, and
        # the trial returns only when the third session has started). Before, that session waited for the whole
        # settling to copy the tree: sessions and trials took turns, and the time rounds start in ran out in waiting.
        files = {"extra": FILES["extra"], "more": {"test_twice.py": FILES["more"]["test_twice.py"]}, "third": {"test_triple.py": TRIPLE}}
        found = self.design(waves=True, together=False, later=["more"], files=files, targets=("extra", "more", "third"),
                            workers=1, holds="third")
        self.assertEqual((found["late"], found["kept"]), ([], 1))
        self.assertEqual(found["trials"][0][2], ["test_export.py"])
        self.assertEqual(sorted(name for _, _, names, _ in found["trials"][1:] for name in names), ["test_triple.py", "test_twice.py"])
        # It starts from the tree as the round found it and is asked what the round found, as without waves.
        third = next(entry for entry in found["sessions"] if entry["leaf"] == "third")
        self.assertEqual((third["held"], third["existing_paths"], third["trial_began"]), ([], [], True))
        plain = self.design(files=files, targets=("extra", "more", "third"), workers=1)
        self.assertEqual([(entry["leaf"], entry["held"], entry["existing_paths"]) for entry in plain["sessions"]],
                         [(leaf, [], []) for leaf in ("extra", "more", "third")])
        for design in (found, plain):
            self.assertEqual((design["accepted"], design["rejected"], design["failures"], design["tree"]),
                             (["test_export.py", "test_triple.py", "test_twice.py"], [], [],
                              ["test_export.py", "test_triple.py", "test_twice.py"]))

    def test_a_session_that_waited_for_a_worker_starts_while_the_files_before_it_are_tried(self):
        # One session at once: the second leaf's designer starts when the first has ended, and the first one's
        # file is tried from then on (the trial returns only when the second designer has started). The session
        # copies the tree as the round found it and does not wait for the trial, which changes the tree. (It
        # did, in a design of 38 leaves with 32 sessions at once: five designers started 20 minutes late,
        # behind five trials. The test of the commit this rule is taken from, ordered by what happens.)
        found = self.design(waves=True, together=False, workers=1, holds="more")
        self.assertEqual((found["late"], found["kept"]), ([], 1))
        self.assertEqual([name for name, *_ in found["trials"]], ["baseline-1.json", "baseline-1-w2.json"])
        self.assertEqual((found["accepted"], found["rejected"]),
                         (["test_export.py", "test_twice.py"], [("test_nothing.py", 1, "no_behavioral_knockout_failure")]))
        self.assertFalse(found["left"])  # the copy the session started from is gone with the round

    def test_a_session_that_finishes_another_s_files_starts_while_a_wave_is_tried(self):
        # Two leaves, a worker for each. The designer of more ends without its answer while the first wave (the
        # file of extra) is tried, and left a file: the session that finishes it starts at once, from the copy
        # of the tree that the round keeps (the trial returns only when that session's designer has started).
        # Before, a copy was kept only where a session had not asked for its own when the first wave fell due:
        # here both had, none was kept, and the finishing session waited for the settling to copy the tree.
        files = {"extra": FILES["extra"], "more": {"test_twice.py": FILES["more"]["test_twice.py"]}}
        found = self.design(waves=True, together=False, later=["more"], files=files, stops=["more"], holds="finish")
        self.assertEqual((found["late"], found["kept"], found["left"]), ([], 1, False))
        self.assertEqual([(entry["leaf"], entry["drafts"]) for entry in found["sessions"]],
                         [("extra", []), ("more", []), ("more", [FOLDER + "more/test_twice.py"])])
        # It starts from the tree as the round found it, with the file it is to finish: the candidate that is
        # being tried is not in its copy, and it is asked what the round found.
        finished = found["sessions"][2]
        self.assertEqual((finished["held"], finished["existing_paths"], finished["trial_began"]),
                         ([FOLDER + "more/test_twice.py"], [], True))
        # Its file is tried in a wave of its own and accepted, as the file of any session is.
        self.assertEqual([files for _, _, files, _ in found["trials"]], [["test_export.py"], ["test_twice.py"]])
        self.assertEqual((found["accepted"], found["rejected"]), (["test_export.py", "test_twice.py"], []))
        self.assertEqual(found["failures"], [{"round": 1, "capability": "more", "status": "failed", "drafts": 1}])

    def test_a_copy_of_the_tree_is_kept_from_a_round_s_first_settling_while_a_session_of_it_still_runs(self):
        # Two leaves, a worker for each, and both sessions have their copies when the first wave falls due: the
        # one that still writes may end without its answer, and the session that finishes its files would wait
        # for the settling. So the copy is kept whenever the first settling is not the round's last (it was
        # kept only for a session that had not asked for its own), and it goes with the round.
        found = self.design(waves=True, together=False, later=["more"])
        self.assertEqual((found["kept"], found["left"]), (1, False))
        self.assertEqual((found["accepted"], found["rejected"]),
                         (["test_export.py", "test_twice.py"], [("test_nothing.py", 1, "no_behavioral_knockout_failure")]))

    def test_a_designer_that_ends_while_the_round_s_copy_is_made_is_of_the_first_wave(self):
        # Two leaves, a worker for each. The round's first settling falls due when the designer of extra has
        # ended, and the round keeps its copy of the tree, which takes a copy's time. The designer of more
        # answers when that copy has begun, and the copy is made when its session has ended: its files are
        # tried with the file of extra, in one trial, since a wave's leaves are chosen when the settling has
        # the tree. (Chosen before the copy, they waited for the whole trial of the first wave and were tried
        # in a wave of their own: two trials where one does.)
        found = self.design(waves=True, together=False, later=["more"], during="more")
        self.assertEqual((found["late"], found["kept"], found["left"]), ([], 1, False))
        self.assertEqual([(name, files) for name, _, files, _ in found["trials"]],
                         [("baseline-1.json", ["test_export.py", "test_nothing.py", "test_twice.py"])])
        self.assertEqual(found["stages"], [("designers", 1, {"leaves": 2, "sessions": 2}), ("trial", 1, {"files": 3})])
        self.assertEqual((found["accepted"], found["rejected"], found["failures"]),
                         (["test_export.py", "test_twice.py"], [("test_nothing.py", 1, "no_behavioral_knockout_failure")], []))

    def test_no_copy_of_the_tree_is_kept_once_no_session_may_start(self):
        # One worker for two leaves, and the time rounds start in is over when the first session has ended. The
        # second session has not asked for its copy when the round's first settling is due (its worker has it,
        # and it has not got past its first question for the time): it will not start, and a copy of the tree
        # kept for it would be made, waited for by the settling, and removed unread.
        found = self.design(waves=True, together=False, workers=1, over=True)
        self.assertEqual(found["kept"], 0)
        # Nor where a round's first settling is its last (one leaf, one session): no session is left to start.
        alone = self.design(waves=True, together=False, targets=("extra",))
        self.assertEqual((alone["kept"], alone["accepted"]), (0, ["test_export.py"]))
        self.assertEqual([entry["leaf"] for entry in found["sessions"]], ["extra"])
        self.assertEqual((found["accepted"], found["rejected"], found["failures"]),
                         ([], [("test_export.py", 1, "design_deadline")],
                          [{"round": 1, "capability": "more", "status": "design_deadline"}]))

    def test_a_session_that_waited_for_a_settling_has_the_time_that_is_left_when_it_starts(self):
        # Where no copy of the tree can be kept for the round (no room: the one case in which a session still
        # waits for a settling). The designer of more ends without its answer while the first wave is tried, and
        # left a file: the session that finishes it copies the tree once that settling has ended. The settling
        # takes 300 s of the 600 s in which rounds may start. The session is told, and given, what is left
        # then, not what was left when it was asked for.
        files = {"extra": FILES["extra"], "more": {"test_twice.py": FILES["more"]["test_twice.py"]}}
        found = self.design(waves=True, together=False, later=["more"], files=files, stops=["more"], shift=300, room=False)
        self.assertEqual((found["kept"], found["left"]), (1, False))  # asked for, and not made
        first, stopped, finished = found["sessions"]
        self.assertEqual([(entry["leaf"], entry["drafts"]) for entry in found["sessions"]],
                         [("extra", []), ("more", []), ("more", [FOLDER + "more/test_twice.py"])])
        self.assertGreater(stopped["session_seconds"], 300)
        self.assertLessEqual(finished["session_seconds"], 300)
        # ... and given: the limit its runner has is the one it is told.
        self.assertEqual((int(found["limits"]["finish"]), found["limits"]["more"] > 300),
                         (finished["session_seconds"], True))
        # Its file is tried in a wave of its own and accepted, as the file of any session is.
        self.assertEqual([files for _, _, files, _ in found["trials"]], [["test_export.py"], ["test_twice.py"]])
        self.assertEqual((found["accepted"], found["rejected"]), (["test_export.py", "test_twice.py"], []))
        self.assertEqual(found["failures"], [{"round": 1, "capability": "more", "status": "failed", "drafts": 1}])

    def test_no_session_starts_once_the_time_rounds_start_in_is_over_also_one_that_waited_for_a_settling(self):
        # The same (no copy of the tree can be kept), and the settling ends after the time in which rounds may
        # start: the session that was to
        # finish the file is not started, as one is not that would be asked for only then.
        files = {"extra": FILES["extra"], "more": {"test_twice.py": FILES["more"]["test_twice.py"]}}
        found = self.design(waves=True, together=False, later=["more"], files=files, stops=["more"], shift=700, room=False)
        self.assertEqual([(entry["leaf"], entry["drafts"]) for entry in found["sessions"]], [("extra", []), ("more", [])])
        self.assertEqual((found["accepted"], found["rejected"]), (["test_export.py"], []))
        self.assertEqual(found["failures"], [{"round": 1, "capability": "more", "status": "failed"}])

    def test_the_accepted_files_run_once_more_together_only_where_that_is_asked(self):
        # A file was refused beside accepted ones: such a design ran them again together, as committed (final).
        again = self.design()
        self.assertEqual([(name, label) for name, label, *_ in again["trials"]],
                         [("baseline-1.json", 1), ("baseline-final-1.json", "final")])
        kept = self.design(together=False)
        self.assertEqual([(name, label) for name, label, *_ in kept["trials"]], [("baseline-1.json", 1)])
        self.assertEqual(kept["accepted"], again["accepted"])

    def test_a_job_asks_for_both_in_parallel_mode_with_widen(self):
        wide = {"strategy": {"parallel": {"enabled": True, "widen": True}}}
        self.assertTrue(execution._freeze_wide(wide))
        for config in ({}, {"strategy": {}}, {"strategy": {"parallel": {"enabled": True, "widen": False}}},
                       {"strategy": {"parallel": {"enabled": False, "widen": True}}}):
            self.assertFalse(execution._freeze_wide(config))


class Stop(BaseException):
    """What leaves a design as a worker's stop does: raised once, in the main thread, wherever that is."""


class WithoutWavesTests(unittest.TestCase):
    """A design WITHOUT waves that is left while sessions of its round still wait for a worker: they are not
    started, as they never were. (The round of such a design is the lines it always had: its sessions through
    Executor.map, which cancels what it has not yielded when it is left, and what follows them when the pool is
    closed. For a while every design ran the round of a design with waves, which submits its sessions one by
    one and waits for them: left by a stop or by a session's error, it started every queued session, each for
    a designer's whole time, before the stop or the error left the design.)

    Three leaves, one session at a time, and stand-ins for the sessions that are ordered by what happens: a
    session that runs when the round is left ends only when the round's pool is being closed, which is after
    the round was left and what it cancels was cancelled."""

    LEAVES = ("first", "second", "third")

    def design(self, first):
        """One round; ``first``: what the first session's stand-in does when a runner is asked for it (it may
        raise). Returns the leaves a runner was asked for, in that order, and what the call was left by."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "repo"
            for name, text in {"core.py": "def run(value):\n    return value\n", "tests/run_one.py": RUN_ONE,
                               **{leaf + ".py": "def name(value):\n    return str(value)\n" for leaf in self.LEAVES}}.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)
            for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            manifest = build_agent_knowledge(root, {
                "schema_version": 1, "name": "Fixture", "goal": "Design", "capabilities": [
                    {"id": "app", "label": "App", "parent": None, "required": True},
                    {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                    *({"id": leaf, "label": leaf.title(), "parent": "app", "paths": [leaf + ".py"]} for leaf in self.LEAVES)],
                "checks": [{"name": "core-output", "capabilities": ["core"], "compare": "output",
                            "argv": [sys.executable, "-B", "-c", "from core import run; print(run(3))"]}]})["manifest"]
            template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                        "env": {"PYTHONPATH": "."}}
            _, commit, state, identity = leaf_test_design._setup(root, "HEAD", base / "state", "tests")
            tree = leaf_test_design._private_repository(root, commit, state / "tree")
            runner = effort_runner.normalize_runner_config({"runner_argv": [sys.executable, "-B", "-c", "pass", "{result_path}"]})
            entered, closing = [], threading.Event()

            class Pool(ThreadPoolExecutor):
                def shutdown(self, wait=True, **more):
                    closing.set()  # the round was left (or has ended): what it cancels is cancelled by now
                    return super().shutdown(wait=wait, **more)

            def run(role, tree, prompt, payload, schema, directory, *arguments, **options):
                leaf = Path(directory).name
                entered.append(leaf)
                if leaf == "first":
                    first()
                closing.wait(30)  # a session that runs ends as it ends: here, when the round's pool is being closed
                return {"status": "design_deadline"}
            left = None
            with patch.object(leaf_test_design, "_run", run), patch.object(leaf_test_design, "ThreadPoolExecutor", Pool):
                try:
                    leaf_test_design.design_tests(
                        tree, commit, plan_capabilities(tree, manifest, excluded=[]), list(self.LEAVES),
                        validate_policy({**POLICY, "runner_workers": 1}), leaf_test_design._template(template), state,
                        identity, runner, None, 1, time.time() + 600)
                except BaseException as error:  # noqa: BLE001 (what leaves the design is what the test is about)
                    left = error
            return entered, left

    def test_a_stop_while_the_first_session_runs_starts_no_session_that_waited_for_the_worker(self):
        def stopped(*_):
            raise Stop("the worker is stopped")
        before = signal.signal(signal.SIGUSR1, stopped)
        self.addCleanup(signal.signal, signal.SIGUSR1, before)
        # The stop is raised in the main thread while the first session runs, as a worker's own signal raises it.
        entered, left = self.design(lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1))
        self.assertEqual((entered, type(left)), (["first"], Stop))

    def test_a_session_s_error_starts_no_session_beyond_the_one_its_worker_took(self):
        def fails():
            raise OSError(28, "No space left on device")
        entered, left = self.design(fails)
        # The worker may have taken the second session before the round read the first one's error (it had, on
        # every machine so far); the third is never started, and the error leaves the design.
        self.assertEqual((entered[0], "third" in entered, type(left)), ("first", False, OSError))


if __name__ == "__main__":
    unittest.main()
