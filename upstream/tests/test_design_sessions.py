# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A design step that is taken again does not run a session again that an earlier attempt completed.

A job's design step keeps nothing unless it returns: one that is interrupted (its worker is
stopped, the compute node its trials need cannot be used) is taken again from nothing, in a
directory of its own. Before, every designer and reviewer session then ran again with exactly the
inputs it had the first time (in one job 60 designer and 30 reviewer sessions, after 268 minutes of
the first attempt), while their answers and files lay in the first attempt's directory.

Now every session of a job's design call has a key, one digest of everything it reads, written
beside it when it starts, and a session whose key is that of a session an earlier call of the step
completed takes that one's answer and files and starts no runner (nanolize.design_sessions,
leaf_test_design._run). Only a call that did not end is such a source, only a session that
completed with its role's full time is taken, only once, and trials always run again. A call that
wrote its record ends the calls it took from, once the record is written, and a call that left on
an error ends itself and those it could take from, unless the error is known to be the machine's
or the job's own doing: a stop of the worker, the loss of the node the job is bound to, an
interrupt and an error of the machine leave a call what the next one takes from. A job whose
design was never interrupted reads no key and copies nothing.
"""
import errno
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_check_executor_requests as requests
import test_leaf_test_design as design
import test_next_freeze as next_freeze
import test_regressions_freeze as frozen

from nanolize import design_sessions, effort_runner, execution, leaf_test_design, records
from nanolize.check_executor import CheckExecutorUnavailable
from nanolize.job_tools import freeze, invoke
from nanolize.strategies import advice

LEAF = "tests/nanolize_contracts/extra/"  # the directory of leaf extra's designed files
# One scripted runner for both roles (a job starts them with one command). It logs what it was asked. A designer
# of leaf extra leaves its file in its workspace and lists it without the text; a reviewer accepts what it is
# given. A file ``fail`` in the flags directory ends the next session without an answer, ``sleep`` keeps it until
# the harness stops it at its limit, ``invalid`` has it answer what the schema refuses, ``usage`` has it report
# the tokens it used, and ``extra`` has a designer write other things beside its file.
RUNNER = """import json, os, sys
result, log, flags = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
def flag(name):
    path = os.path.join(flags, name)
    if not os.path.exists(path): return False
    os.unlink(path); return True
with open(log, "a") as stream:
    stream.write(json.dumps({"role": "designer" if "leaf" in payload else "reviewer", "payload": payload}) + "\\n")
if flag("fail"): sys.exit(3)
if flag("sleep"):
    import time
    time.sleep(120)
if flag("usage"):
    print(json.dumps({"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls", "complete": True,
                      "usage": {"input_tokens": 100, "output_tokens": 20}}), flush=True)
if flag("invalid"):
    open(result, "w").write(json.dumps({"unknown": 1})); sys.exit(0)
if "leaf" not in payload:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]}
elif payload["leaf"]["id"] != "extra":
    answer = {"tests": []}
else:
    directory = payload["directory"]
    os.makedirs(directory, exist_ok=True)
    with open(directory + "test_export.py", "w") as stream: stream.write(%(test)r)
    if flag("extra"):
        os.makedirs("tests/nanolize_contracts/other", exist_ok=True)
        open("tests/nanolize_contracts/other/test_other.py", "w").write("OTHER = 1\\n")
        open("core.py", "a").write("# changed by the session\\n")
        os.symlink("test_export.py", directory + "test_link.py")
        os.makedirs(directory + "below", exist_ok=True)
        open(directory + "below/test_deep.py", "w").write("DEEP = 1\\n")
    answer = {"tests": [{"path": directory + "test_export.py", "features": [], "knowledge_ids": []}]}
open(result, "w").write(json.dumps(answer))
""" % {"test": design.JOB_TEST}
GONE = CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")  # what an unusable node raises
FULL = OSError(errno.ENOSPC, "No space left on device")  # what a full disk raises


def logged(log):
    """The role of every session a runner was started for, in order."""
    return [json.loads(line)["role"] for line in log.read_text().splitlines()] if log.exists() else []


class JobTests(frozen.DesignJob):
    """A controller job whose leaf extra has no valid test: one designer session and one reviewer session."""

    def repository(self, test=design.JOB_TEST):
        super().repository(test)
        self.log, self.flags = self.base / "sessions.log", self.base / "flags"
        self.flags.mkdir()
        (self.base / "facts.py").write_text(RUNNER)
        self.writer = [sys.executable, "-B", str(self.base / "facts.py"), "{result_path}", str(self.log), str(self.flags)]

    def job(self, key, policy=None, **config):
        """A job of the fixture's repository up to its design step: its configuration and directory.
        ``policy``: what its leaf test policy holds beside the fixture's."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": next_freeze.PASS},
                                     check_validation={**design.POLICY, "strict": False, "runner_argv": self.writer,
                                                       "budget_seconds": 1200, **(policy or {})})
        with patch.object(controller, "_launch"):
            job = controller.submit({**self.selection(controller), "excluded": []}, key)
        saved, directory = {**json.loads(self.private(job, "config.json").read_text()), **config}, self.private(job, "")
        for name in freeze.NEXT_ORDER[:2]:
            self.step(saved, name)
        return saved, directory

    def step(self, config, name):
        """A step of the job's own mainline."""
        result = invoke(config, name, caller=advice.CALLER)
        self.assertNotEqual(result["outcome"], "blocked", result)
        return result

    def accepted(self, directory):
        """What a design accepted: each file's leaf, path and text as committed on the original."""
        return [(test["capability"], test["path"], (directory / freeze.ORIGINAL / test["path"]).read_text())
                for test in self.designed(directory)["accepted"]]

    def codes(self, directory):
        return [code for event in json.loads((directory / "public.json").read_text())["events"]
                for code in event.get("codes", [])]

    def test_a_design_interrupted_after_its_first_round_is_taken_again_without_the_sessions_that_completed(self):
        self.repository()
        # The job as it designs when nothing interrupts it: one designer, one reviewer, one file.
        plain, whole = self.job("plain")
        with patch.object(design_sessions, "_read", side_effect=AssertionError("a key or a receipt was read")), \
                patch.object(design_sessions, "_taken", side_effect=AssertionError("a session was taken over")):
            first = self.step(plain, "design_leaf_tests")
        self.assertEqual(logged(self.log), ["designer", "reviewer"])
        self.assertEqual([(leaf, path) for leaf, path, _ in self.accepted(whole)], [("extra", LEAF + "test_export.py")])
        # It says nothing of sessions taken over, and each of its sessions has its key beside it.
        self.assertNotIn("sessions_taken_over", self.designed(whole))
        self.assertNotIn("design_sessions_taken_over", self.codes(whole))
        self.assertEqual(sorted(str(path.relative_to(whole / "design")) for path in (whole / "design").rglob(
            design_sessions.KEY) if "workspace" not in path.parts and "tree" not in path.parts),
            ["review/session.json", "round-1/extra/session.json"])
        self.log.unlink()
        # The same job as the main job of a pair, whose node cannot be used in the trial of its first round.
        config, directory = self.job("interrupted", pair=requests.BoundTests.MAIN)
        with patch.object(leaf_test_design, "_trial", side_effect=GONE), self.assertRaises(CheckExecutorUnavailable):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(logged(self.log), ["designer"])
        self.assertFalse((directory / "designed-tests.json").exists())
        self.assertFalse((directory / "design" / design_sessions.ENDED).exists())  # it did not end
        self.assertEqual(design_sessions._OPEN, {})  # and is open no longer, however it was left
        self.assertNotIn("design_taken_again", self.codes(directory))
        # Taken again: the designer's session is not run, its file is tried, reviewed and accepted as before.
        again = self.step(config, "design_leaf_tests")
        self.assertEqual(logged(self.log), ["designer", "reviewer"])
        self.assertEqual((again["outcome"], again["plan_changed"], again["committed"]), ("done", True, first["committed"]))
        self.assertEqual(self.accepted(directory), self.accepted(whole))
        # The call's own directory, as before, with the one session it started; the record and an event count both.
        self.assertEqual(again["sessions"], {"started": 1, "completed": 1, "failed": {}})
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 1, "ran": 1})
        self.assertEqual([code for code in self.codes(directory) if code.startswith("design_")
                          and code != "designed_tests_baseline"], ["design_taken_again", "design_sessions_taken_over"])
        taken = directory / "design" / "call-2" / "round-1" / "extra"
        receipt = json.loads((taken / "runner" / "run.json").read_text())
        self.assertEqual((receipt["status"], receipt["taken_over"]["from"], receipt["duration_seconds"]),
                         ("completed", str(directory / "design" / "round-1" / "extra"), 0.0))
        self.assertEqual(sorted(path.name for path in (taken / "runner").iterdir()), ["run.json"])  # no request was sent
        self.assertEqual(sorted(str(path.relative_to(taken / "workspace")) for path in (taken / "workspace").rglob("*")
                                if path.is_file()), [LEAF + "test_export.py"])
        # Both calls ended now, the one it took from with it (before: the interrupted one stayed a source, and
        # a design the job made later, which is no retake, took its answers over again).
        self.assertEqual([(place / design_sessions.ENDED).is_file()
                          for place in (directory / "design", directory / "design" / "call-2")], [True, True])
        self.assertEqual(design_sessions._OPEN, {})

    def interrupted(self, key, policy=None):
        """A job, as the main job of a pair, whose first attempt at its design lost its node in the trial."""
        self.repository()
        config, directory = self.job(key, policy, pair=requests.BoundTests.MAIN)
        with patch.object(leaf_test_design, "_trial", side_effect=GONE), self.assertRaises(CheckExecutorUnavailable):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(logged(self.log), ["designer"])
        return config, directory

    def test_a_design_that_stops_on_an_error_is_no_source_and_ends_the_attempt_it_took_from(self):
        config, directory = self.interrupted("stopped")
        # Taken again, the trial raises what the design ends on (design_stopped): it had taken the designer's
        # answer over, which may be what it stopped on.
        with patch.object(leaf_test_design, "_trial", side_effect=ValueError("what the design was given")):
            second = invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual((second["outcome"], second["reason"], logged(self.log)), ("not_run", "design_stopped", ["designer"]))
        places = (directory / "design", directory / "design" / "call-2")
        self.assertEqual([json.loads((place / design_sessions.ENDED).read_text())["stopped"] for place in places],
                         [True, True])
        # So the call after it asks its designer again, and says nothing of sessions taken over.
        third = self.step(config, "design_leaf_tests")
        self.assertEqual((third["outcome"], logged(self.log)), ("done", ["designer", "designer", "reviewer"]))
        self.assertEqual(third["sessions"], {"started": 2, "completed": 2, "failed": {}})
        self.assertNotIn("sessions_taken_over", self.designed(directory))

    def test_a_design_that_leaves_on_any_other_error_is_ended_too_and_not_taken_again_with_the_same_answer(self):
        # Before: only the errors the design names ended a call. One that crashed while it read an answer (a
        # KeyError) stayed a source, the step was taken again with the same answer and crashed again, each time.
        self.repository()
        config, directory = self.job("crashed")
        for attempt, place in enumerate((directory / "design", directory / "design" / "call-2"), 1):
            with patch.object(leaf_test_design, "_trial", side_effect=KeyError("what an answer held")), \
                    self.assertRaises(KeyError):
                invoke(config, "design_leaf_tests", caller=advice.CALLER)
            self.assertEqual(logged(self.log), ["designer"] * attempt)  # asked again, not taken over
            self.assertEqual(json.loads((place / design_sessions.ENDED).read_text())["stopped"], True)
            self.assertEqual(design_sessions._OPEN, {})
        self.assertFalse((directory / "designed-tests.json").exists())
        # So is one that crashed on what was answered once every session had completed, outside the design's own
        # handling: a value of another type where the record is put together.
        self.log.unlink()
        config, directory = self.job("typed")
        with patch.object(execution, "_performance_designed", side_effect=TypeError("what an answer held")), \
                self.assertRaises(TypeError):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(json.loads((directory / "design" / design_sessions.ENDED).read_text())["stopped"], True)
        self.step(config, "design_leaf_tests")
        self.assertEqual(logged(self.log), ["designer", "reviewer"] * 2)
        self.assertNotIn("sessions_taken_over", self.designed(directory))

    def test_a_design_that_leaves_by_an_error_of_any_class_an_answer_may_cause_is_ended(self):
        # Before: a list named the classes an answer can cause (a KeyError, a TypeError and their like). A call
        # that crashed on an answer with any other class stayed a source: the step taken again took the same
        # answer and left the same way, at every resume.
        self.repository()
        for key, where, fault, started in (
                ("unbound", (leaf_test_design, "_trial"), NameError("name 'verdict' is not defined"), ["designer"]),
                ("pattern", (leaf_test_design, "_trial"), re.error("unterminated character set"), ["designer"]),
                ("runtime", (execution, "_performance_designed"), RuntimeError("dictionary changed size during iteration"),
                 ["designer", "reviewer"]),
                ("iterator", (execution, "_performance_designed"), StopIteration(), ["designer", "reviewer"]),
                ("process", (execution, "_save_design"), subprocess.CalledProcessError(1, ["git"]), ["designer", "reviewer"]),
                # The loss of a compute node in a job that is bound to none, outside the design's own handling.
                ("node", (execution, "_performance_designed"), GONE, ["designer", "reviewer"])):
            with self.subTest(key):
                config, directory = self.job(key)
                with patch.object(*where, side_effect=fault), self.assertRaises(type(fault)):
                    invoke(config, "design_leaf_tests", caller=advice.CALLER)
                self.assertEqual(logged(self.log), started)
                self.assertEqual(json.loads((directory / "design" / design_sessions.ENDED).read_text())["stopped"], True)
                self.assertEqual(design_sessions._OPEN, {})
                self.log.unlink()
        # The step again asks its designer and its reviewer, and says nothing of sessions taken over.
        again = self.step(config, "design_leaf_tests")
        self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))
        self.assertNotIn("sessions_taken_over", self.designed(directory))

    def test_an_error_of_the_machine_after_the_sessions_leaves_the_call_a_source(self):
        # Before: every exception but a stop of the worker ended the call as stopped, and a record that could not
        # be written ended it before it was tried. A design whose sessions had all completed and whose
        # bookkeeping then met a full disk was run again from nothing, with another cause than the recorded one.
        self.repository()
        for key, where, fault, bound in (
                ("room", (execution, "_performance_designed"), FULL, {}),  # after the sessions, before the record
                ("record", (execution, "_save_design"), FULL, {}),  # while the record is written
                # An error of the machine that is a ValueError too: the machine's.
                ("stream", (execution, "_performance_designed"), io.UnsupportedOperation("not writable"), {}),
                # The loss of the compute node the job is bound to, outside the design's own handling.
                ("node", (execution, "_performance_designed"), GONE, {"pair": requests.BoundTests.MAIN})):
            with self.subTest(key):
                config, directory = self.job(key, **bound)
                with patch.object(*where, side_effect=fault), self.assertRaises(type(fault)):
                    invoke(config, "design_leaf_tests", caller=advice.CALLER)
                self.assertEqual(logged(self.log), ["designer", "reviewer"])
                self.assertFalse((directory / "design" / design_sessions.ENDED).exists())
                self.assertFalse((directory / "designed-tests.json").exists())
                self.assertEqual(design_sessions._OPEN, {})
                again = self.step(config, "design_leaf_tests")
                self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))  # none ran again
                self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 2, "ran": 0})
                self.assertEqual([(place / design_sessions.ENDED).is_file()
                                  for place in (directory / "design", directory / "design" / "call-2")], [True, True])
                self.log.unlink()

    def test_a_retake_that_cannot_write_its_record_ends_neither_itself_nor_the_attempt_it_took_from(self):
        # Before: a call ended itself, and the attempts it had taken from, before it wrote its record. The
        # retake that met a full disk there left nothing to take from, and the third attempt ran every session.
        self.repository()
        config, directory = self.job("thrice", pair=requests.BoundTests.MAIN)
        review = leaf_test_design._review

        def reviewed_then_gone(*arguments, **named):
            review(*arguments, **named)
            raise GONE
        with patch.object(leaf_test_design, "_review", side_effect=reviewed_then_gone), \
                self.assertRaises(CheckExecutorUnavailable):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(logged(self.log), ["designer", "reviewer"])
        with patch.object(execution, "_save_design", side_effect=FULL), self.assertRaises(OSError):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        places = [directory / "design", directory / "design" / "call-2", directory / "design" / "call-3"]
        self.assertEqual([(place / design_sessions.ENDED).exists() for place in places[:2]], [False, False])
        self.assertFalse((directory / "designed-tests.json").exists())
        third = self.step(config, "design_leaf_tests")
        self.assertEqual((third["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 2, "ran": 0})
        self.assertEqual([(place / design_sessions.ENDED).is_file() for place in places], [True] * 3)

    def test_a_design_that_stops_on_an_error_of_the_machine_stays_a_source(self):
        # The trial meets a full disk: the design ends as design_stopped, as it always did, and no answer caused
        # that. What its designer answered is what a later call of the step takes (before: it was asked again).
        self.repository()
        config, directory = self.job("full")
        with patch.object(leaf_test_design, "_trial", side_effect=FULL):
            first = invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual((first["outcome"], first["reason"], logged(self.log)), ("not_run", "design_stopped", ["designer"]))
        self.assertFalse((directory / "design" / design_sessions.ENDED).exists())
        self.assertEqual(design_sessions._OPEN, {})
        again = self.step(config, "design_leaf_tests")
        self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 1, "ran": 1})

    def test_a_stop_a_hold_and_an_interrupt_leave_the_call_a_source(self):
        # A job that is bound to no node: what the worker's own stop, a hold and an interrupt of the process
        # leave is what the step taken again takes from.
        self.repository()
        for key, fault in (("stopped", execution.JobStopped("The owner stopped the job")),
                           ("held", execution.JobHeld("The owner holds the job")), ("interrupt", KeyboardInterrupt())):
            with self.subTest(key):
                config, directory = self.job(key)
                with patch.object(leaf_test_design, "_trial", side_effect=fault), self.assertRaises(type(fault)):
                    invoke(config, "design_leaf_tests", caller=advice.CALLER)
                self.assertEqual(logged(self.log), ["designer"])
                self.assertFalse((directory / "design" / design_sessions.ENDED).exists())
                self.assertEqual(design_sessions._OPEN, {})
                again = self.step(config, "design_leaf_tests")
                self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))
                self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 1, "ran": 1})
                self.log.unlink()

    def test_a_reviewer_the_designs_window_cut_short_is_not_taken_over(self):
        # The job has fifty minutes left: its designer, given ten, has its whole time; its reviewer, whose time
        # is thirty, is told less (the design ends with half of what is left). What that reviewer answered is
        # run for again, and the designer's answer is taken.
        self.repository()
        config, directory = self.job("reviewed", {"designer_seconds": 600}, pair=requests.BoundTests.MAIN,
                                     deadline_epoch=time.time() + 3000)
        review = leaf_test_design._review

        def reviewed_then_gone(*arguments, **named):
            review(*arguments, **named)
            raise GONE
        with patch.object(leaf_test_design, "_review", side_effect=reviewed_then_gone), \
                self.assertRaises(CheckExecutorUnavailable):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(logged(self.log), ["designer", "reviewer"])
        keys = {name: json.loads((directory / "design" / name / design_sessions.KEY).read_text())
                for name in ("round-1/extra", "review")}
        self.assertEqual({name: key.get("limited") for name, key in keys.items()}, {"round-1/extra": None, "review": True})
        again = self.step(config, "design_leaf_tests")
        self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "reviewer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 1, "ran": 1})

    def test_a_third_attempt_takes_from_both_attempts_that_did_not_end(self):
        config, directory = self.interrupted("twice")
        review = leaf_test_design._review

        def reviewed_then_gone(*arguments, **named):
            review(*arguments, **named)
            raise GONE
        # The second attempt takes the designer's session over, runs its reviewer and loses its node after it.
        with patch.object(leaf_test_design, "_review", side_effect=reviewed_then_gone), \
                self.assertRaises(CheckExecutorUnavailable):
            invoke(config, "design_leaf_tests", caller=advice.CALLER)
        self.assertEqual(logged(self.log), ["designer", "reviewer"])
        places = [directory / "design", directory / "design" / "call-2", directory / "design" / "call-3"]
        self.assertEqual(execution._design_before(directory, places[2]), places[:2])
        self.assertEqual([execution._design_before(directory, place) for place in places[:2]], [[], places[:1]])
        # The third takes the designer's from the first and the reviewer's from the second: no runner starts.
        third = self.step(config, "design_leaf_tests")
        self.assertEqual((third["outcome"], logged(self.log)), ("done", ["designer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 2, "ran": 0})
        self.assertNotIn("sessions", third)  # it started none
        taken = [json.loads((places[2] / name / "runner" / "run.json").read_text())["taken_over"]["from"]
                 for name in ("round-1/extra", "review")]
        self.assertEqual(taken, [str(places[0] / "round-1" / "extra"), str(places[1] / "review")])
        self.assertEqual([(place / design_sessions.ENDED).is_file() for place in places], [True] * 3)

    def test_sessions_the_designs_window_cut_short_are_not_taken_over(self):
        # The owner gives a designer four hours and the job has four in all: rounds start in a third of them,
        # so every designer is told less than its full time. What such a session answered is run for again.
        config, directory = self.interrupted("short", {"designer_seconds": 14400})
        first = directory / "design" / "round-1" / "extra"
        self.assertIs(json.loads((first / design_sessions.KEY).read_text())["limited"], True)
        again = self.step(config, "design_leaf_tests")
        self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "designer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 0, "ran": 2})

    def test_an_attempt_for_other_targets_takes_nothing_over(self):
        config, directory = self.interrupted("targets")
        # The same step for the leaves it is named: other targets, so another design, whatever its sessions read.
        again = invoke(config, "design_leaf_tests", {"leaves": ["extra"]}, caller=advice.CALLER)
        self.assertEqual((again["outcome"], logged(self.log)), ("done", ["designer", "designer", "reviewer"]))
        self.assertEqual(self.designed(directory)["sessions_taken_over"], {"taken_over": 0, "ran": 2})
        self.assertNotIn("design_taken_again", self.codes(directory))
        # The attempt it could have taken from stays one that did not end: the call that takes the whole step
        # again may still take from it.
        self.assertFalse((directory / "design" / design_sessions.ENDED).exists())


class LeftTests(unittest.TestCase):
    """Which exceptions leave a design call a source when it leaves by them (execution._interrupted)."""

    def test_only_what_is_the_machines_or_the_jobs_own_doing_leaves_a_call_a_source(self):
        single, bound = {"job_id": "a" * 32}, {"job_id": "a" * 32, "pair": requests.BoundTests.MAIN}
        own = (FULL, FileNotFoundError(errno.ENOENT, "No such file"), io.UnsupportedOperation("not writable"),
               TimeoutError("timed out"), execution.JobStopped("stopped"), execution.JobHeld("held"),
               execution.JobAlreadyTerminal("terminal"), execution.ResourceTrackingFailed("no tracking"))
        other = (KeyError("leaf"), IndexError("list index out of range"), TypeError("not a mapping"),
                 AttributeError("'list' object has no attribute 'get'"), ValueError("not a number"),
                 json.JSONDecodeError("Expecting value", "", 0), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
                 ZeroDivisionError("division by zero"), AssertionError("two verdicts for one path"),
                 RecursionError("maximum recursion depth exceeded"), SyntaxError("invalid syntax"),
                 re.error("unterminated character set"), NameError("name 'verdict' is not defined"),
                 UnboundLocalError("local variable referenced before assignment"), ImportError("No module named 'x'"),
                 StopIteration(), RuntimeError("generator raised StopIteration"), MemoryError(),
                 subprocess.TimeoutExpired(["git"], 120), subprocess.CalledProcessError(1, ["git"]))
        for config in (single, bound):
            self.assertEqual([type(error).__name__ for error in own if not execution._interrupted(error, config)], [])
            self.assertEqual([type(error).__name__ for error in other if execution._interrupted(error, config)], [])
        # The loss of a compute node is the job's own doing only where the job is bound to one.
        self.assertEqual((execution._interrupted(GONE, bound), execution._interrupted(GONE, single)), (True, False))


class ReadsTests(unittest.TestCase):
    """What a job gives every session of a design call (execution._design_reads): the job's side of a key."""

    def test_the_jobs_side_of_a_key_changes_with_each_thing_the_job_gives_its_sessions(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        job = Path(temporary.name)
        config = {"job_dir": str(job), "runtime": {"version": "1", "digest": "d"}}
        plan = {"git_head": "0" * 40, "capabilities": [{"id": "extra"}], "checks": {"retained": []}}
        policy, targets = {"design": True}, {"missing": ["extra"], "leaves": None}
        reads = execution._design_reads(config, plan, policy, targets)
        self.assertEqual(reads, {"original": "0" * 40, "plan": execution.scoped.plan_digest(plan), "policy": policy,
                                 "original_environment": 0, "runtime": config["runtime"], "targets": targets})
        others = [execution._design_reads(config, {**plan, "git_head": "1" * 40}, policy, targets),
                  execution._design_reads(config, {**plan, "capabilities": []}, policy, targets),
                  execution._design_reads(config, plan, {"design": True, "strict": True}, targets),
                  execution._design_reads(config, plan, policy, {**targets, "leaves": ["extra"]}),
                  execution._design_reads(config, plan, policy, {**targets, "missing": []}),
                  execution._design_reads({**config, "runtime": {"version": "2", "digest": "d"}}, plan, policy, targets)]
        # The original prepared again between two attempts: the binaries its build left, which a designer's
        # drafts run with, may be others.
        execution._save(job / execution.stages.STATE, {**execution.stages.initial_state(),
                                                       "run": {"original_environment_revision": 1}})
        others.append(execution._design_reads(config, plan, policy, targets))
        self.assertEqual(others[-1]["original_environment"], 1)
        self.assertEqual(len({records.digest(item) for item in (reads, *others)}), len(others) + 1)
        # A plan no digest can be made of gives no key at all: the call's sessions run, and none is a source.
        self.assertIsNone(execution._design_reads(config, {**plan, "capabilities": {object()}}, policy, targets))
        call = design_sessions.Call(job / "design", None, [job])
        self.assertEqual((call.context, call.sources), (None, []))
        self.assertIsNone(call.key("test_designer", job, "prompt", {}, {"type": "object"}, None, None))


class Sessions(unittest.TestCase):
    """leaf_test_design._run in the directories of design calls, with the scripted runner and a tree of its own."""
    CONTEXT = {"original": "0" * 40, "plan": "p", "policy": {"design": True}, "targets": {"missing": ["extra"]}}
    PROMPT = "Design tests for the leaf."

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.tree, self.log, self.flags = self.base / "tree", self.base / "sessions.log", self.base / "flags"
        for directory in (self.tree, self.flags):
            directory.mkdir()
        (self.tree / "core.py").write_text("VALUE = 1\n")
        (self.tree / "extra.py").write_text("def export(value):\n    return str(value)\n")
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.tree, check=True, capture_output=True)
        (self.base / "runner.py").write_text(RUNNER)
        self.payload = {"leaf": {"id": "extra", "label": "Extra"}, "directory": LEAF, "feedback": [], "drafts": [],
                        "session_seconds": 60}
        self.job = self.base / "job" / "design"
        self.job.parent.mkdir()
        self.addCleanup(lambda: [design_sessions.ended(place) for place in list(design_sessions._OPEN)])

    def config(self, **more):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.base / "runner.py"), "{result_path}", str(self.log), str(self.flags)],
            "run_timeout": 60, **more})

    def call(self, number=1, context=None):
        """Open the job's ``number``-th design call (the directories of those before it are its ``earlier``)."""
        places = [self.job, *[self.job / ("call-" + str(index)) for index in range(2, number + 1)]]
        places[-1].mkdir()
        return places[-1], design_sessions.opened(places[-1], context or self.CONTEXT, places[:-1])

    def run_session(self, where, role="test_designer", **changes):
        payload = {**self.payload, **changes.pop("payload", {})}
        return leaf_test_design._run(role, changes.pop("tree", self.tree), changes.pop("prompt", self.PROMPT), payload,
                                     changes.pop("schema", leaf_test_design.DESIGN_SCHEMA), where,
                                     changes.pop("config", self.config()), changes.pop("files", None))

    def flag(self, name):
        (self.flags / name).write_text("")


class TakeOverTests(Sessions):
    def test_a_completed_session_of_a_call_that_did_not_end_is_taken_over_once_by_a_session_of_the_same_key(self):
        first, _ = self.call()
        self.flag("extra")
        self.flag("usage")
        ran = self.run_session(first / "round-1" / "extra")
        self.assertEqual((ran["status"], logged(self.log)), ("completed", ["designer"]))
        self.assertNotIn("taken_over", ran)
        self.assertEqual((ran["usage"]["status"], ran["usage"]["total_tokens"]), ("complete", 120))
        # The call was interrupted (nothing ended it). The one that follows asks the same of the same tree; the
        # limit it tells the session follows the clock and is no part of what the session reads.
        second, call = self.call(2)
        where = second / "round-1" / "extra"
        taken = self.run_session(where, payload={"session_seconds": 7}, config=self.config(run_timeout=7))
        self.assertEqual(logged(self.log), ["designer"])  # no runner was started
        self.assertEqual((taken["status"], taken["result"]), ("completed", ran["result"]))
        self.assertEqual(taken["taken_over"], {"from": str(first / "round-1" / "extra"),
                                               "sha256": json.loads((where / design_sessions.KEY).read_text())["sha256"],
                                               "invocation_id": ran["invocation_id"],
                                               "duration_seconds": ran["duration_seconds"], "usage": ran["usage"]})
        # It used nothing here (the tokens the earlier session reported are that session's alone), and its
        # record is the receipt alone.
        self.assertEqual((taken["duration_seconds"], taken["usage"]["reason"], taken["usage"]["observed_turns"]),
                         (0.0, "taken_over", 0))
        self.assertEqual([taken["usage"][name] for name in ("input_tokens", "output_tokens", "total_tokens")], [0, 0, 0])
        self.assertEqual(taken["taken_over"]["usage"]["total_tokens"], 120)
        self.assertEqual(json.loads((where / "runner" / "run.json").read_text()), taken)
        self.assertEqual(sorted(path.name for path in (where / "runner").iterdir()), ["run.json"])
        # Its workspace holds what the design reads of a designer's session, the regular files directly in its
        # leaf's directory, and nothing else the earlier session wrote, changed or linked, nor the tree.
        self.assertEqual(sorted(str(path.relative_to(where / "workspace")) for path in (where / "workspace").rglob("*")
                                if not path.is_dir()), [LEAF + "test_export.py"])
        self.assertEqual(leaf_test_design._written(where / "workspace", LEAF + "test_export.py", "extra"), design.JOB_TEST)
        self.assertEqual(call.counts(), {"taken_over": 1, "ran": 0})
        # An earlier session is taken once: a second request of the same key is a second session.
        self.assertNotIn("taken_over", self.run_session(second / "round-2" / "extra"))
        self.assertEqual((logged(self.log), call.counts()), (["designer", "designer"], {"taken_over": 1, "ran": 1}))
        # A call that follows this one, interrupted too, takes from either: the session that ran, never the copy.
        third, later = self.call(3)
        self.assertEqual(sorted(str(path) for found in later.sessions.values() for path in found),
                         sorted(str(place / name / "extra") for place, name in ((first, "round-1"), (second, "round-2"))))

    def test_a_reviewers_session_gives_its_answer_and_no_file(self):
        first, _ = self.call()
        payload = {"tests": [{"path": LEAF + "test_export.py", "capability": "extra", "label": "Extra"}]}
        self.payload = payload
        ran = self.run_session(first / "review", role="test_reviewer", schema=leaf_test_design.REVIEW_SCHEMA)
        second, _ = self.call(2)
        taken = self.run_session(second / "review", role="test_reviewer", schema=leaf_test_design.REVIEW_SCHEMA)
        self.assertEqual((logged(self.log), taken["result"], taken["taken_over"]["from"]),
                         (["reviewer"], ran["result"], str(first / "review")))
        self.assertEqual(sorted(path.name for path in (second / "review").iterdir()), ["runner", design_sessions.KEY])
        # A designer's session of the same payload is another session: the role is part of the key.
        self.assertNotIn("taken_over", self.run_session(second / "other", schema=leaf_test_design.REVIEW_SCHEMA))

    def test_a_session_that_ended_any_other_way_than_completed_is_run_again(self):
        first, _ = self.call()
        self.flag("fail")
        self.assertEqual(self.run_session(first / "round-1" / "extra")["status"], "failed")
        self.flag("invalid")
        self.assertEqual(self.run_session(first / "round-2" / "extra")["status"], "invalid_result")
        self.flag("sleep")  # stopped by the harness at its limit, which is no part of the key
        self.assertEqual(self.run_session(first / "round-3" / "extra", config=self.config(run_timeout=1))["status"],
                         "timeout")
        self.assertEqual(len({json.loads((first / name / "extra" / design_sessions.KEY).read_text())["sha256"]
                              for name in ("round-1", "round-2", "round-3")}), 1)  # three sessions of one key
        second, call = self.call(2)
        self.assertEqual(call.sessions, {})
        self.assertNotIn("taken_over", self.run_session(second / "round-1" / "extra"))
        self.assertEqual(logged(self.log), ["designer"] * 4)
        # Nor one that left a process behind, wrote too much or was cancelled, whatever its record holds: only
        # ``completed`` is an answer that was read whole.
        receipt = second / "round-1" / "extra" / "runner" / "run.json"
        completed = json.loads(receipt.read_text())
        for status in ("timeout", "cleanup_pending", "output_limit", "cancelled"):
            receipt.write_text(json.dumps({**completed, "status": status}))
            self.assertEqual(self.call(3)[1].sessions, {}, status)
            (self.job / "call-3").rmdir()
        receipt.write_text(json.dumps(completed))
        self.assertEqual(len(self.call(3)[1].sessions), 1)

    def test_nothing_is_taken_from_a_call_that_ended_and_such_a_call_is_never_read(self):
        first, _ = self.call()
        self.run_session(first / "round-1" / "extra")
        self.assertIsNone(design_sessions.ended(first))  # it had no earlier call: it says nothing of sessions
        self.assertTrue((first / design_sessions.ENDED).is_file())
        with patch.object(design_sessions, "_read", side_effect=AssertionError("a key or a receipt was read")):
            second, call = self.call(2)
            self.assertNotIn("taken_over", self.run_session(second / "round-1" / "extra"))
        self.assertEqual((call.sources, call.counts(), logged(self.log)), ([], None, ["designer", "designer"]))
        # The second is interrupted. Should the third stop on an error, neither it nor the call it could take
        # from is a source again, whether it took a session or not: an answer it read may be what stopped it.
        third, call = self.call(3)
        self.assertNotIn("taken_over", self.run_session(third / "round-1" / "extra", payload={"feedback": ["other"]}))
        self.assertEqual(design_sessions.ended(third, stopped=True), {"taken_over": 0, "ran": 1})
        self.assertEqual([(place / design_sessions.ENDED).is_file() for place in (first, second, third)], [True] * 3)
        self.assertEqual(json.loads((second / design_sessions.ENDED).read_text())["stopped"], True)
        fourth, call = self.call(4)
        self.assertEqual((call.sources, call.sessions), ([], {}))
        self.assertNotIn("taken_over", self.run_session(fourth / "round-1" / "extra"))

    def test_a_session_that_had_less_than_its_full_time_is_no_source(self):
        # The key holds no time, so a session cut short by the design's closing window and one with the whole
        # time are one request. What the short one answered (often nothing) is not the long one's answer.
        limits = {"test_designer": 60.0, "test_reviewer": 600.0}
        first = self.job
        first.mkdir()
        design_sessions.opened(first, self.CONTEXT, [], limits)
        self.run_session(first / "round-1" / "extra", config=self.config(run_timeout=59))
        self.assertIs(json.loads((first / "round-1" / "extra" / design_sessions.KEY).read_text())["limited"], True)
        second = first / "call-2"
        second.mkdir()
        call = design_sessions.opened(second, self.CONTEXT, [first], limits)
        self.assertEqual((call.sessions, call.offered), ({}, 0))
        whole = self.run_session(second / "round-1" / "extra")  # the whole time: it runs, and is a source
        self.assertNotIn("taken_over", whole)
        self.assertNotIn("limited", json.loads((second / "round-1" / "extra" / design_sessions.KEY).read_text()))
        (first / "call-3").mkdir()
        third = design_sessions.opened(first / "call-3", self.CONTEXT, [first, second], limits)
        self.assertEqual([str(path) for found in third.sessions.values() for path in found],
                         [str(second / "round-1" / "extra")])
        # A session that is cut short itself may take the answer of one that had the whole time.
        self.assertIn("taken_over", self.run_session(first / "call-3" / "round-1" / "extra", config=self.config(run_timeout=5)))
        # A role whose full time is not known is never read as cut short.
        self.assertFalse(third._limited("test_other", self.config(run_timeout=1)))

    def test_a_call_that_writes_its_record_ends_the_calls_it_took_from_and_no_others(self):
        first, _ = self.call()
        self.run_session(first / "round-1" / "extra")
        # A call that took nothing (it asked something else) leaves the interrupted one a source.
        second, call = self.call(2)
        self.assertNotIn("taken_over", self.run_session(second / "round-1" / "extra", payload={"feedback": ["other"]}))
        self.assertEqual(design_sessions.ended(second), {"taken_over": 0, "ran": 1})
        self.assertEqual([(place / design_sessions.ENDED).exists() for place in (first, second)], [False, True])
        # One that took a session ends it with itself: the step has its result, and a later design is no retake.
        third, call = self.call(3)
        self.assertIn("taken_over", self.run_session(third / "round-1" / "extra"))
        self.assertEqual(design_sessions.ended(third), {"taken_over": 1, "ran": 0})
        self.assertEqual(json.loads((first / design_sessions.ENDED).read_text()), {"schema_version": 1, "stopped": False})
        fourth, later = self.call(4)
        self.assertEqual((later.sources, later.offered), ([], 0))
        self.assertNotIn("taken_over", self.run_session(fourth / "round-1" / "extra"))

    def test_a_call_that_was_left_is_open_no_longer_and_stays_a_source(self):
        first, call = self.call()
        self.run_session(first / "round-1" / "extra")
        self.assertIs(design_sessions.of(first / "round-2" / "extra"), call)
        design_sessions.left(first)
        design_sessions.left(first)  # however often
        self.assertEqual((design_sessions._OPEN, design_sessions.of(first / "round-2" / "extra")), ({}, None))
        self.assertFalse((first / design_sessions.ENDED).exists())
        self.assertIsNone(design_sessions.ended(first))  # nothing is open there to end
        self.assertEqual(self.call(2)[1].offered, 1)

    def test_a_design_outside_a_job_gets_no_key_and_runs_as_it_did(self):
        where = self.base / "state" / "round-1" / "extra"
        ran = self.run_session(where)
        self.assertEqual((ran["status"], logged(self.log)), ("completed", ["designer"]))
        self.assertEqual(sorted(path.name for path in where.iterdir()), ["runner", "workspace"])
        self.assertTrue((where / "workspace" / "core.py").is_file())  # the whole tree, as always

    def test_a_leaf_directory_reached_through_a_link_is_not_taken_over(self):
        first, _ = self.call()
        self.run_session(first / "round-1" / "extra")
        workspace = first / "round-1" / "extra" / "workspace"
        (workspace / "tests").rename(workspace / "moved")
        (workspace / "tests").symlink_to("moved", target_is_directory=True)
        second, call = self.call(2)
        ran = self.run_session(second / "round-1" / "extra")
        self.assertNotIn("taken_over", ran)
        self.assertEqual((logged(self.log), call.counts()), (["designer", "designer"], {"taken_over": 0, "ran": 1}))
        self.assertTrue((second / "round-1" / "extra" / "workspace" / "core.py").is_file())  # it ran in its own copy


class KeyTests(Sessions):
    """What a session's key holds: a session that reads anything else is another session."""

    def key(self, call, **changes):
        payload = {**self.payload, **changes.pop("payload", {})}
        return call.key(changes.pop("role", "test_designer"), changes.pop("tree", self.tree),
                        changes.pop("prompt", self.PROMPT), payload,
                        changes.pop("schema", leaf_test_design.DESIGN_SCHEMA), changes.pop("files", {"names.txt": "a\n"}),
                        changes.pop("config", self.config()))

    def test_the_key_changes_with_everything_a_session_reads_and_with_nothing_else(self):
        _, call = self.call()
        key = self.key(call)
        self.assertRegex(key, "^[0-9a-f]{64}$")
        # The limit a session is told and the limit it runs under follow the clock.
        self.assertEqual(self.key(call, payload={"session_seconds": 5}, config=self.config(run_timeout=5)), key)
        others = {
            "role": {"role": "test_reviewer"},
            "prompt": {"prompt": self.PROMPT + " Enter through the external contract."},
            "the feedback of an earlier round": {"payload": {"feedback": [{"path": LEAF + "test_export.py",
                                                                           "reasons": ["reviewer_veto", "weak"]}]}},
            "the names of the drafts": {"payload": {"drafts": [LEAF + "test_export.py"]}},
            "the text of a draft": {"files": {"names.txt": "a\n", LEAF + "test_export.py": "DRAFT = 1\n"}},
            "the external names file": {"files": {"names.txt": "a\nb\n"}},
            "no file": {"files": None},
            "schema": {"schema": leaf_test_design.PERFORMANCE_DESIGN_SCHEMA},
            "the runner's command": {"config": effort_runner.normalize_runner_config(
                {"runner_argv": [sys.executable, "-B", str(self.base / "another.py"), "{result_path}"]})},
            "the runner's limit on output": {"config": self.config(max_output_bytes=1024)},
            "a synthetic runner": {"config": self.config(synthetic=True)},
        }
        keys = {name: self.key(call, **change) for name, change in others.items()}
        self.assertEqual(len({key, *keys.values()}), len(others) + 1, keys)
        # What the job gives every session of the call: another original, plan, policy, target or nanolize.
        for name, value in (("original", "1" * 40), ("plan", "q"), ("policy", {"design": True, "strict": True}),
                            ("targets", {"missing": ["extra", "core"]}), ("runtime", {"version": "0", "digest": "d"})):
            with self.subTest(context=name):
                (self.job / "call-2").mkdir(exist_ok=True)
                other = design_sessions.opened(self.job / "call-2", {**self.CONTEXT, name: value}, [])
                self.assertNotEqual(self.key(other), key)
        # The tree: its tracked content, wherever the commit was made and whenever.
        again = design_sessions.opened(self.job / "call-2", self.CONTEXT, [])
        self.assertEqual(self.key(again), key)
        (self.tree / "core.py").write_text("VALUE = 2\n")
        self.assertIsNone(self.key(again))  # a tracked file differs from the commit: nothing names what is read
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "changed"],
                       cwd=self.tree, check=True, capture_output=True)
        changed = self.key(again)
        self.assertNotIn(changed, (None, key))
        (self.tree / "core.py").write_text("VALUE = 1\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "back"],
                       cwd=self.tree, check=True, capture_output=True)
        self.assertEqual(self.key(again), key)  # another commit of the same content
        self.assertIsNone(self.key(again, tree=self.base))  # no repository: no key

    def test_a_session_whose_payload_differs_runs_and_one_without_a_key_is_no_source(self):
        first, _ = self.call()
        self.run_session(first / "round-1" / "extra")
        (self.tree / "core.py").write_text("VALUE = 2\n")  # a run in the tree left a tracked file changed
        self.run_session(first / "round-2" / "extra")
        self.assertFalse((first / "round-2" / "extra" / design_sessions.KEY).exists())
        (self.tree / "core.py").write_text("VALUE = 1\n")
        second, call = self.call(2)
        self.assertEqual(len(call.sessions), 1)
        told = {"feedback": [{"path": LEAF + "test_export.py", "reasons": ["not_discriminative"]}]}
        self.assertNotIn("taken_over", self.run_session(second / "round-1" / "extra", payload=told))
        self.assertEqual((logged(self.log), call.counts()), (["designer"] * 3, {"taken_over": 0, "ran": 1}))
        self.assertTrue((second / "round-1" / "extra" / design_sessions.KEY).is_file())


if __name__ == "__main__":
    unittest.main()
