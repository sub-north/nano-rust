# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A step under limits is started through the verifier's launcher (step_launcher.py, verification._run_process).

The launcher is a small process between the verifier and the step's command. What the system counts for the
command is then the command's own (its largest resident set no longer starts from the verifier's), every process
of the step is the launcher's descendant whatever it did to its session, its parent or its environment, the
step's time is taken around the command alone, and the launcher looks at the step's processes and ends what is
left of it. What it says is its own: the step's command, which runs as the same account, can neither write the
launcher's record nor read the launcher, and the process runner takes one whole record of a launcher that ended by
itself with the exit status the record says. These tests start real processes, each bounded in number, and read
what the process runner says.
"""
import mmap
import os
import signal
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from nanolize import check_executor, check_sandbox, step_launcher, verification

PROC = Path("/proc/self/stat").exists() and os.name == "posix"
# Whether a check's command is started by a sandbox program on this machine (check_sandbox: one that is on PATH
# and can make a sandbox here). Under one, some ends read in that program's form, and the tests say which.
SANDBOXED = bool(check_sandbox.kind())
PYTHON = sys.executable
# A program that holds the megabytes it is told, each page written, and says so.
HOLDS = ("import sys\nheld = bytearray(int(sys.argv[1]) * 1024 * 1024)\nfor index in range(0, len(held), 4096):\n"
         "    held[index] = 1\nprint('held', flush=True)\n")
# In the place of the limit of the account's processes: the command as it is, so that the launcher's look decides alone.
UNLIMITED = patch.object(verification, "_under_limit", lambda command, limits, env=None, root=None: command)


def check(argv, **more):
    made, = verification._checks([{"name": "step", "argv": argv, "timeout": 60, **more}])
    return made


def running(marker):
    """The processes of this machine whose command line holds ``marker``."""
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) != os.getpid():
            try:
                if marker.encode() in Path("/proc", name, "cmdline").read_bytes():
                    found.append(int(name))
            except OSError:
                pass
    return found


def sleeping(marker):
    """The processes that are ``sleep <marker>`` by their whole command line: started, and no longer the shell
    that started them (which still has the shell's own line until it becomes the program)."""
    found = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                if Path("/proc", name, "cmdline").read_bytes() == b"sleep\x00" + marker.encode() + b"\x00":
                    found.append(int(name))
            except OSError:
                pass
    return found


def word():
    """An argument for the sleepers of one test, by which they are found."""
    return "3%02d.%s" % (uuid.uuid4().int % 100, str(uuid.uuid4().int)[:9])


def room(needed):
    """Skip the test that calls this where the machine lets the account start fewer than ``needed`` more
    processes (its limit of processes less what the account runs now): the test starts that many, and what
    it shows is what the launcher makes of them, not what the machine refuses."""
    import resource
    most, counted = resource.getrlimit(resource.RLIMIT_NPROC)[0], verification._tasks()
    if most != resource.RLIM_INFINITY and counted is not None and most - counted < needed + 64:
        raise unittest.SkipTest("this machine lets the account start %d more processes; the test starts %d" % (most - counted, needed))


def agreeing(lines):
    """The exit status a launcher that says ``lines`` ends with (step_launcher.main)."""
    said = dict(line.partition(" ")[::2] for line in lines)
    return 127 if "error" in said else int(said["exit"]) if "exit" in said else 128 + int(said["signal"]) if "signal" in said else 143


def spoken(lines, status=None, last=("done",), then=""):
    """A launcher that only says ``lines`` and its last line, in the place of the real one, and ends with the exit
    status those lines say (``status``: another one; ``then``: what it does after it wrote): what the process
    runner makes of them."""
    record = "".join(line + "\n" for line in (*lines, *last)).encode()
    return patch.object(verification, "_LAUNCHER", ["import os, signal, sys, time\nos.write(int(sys.argv[1]), %r)\n%sos._exit(%d)\n" % (
        record, then, agreeing(lines) if status is None else status)])


# A launcher in the place of the real one that runs until it is asked for the end, then says what it is given.
TOLD = ("import os, signal, sys, time\n\n\ndef end(*_):\n    os.write(int(sys.argv[1]), %r)\n    os._exit(%d)\n\n\n"
        "signal.signal(signal.SIGTERM, end)\nos.write(1, b'x' * 100)\ntime.sleep(60)\n")


def told(lines):
    return patch.object(verification, "_LAUNCHER", [TOLD % ("".join(line + "\n" for line in (*lines, "done")).encode(), agreeing(lines))])


def launcher_with(prefix):
    """The real launcher behind ``prefix`` (statements that change what it calls): what it does where the system
    answers so."""
    return patch.object(verification, "_LAUNCHER", [prefix + Path(verification.__file__).with_name("step_launcher.py").read_text(encoding="utf-8")])


class Steps(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def run_step(self, argv, usage=True, limits=None, **more):
        named = {key: value for key, value in (limits or {}).items() if key != "watch_seconds"}
        made = verification.limited(check(argv, **more), **named) if limits is not False else check(argv, **more)
        if isinstance(limits, dict) and "watch_seconds" in limits:
            made["_limits"]["watch_seconds"] = limits["watch_seconds"]  # how often the launcher looks: a test's, never a claim's
        return verification._run_process(self.tree, {**made, **({"_usage": True} if usage else {})})


class SaidTests(Steps):
    """What the process runner makes of a launcher's words (no real launcher: its lines are the test's)."""

    def said(self, *lines, **more):
        with spoken(lines):
            return self.run_step(["/bin/true"], **more)

    def test_the_figures_of_a_run_are_the_launchers_in_the_units_the_claims_have(self):
        result = self.said("reaper 1", "exit 0", "wall 0.123456", "cpu 1.5", "rss 2048")
        # The seconds are the launcher's, taken around the command, and not this process's own clock; the largest
        # resident set is counted in KiB and said in MiB.
        self.assertEqual((result["status"], result["exit_code"], result["usage"]),
                         ("passed", 0, {"wall_seconds": 0.1235, "cpu_seconds": 1.5, "peak_rss_mib": 2.0}))
        self.assertGreater(result["duration_seconds"], 0)
        with patch.object(verification.sys, "platform", "darwin"):  # which counts it in bytes
            self.assertEqual(self.said("reaper 1", "exit 0", "wall 1", "cpu 1", "rss 3145728")["usage"]["peak_rss_mib"], 3.0)
        # A run that does not ask has no figure, whatever the launcher found.
        self.assertNotIn("usage", self.said("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 2048", usage=False))

    def test_the_end_of_the_command_is_what_the_launcher_says_of_it(self):
        for lines, status, code in ((["exit 0"], "passed", 0), (["exit 3"], "failed", 3), (["signal 11"], "failed", -11),
                                    (["signal 9"], "failed", -9)):
            with self.subTest(lines=lines):
                result = self.said("reaper 1", *lines, "wall 0.1", "cpu 0.1", "rss 100")
                self.assertEqual((result["status"], result["exit_code"]), (status, code))
        # A command that could not be started is no run that failed: as with a program that is not there.
        result = self.said("reaper 1", "error 8 Exec format error")
        self.assertEqual((result["status"], result["exit_code"], result["error"]),
                         ("execution_failed", None, "OSError: [Errno 8] Exec format error"))
        self.assertNotIn("usage", result)

    def test_a_passed_limit_and_what_was_left_are_the_launchers_to_say(self):
        limit = {"kind": "memory", "allowed": 100, "seen": 300}
        result = self.said("reaper 1", "signal 9", "wall 2.0", "cpu 0.1", "rss 100", "limit memory 100 300")
        self.assertEqual((result["status"], result["exit_code"], result["limit"]), (verification.OVER_LIMIT, -9, limit))
        self.assertNotIn("usage", result)  # no figure of a run that was ended
        # A step that passed a limit ended by the verifier's hand: in a local pair it is not started once more
        # as a run that a stopping signal ended is.
        self.assertIsNone(check_executor.ended_by_signal(result))
        self.assertEqual(check_executor.ended_by_signal({**result, "status": "failed"}), 9)
        self.assertNotIn("usage", self.said("reaper 1", "signal 9", "wall 2.0", "cpu 0.1", "rss 100", "told 1"))
        left = self.said("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 100", "left 2")
        self.assertEqual((left["status"], left["descendants_held_output"]), ("passed", True))
        self.assertNotIn("descendants_held_output", self.said("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 100"))

    def test_what_is_left_of_a_step_is_looked_for_here_only_where_its_launcher_could_not_end_it(self):
        # A launcher that is handed the step's orphans ended every process of it: the verifier's own search of the
        # machine's processes is not made. One that says it is handed none, or that said nothing at all, leaves
        # the search to the verifier.
        with patch.object(verification, "_stray", return_value=[]) as looked:
            self.said("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 100", usage=False)
            self.assertEqual(looked.call_count, 0)
            for lines in (("reaper 0", "exit 0", "wall 0.1", "cpu 0.1", "rss 100"), ()):
                looked.reset_mock()
                self.said(*lines, usage=False)
                self.assertGreater(looked.call_count, 0, lines)
            # A run that only asks for its figures is no step under limits: nothing of it is looked for.
            looked.reset_mock()
            self.said("reaper 0", "exit 0", "wall 0.1", "cpu 0.1", "rss 100", limits=False)
            self.assertEqual(looked.call_count, 0)

    GOOD = ("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 2048")

    def test_only_one_whole_record_of_a_launcher_that_ended_with_its_status_counts(self):
        # The command of a step is the account's, as its launcher is: what is taken for the launcher's words is
        # one whole record of a launcher that ended by itself, with the exit status that record says. Everything
        # else says nothing, and a step whose launcher said nothing did not pass, whatever was read (review
        # commands3, M1: a record written by the command, then its launcher killed, read as a run that passed).
        self.assertEqual(self.said(*self.GOOD)["status"], "passed")
        for name, lines, more in (
                ("no record", (), {"status": 0, "last": ()}),
                ("no last line", self.GOOD, {"last": ()}),
                ("a line that is no launcher's", (*self.GOOD, "more 1"), {}),
                ("a number that is none", ("reaper 1", "exit 0", "wall many", "cpu 0.1", "rss 1"), {}),
                ("a limit without its figures", (*self.GOOD, "limit memory"), {}),
                ("a limit of another kind", (*self.GOOD, "limit seconds 1 2"), {}),
                ("a fact said twice", (*self.GOOD, "wall 0.001"), {}),
                ("two ends", ("reaper 1", "exit 0", "signal 11", "wall 0.1", "cpu 0.1", "rss 1"), {"status": 0}),
                ("a second record behind the first", (*self.GOOD, "done", *self.GOOD), {}),
                ("nothing of the reaper", self.GOOD[1:], {}),
                ("another exit status than the record's", self.GOOD, {"status": 3}),
                ("a record of a failure, and the launcher ended 0", ("reaper 1", "exit 3", "wall 0.1", "cpu 0.1", "rss 1"), {"status": 0}),
                # (One byte more than a record holds, well formed to its last line, and more behind it.)
                ("more than a record holds", (*self.GOOD, *("held 00",) * 8185, "held 0000"), {"then": "os.write(int(sys.argv[1]), b'more\\n')\n"}),
                ("a launcher that a signal ended", self.GOOD, {"then": "os.kill(os.getpid(), signal.SIGKILL)\ntime.sleep(5)\n"}),
                ("a launcher that a signal ended, whose number the record names as an exit status",
                 ("reaper 1", "exit 9", "wall 0.1", "cpu 0.1", "rss 2048"), {"then": "os.kill(os.getpid(), signal.SIGKILL)\ntime.sleep(5)\n"})):
            with self.subTest(name=name):
                with spoken(lines, **more):
                    result = self.run_step(["/bin/true"])
                self.assertEqual((result["status"], "usage" in result, "limit" in result), ("failed", False, False), result)
                killed = "SIGKILL" in more.get("then", "")
                self.assertEqual(result["exit_code"], -9 if killed else more.get("status", agreeing(lines)))
                # Said in the result where the launcher ended by itself (one that a signal ended reads as it did).
                self.assertEqual("left no record of the step" in result.get("error", ""), not killed, result)
        # Such a step is no run that a stopping signal ended, unless its launcher was ended by one.
        with spoken(self.GOOD, status=3):
            self.assertIsNone(check_executor.ended_by_signal(self.run_step(["/bin/true"])))
        # A launcher that still runs when it was asked for the end and given its time said nothing either.
        with patch.object(verification, "END_SECONDS", 0.2), spoken(self.GOOD, then="signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(30)\n"):
            late = self.run_step(["/bin/true"], timeout=1)
        self.assertEqual((late["status"], "usage" in late), ("timed_out", False))

    def test_the_launchers_record_is_read_with_the_exit_status_the_launcher_ended_with(self):
        import socket

        def said(record, ended):
            ours, theirs = socket.socketpair()
            theirs.sendall(record)
            theirs.close()
            return verification._launcher_said(ours, ended)

        record = b"reaper 1\nsignal 11\nwall 0.5\ncpu 0.25\nrss 100\nleft 2\nheld 2f6465762f73686d2f61\ndone\n"
        self.assertEqual(said(record, 139), {"reaper": 1, "signal": 11, "wall": 0.5, "cpu": 0.25, "rss": 100, "left": 2,
                                             "held": ["/dev/shm/a"]})
        self.assertEqual([said(record, ended) for ended in (None, 0, 11, 137)], [None] * 4)
        self.assertEqual(said(b"reaper 0\nerror 2 No such file\ndone\n", 127), {"reaper": 0, "error": (2, "No such file")})
        # A step that was asked for its end before the command had ended says no end of the command.
        self.assertEqual(said(b"reaper 1\ntold 1\ndone\n", 143), {"reaper": 1, "told": True})
        self.assertIsNone(said(b"reaper 1\ntold 1\ndone\n", 0))
        self.assertEqual(said(b"reaper 1\nexit 0\nwall 1\ncpu 1\nrss 1\ntold 1\nlate 1\ndone\n", 0)["late"], True)
        self.assertIsNone(said(b"reaper 1\nexit 0\ntold 2\ndone\n", 0))
        self.assertEqual(verification.RECORD_BYTES, 65536)

    def test_a_step_that_ran_out_of_its_time_stays_so_whatever_its_launcher_names(self):
        # The look found a limit in the moment the time was over: the step ran out of its time.
        with told(("reaper 1", "signal 9", "wall 1.0", "cpu 0.1", "rss 100", "limit memory 100 300", "told 1")):
            result = self.run_step(["/bin/true"], timeout=1)
        self.assertEqual((result["status"], result["exit_code"], "limit" in result, "usage" in result), ("timed_out", -9, False, False))

    def test_a_command_that_ended_in_time_and_left_processes_until_the_time_was_over(self):
        ended = ("reaper 1", "exit 0", "wall 0.1", "cpu 0.1", "rss 100", "left 1", "told 1", "late 1")
        # A step without figures ended as its command did, as a plain check does whose descendants still hold its
        # output when its time is over (review commands3, N2: it read as one that ran out of its time).
        with told(ended):
            result = self.run_step(["/bin/true"], usage=False, timeout=1)
        self.assertEqual((result["status"], result["exit_code"], result.get("descendants_held_output")), ("passed", 0, True))
        with told(("reaper 1", "exit 3", "wall 0.1", "cpu 0.1", "rss 100", "told 1", "late 1")):
            result = self.run_step(["/bin/true"], usage=False, timeout=1)
        self.assertEqual((result["status"], result["exit_code"]), ("failed", 3))
        # A run whose figures are asked for is waited for to its last process: its processes outlived the step's
        # own time, a limit the step passed. It has no figures, and it is not started a second time.
        with told(ended):
            result = self.run_step(["/bin/true"], timeout=1)
        self.assertEqual((result["status"], result["exit_code"], "usage" in result), (verification.OVER_LIMIT, 0, False))
        self.assertEqual((result["limit"]["kind"], result["limit"]["allowed"], result["limit"]["seen"] >= 1), ("seconds", 1, True))
        self.assertIsNone(check_executor.ended_by_signal(result))
        # Where the time that ran out was the caller's own (a batch's), the step ran out of its time as ever.
        with told(ended):
            made = verification.limited(check(["/bin/true"], timeout=30))
            result = verification._run_process(self.tree, {**made, "_usage": True, "_until": time.monotonic() + 1})
        self.assertEqual((result["status"], "limit" in result), ("timed_out", False))
        # A step that was ended for what it printed stays so.
        with told(ended):
            result = verification._run_process(self.tree, {**verification.limited(check(["/bin/true"])), "_usage": True, "compare": "output"},
                                               output_limit=10)
        self.assertEqual((result["status"], "limit" in result), ("output_limit_exceeded", False))
        # Without the word that the command had ended, a step that was asked for its end ran out of its time.
        with told(("reaper 1", "signal 9", "wall 0.1", "cpu 0.1", "rss 100", "told 1")):
            self.assertEqual(self.run_step(["/bin/true"], usage=False, timeout=1)["status"], "timed_out")

    def test_the_launcher_is_started_with_this_interpreter_isolated_and_its_settings(self):
        with patch.object(verification, "_LAUNCHER", ["the launcher's text"]):
            line = verification._launched(["make", "-j", "4"], {"processes": 200, "watch_seconds": 0.5}, 3 * 2 ** 20, 7)
            self.assertEqual(line, [PYTHON, "-I", "-S", "-c", "the launcher's text", "7",
                                    "tasks=150,bytes=3145728,watch=0.5,grace=%s,whole=0" % verification.EXIT_GRACE_SECONDS, "--", "make", "-j", "4"])
            # A run that only asks for its figures has no limit to look for, and is waited for to its last process.
            self.assertEqual(verification._launched(["true"], None, None, 9, whole=True)[6],
                             "tasks=0,bytes=0,watch=%s,grace=%s,whole=1" % (verification.WATCH_SECONDS, verification.EXIT_GRACE_SECONDS))
            # The text is read from a descriptor, so that the command line does not hold it.
            line = verification._launched(["true"], None, None, 9, 5)
            self.assertEqual((line[:4], line[4], line[5]), ([PYTHON, "-I", "-S", "-c"], verification._READS % 5, "9"))
            self.assertNotIn("the launcher's text", " ".join(line))
        verification._LAUNCHER.clear()
        text = Path(verification.__file__).with_name("step_launcher.py").read_text(encoding="utf-8")
        self.assertEqual(verification._launched(["true"], None, None, 9)[4], text)
        verification._LAUNCHER.clear()
        descriptor = verification._launcher_text()
        with os.fdopen(descriptor, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), text)  # whole, and its writing end is closed
        with patch.object(verification, "_LAUNCHER", ["x" * 2 ** 21]):  # more than a pipe holds: on the line then
            self.assertIsNone(verification._launcher_text())
        self.assertEqual((verification.WATCH_SHARE, verification.LIMITS["processes"], verification.WATCH_SECONDS,
                          verification.END_SECONDS), (0.75, 4096, 2.0, 5.0))

    def test_the_real_steps_command_line_holds_nothing_of_the_launchers_text(self):
        result = self.run_step(["sh", "-c", "tr '\\0' ' ' < /proc/$PPID/cmdline"])
        if not SANDBOXED and PROC:  # (under a sandbox program the command's parent is that program)
            self.assertIn(" -I -S -c ", result["stdout"])
            self.assertNotIn("SUBREAPER", result["stdout"])
            self.assertLess(len(result["stdout"]), 1000)
        self.assertEqual(result["status"], "passed")

    def test_every_process_is_stopped_before_any_is_killed(self):
        sent, between = [], []
        with patch.object(step_launcher.os, "kill", lambda pid, number: sent.append((pid, number))):
            step_launcher.end([11, 12, 13], lambda: between.append(len(sent)))
        self.assertEqual(sent, [(11, signal.SIGSTOP), (12, signal.SIGSTOP), (13, signal.SIGSTOP),
                                (11, signal.SIGKILL), (12, signal.SIGKILL), (13, signal.SIGKILL)])
        self.assertEqual(between, [3])  # what is read of them is read when none of them runs
        # One that is gone already keeps none of the others from being ended.
        with patch.object(step_launcher.os, "kill", side_effect=ProcessLookupError) as tried:
            step_launcher.end([11, 12])
        self.assertEqual(tried.call_count, 4)

    def test_a_process_whose_share_cannot_be_read_counts_with_its_own_figures(self):
        mib = 1024
        figures = {"status": {1: {b"RssAnon": 100 * mib}, 2: {b"RssAnon": 60 * mib, b"RssShmem": 40 * mib}, 3: {b"RssAnon": 100 * mib}, 4: {}},
                   "smaps_rollup": {1: {b"Pss_Anon": 30 * mib, b"Pss": 500 * mib}, 2: {}, 3: {b"Pss": 30 * mib}, 4: {}}}

        def fields(path, names):
            _, _, pid, name = path.split("/")
            return dict(figures[name][int(pid) - 4000000])

        pids = [4000001, 4000002, 4000003, 4000004]  # (no such processes: the older system's file gives nothing)
        with patch.object(step_launcher, "_fields", fields):
            # Within what is allowed the first sum is all that is read: each process's own figures.
            self.assertEqual(step_launcher.memory(pids, 300 * mib * 1024), 300 * mib * 1024)
            # Beyond it each process's share: 30 and 30 for the two that can be read, its own 100 for the one that
            # cannot (never too little), and nothing for the one that has no memory (it has ended, and nobody has
            # waited for it yet): 160, where the first sum said 300 (review commands3, W2).
            self.assertEqual(step_launcher.memory(pids, 200 * mib * 1024), 160 * mib * 1024)
            self.assertEqual(step_launcher.own(4000004), 0)
            # A look that is left for the command's end has found nothing.
            self.assertEqual(step_launcher.memory(pids, 200 * mib * 1024, lambda: True), 0)
        with patch.object(step_launcher.os, "listdir", return_value=["1", "2", "x"]):
            self.assertIsNone(step_launcher.processes(1, lambda: True))
            self.assertIsNone(step_launcher.looked(1, 5, 0, lambda: True))

    def test_a_check_without_limits_and_without_figures_has_no_launcher(self):
        with patch.object(verification, "_launched", side_effect=AssertionError("a launcher")), \
                patch.object(verification, "_tasks", side_effect=AssertionError("counted")), \
                patch.object(verification, "_stray", side_effect=AssertionError("looked for")):
            result = self.run_step(["sh", "-c", "echo plain"], usage=False, limits=False)
        self.assertEqual((result["status"], result["stdout"]), ("passed", "plain\n"))


@unittest.skipUnless(PROC, "needs /proc")
class FigureTests(Steps):
    """What the system counted for a command is the command's own (review commands2: M1, W4, W5)."""

    def test_the_largest_resident_set_is_the_commands_and_not_this_processs(self):
        # This process first holds 300 MiB once: what the system keeps as ITS largest resident set from here on.
        held = bytearray(300 * 1024 * 1024)
        for index in range(0, len(held), 4096):
            held[index] = 1
        del held
        import resource
        self.assertGreater(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 300)
        small = self.run_step(["/bin/true"])["usage"]["peak_rss_mib"]
        twenty = self.run_step([PYTHON, "-c", HOLDS, "20"])["usage"]["peak_rss_mib"]
        large = self.run_step([PYTHON, "-c", HOLDS, "200"])["usage"]["peak_rss_mib"]
        # A program that holds nothing reads the few megabytes a process starts with, far below this process's
        # 300; one of 20 MiB and one of 200 read apart, each as its own size and an interpreter's.
        self.assertLess(small, 16, small)
        self.assertTrue(20 <= twenty < 60 and 200 <= large < 240, (twenty, large))
        self.assertEqual(self.run_step([PYTHON, "-c", HOLDS, "200"], limits=False)["usage"]["peak_rss_mib"] >= 200, True)

    def test_the_largest_resident_set_is_the_largest_of_the_steps_processes_whichever_ended_last(self):
        # A small process that makes no sound is started first, by the shell; the shell then becomes a program
        # that holds 100 MiB and ends. The small one ends, and so is counted, after it.
        argv = ["sh", "-c", 'sleep 0.5 >/dev/null 2>&1 & exec "$@"', "sh", PYTHON, "-c", HOLDS, "100"]
        result = self.run_step(argv)
        self.assertEqual((result["status"], result["usage"]["peak_rss_mib"] >= 100), ("passed", True), result["usage"])

    def test_the_seconds_of_a_run_end_with_the_last_of_its_processes(self):
        # A tool that leaves its work to a process of its own and ends at once: the work takes 0.5 s, and the
        # answer is printed when it is done. Its seconds are the step's, not its first process's (review
        # commands3, W1: such a candidate read as its own start-up and passed).
        tool = ("import os, sys, time\nif os.fork() == 0:\n    time.sleep(0.5)\n    print('answer', flush=True)\n    os._exit(0)\n"
                "os._exit(0)\n")
        result, plain = self.run_step([PYTHON, "-c", tool]), self.run_step([PYTHON, "-c", tool], usage=False, limits=False)
        self.assertEqual((result["status"], result["stdout"]), ("passed", plain["stdout"]))
        if not SANDBOXED:  # (a sandbox program's own process space ends with the first process, and the work with it)
            self.assertEqual(result["stdout"], "answer\n")
            self.assertGreaterEqual(result["usage"]["wall_seconds"], 0.5, result["usage"])
            self.assertNotIn("descendants_held_output", result)
        # What the command left is looked at as the command was: it holds 150 MiB a moment after the command ended.
        grows = ("import os, time\nif os.fork() == 0:\n    time.sleep(0.3)\n    held = bytearray(150 * 1024 * 1024)\n"
                 "    for index in range(0, len(held), 4096):\n        held[index] = 1\n    time.sleep(30)\nos._exit(0)\n")
        if not SANDBOXED:
            result = self.run_step([PYTHON, "-c", grows], limits={"memory_mb": 50, "watch_seconds": 0.2}, timeout=20)
            self.assertEqual((result["status"], result["limit"]["kind"]), (verification.OVER_LIMIT, "memory"), result)
        # A step whose figures nobody asks for is not waited for beyond the short while of what holds its output.
        quiet = ("import os, time\nif os.fork() == 0:\n    os.setsid()\n    for number in (0, 1, 2):\n        os.close(number)\n"
                 "    time.sleep(30)\nos._exit(0)\n")
        began = time.monotonic()
        self.assertEqual(self.run_step([PYTHON, "-c", quiet], usage=False)["status"], "passed")
        self.assertLess(time.monotonic() - began, 20)

    @unittest.skipIf(SANDBOXED, "a sandbox program's own process space ends what the command left with the command")
    def test_a_run_whose_processes_outlive_its_time_passed_a_limit_and_none_of_them_is_left(self):
        marker = word()
        argv = ["sh", "-c", "setsid sleep %s >/dev/null 2>&1 & echo done" % marker]
        result = self.run_step(argv, timeout=2)
        self.assertEqual((result["status"], result["exit_code"], result["stdout"], "usage" in result),
                         (verification.OVER_LIMIT, 0, "done\n", False), result)
        self.assertEqual((result["limit"]["kind"], result["limit"]["allowed"]), ("seconds", 2))
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        # The same command as a step without figures ends with its command, and what it left is ended at once.
        result = self.run_step(argv, usage=False, timeout=2)
        self.assertEqual((result["status"], "limit" in result), ("passed", False))
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        # And one that ends in time while a process it left holds its output, less than the short while before
        # its time is over: as a plain check of it ends.
        argv = ["sh", "-c", "sleep %s & echo first" % marker]
        result, plain = self.run_step(argv, usage=False, timeout=0.5), self.run_step(argv, usage=False, limits=False, timeout=0.5)
        self.assertEqual((plain["status"], plain.get("descendants_held_output")), ("passed", True))
        self.assertEqual((result["status"], result["exit_code"], result.get("descendants_held_output")), ("passed", 0, True))
        time.sleep(0.3)
        self.assertEqual(running(marker), [])

    # A program that looks for its launcher above it (the process whose command line holds the launcher's settings)
    # and tries to say the launcher's words itself: it lists the launcher's descriptors, opens each for writing and
    # writes a record of a run that passed in no time; told so, it then kills the launcher. It exits 3.
    FORGE = ("import os, signal, sys, time\n\n\ndef launcher():\n    pid = os.getppid()\n    while pid > 1:\n"
             "        with open('/proc/%d/cmdline' % pid, 'rb') as stream:\n            if b'whole=' in stream.read():\n                return pid\n"
             "        with open('/proc/%d/stat' % pid, 'rb') as stream:\n            pid = int(stream.read().rpartition(b')')[2].split()[1])\n"
             "    return None\n\n\npid, listed, opened = launcher(), False, 0\n"
             "record = b'reaper 1\\nexit 0\\nwall 0.001000\\ncpu 0.001000\\nrss 1000\\ndone\\n'\n"
             "if pid:\n    try:\n        names, listed = os.listdir('/proc/%d/fd' % pid), True\n    except OSError:\n        names = []\n"
             "    for name in names:\n        try:\n            if int(name) > 2:\n"
             "                descriptor = os.open('/proc/%d/fd/%s' % (pid, name), os.O_WRONLY | os.O_NONBLOCK)\n"
             "                os.write(descriptor, record)\n                opened += 1\n        except OSError:\n            pass\n"
             "print('launcher', bool(pid), 'listed', listed, 'opened', opened, flush=True)\n"
             "if sys.argv[1] == 'kill' and pid:\n    os.write(1, record)\n    os.kill(pid, signal.SIGKILL)\n    time.sleep(5)\nsys.exit(3)\n")

    @unittest.skipIf(SANDBOXED, "a command that a sandbox program started cannot reach the launcher: its parent is that program")
    def test_the_command_can_neither_read_its_launcher_nor_say_its_words(self):
        # (Review commands3, M1: the command opened its launcher's pipe through /proc and wrote the record of a run
        # that passed in no time.) The launcher is unreadable to the account's other processes: its descriptors
        # cannot even be listed.
        result = self.run_step([PYTHON, "-c", self.FORGE, "write"])
        self.assertEqual((result["status"], result["exit_code"], result["stdout"]),
                         ("failed", 3, "launcher True listed False opened 0\n"))
        self.assertGreater(result["usage"]["peak_rss_mib"], 2)  # the figures are the launcher's own
        # And what it writes to is a socket, which cannot be opened through /proc: a launcher that stayed readable
        # (the system call is not there) has no descriptor the command can write to.
        text = Path(verification.__file__).with_name("step_launcher.py").read_text(encoding="utf-8")
        self.assertEqual(text.count("system.prctl(DUMPABLE, 0, 0, 0, 0)"), 1)
        with patch.object(verification, "_LAUNCHER", [text.replace("system.prctl(DUMPABLE, 0, 0, 0, 0)", "pass")]):
            result = self.run_step([PYTHON, "-c", self.FORGE, "write"])
        self.assertEqual((result["status"], result["exit_code"], result["stdout"]),
                         ("failed", 3, "launcher True listed True opened 0\n"))
        # A command that kills its launcher did not pass, whatever it wrote and wherever.
        result = self.run_step([PYTHON, "-c", self.FORGE, "kill"], timeout=20)
        self.assertEqual((result["status"], result["exit_code"], "usage" in result), ("failed", -9, False))

    def test_a_look_that_is_under_way_when_the_command_ends_is_left_for_it(self):
        # The first read of a look takes 0.6 s here, and the command ends meanwhile: nothing more is read of that
        # look (review commands3, N1: the command's seconds ended with the look).
        counted = self.tree.parent / (self.tree.name + "-read")
        self.addCleanup(lambda: counted.exists() and counted.unlink())
        slow = ("import builtins, time\n_open, _state = builtins.open, {'first': True}\n\n\ndef _watched(path, *more, **named):\n"
                "    if isinstance(path, str) and path.startswith('/proc/') and path.endswith('/stat'):\n        if _state['first']:\n"
                "            _state['first'] = False\n            time.sleep(0.6)\n        else:\n            _open(%r, 'a').write('x')\n"
                "    return _open(path, *more, **named)\n\n\nbuiltins.open = _watched\n" % str(counted))
        with launcher_with(slow):
            result = self.run_step(["sleep", "0.2"], limits={"watch_seconds": 0.05})
        self.assertEqual((result["status"], counted.exists()), ("passed", False))
        if PROC:  # the look was begun: the step took the 0.6 s of its first read
            self.assertGreaterEqual(result["duration_seconds"], 0.6)

    def test_what_an_isolated_interpreter_still_reads_of_its_environment_is_the_commands_alone(self):
        # (Review commands3, N7: with such a variable in a check's environment the launcher's interpreter said a
        # line of its own on the step's standard error.)
        env = {"PYTHONEXECUTABLE": "/nonexistent/python", "__PYVENV_LAUNCHER__": "/nonexistent/launcher"}
        argv = ["sh", "-c", 'echo "$PYTHONEXECUTABLE $__PYVENV_LAUNCHER__"']
        plain, result = self.run_step(argv, usage=False, limits=False, env=env), self.run_step(argv, env=env)
        self.assertEqual((result["status"], result["stdout"], result["stderr"]),
                         ("passed", "/nonexistent/python /nonexistent/launcher\n", plain["stderr"]))
        if not SANDBOXED:
            self.assertEqual(plain["stderr"], "")
        self.assertEqual(verification._launched(["true"], None, None, 9, given=["A=b=c"])[5:], ["9", verification._launched(["true"], None, None, 9)[6], "A=b=c", "--", "true"])

    def test_the_command_has_no_descriptor_of_the_launchers(self):
        # What the launcher writes its findings to is its own: a command that could write there would say its
        # own figures. The command's open descriptors are those a plain check's command has.
        lists = [PYTHON, "-c", "import os\nprint(sorted(os.listdir('/proc/self/fd')))\n"]
        plain, through = self.run_step(lists, usage=False, limits=False), self.run_step(lists)
        self.assertEqual((through["status"], through["stdout"]), ("passed", plain["stdout"]))

    def test_a_command_the_system_cannot_start_is_no_run_that_failed(self):
        (self.tree / "tool").write_bytes(b"\x00\x01 no program of any kind\n")
        (self.tree / "tool").chmod(0o755)
        with UNLIMITED:  # behind the shell line of the limit it would be the shell's word and status
            result = self.run_step(["./tool"])
        plain = self.run_step(["./tool"], usage=False, limits=False)
        # As a plain check of it reads on this machine (where a sandbox program starts the command, the failure
        # is that program's to say); where the verifier starts it itself it could not be started at all.
        self.assertEqual((result["status"], result["exit_code"]), (plain["status"], plain["exit_code"]))
        if not SANDBOXED:
            self.assertEqual((result["status"], result["exit_code"], result["error"][:19]), ("execution_failed", None, "OSError: [Errno 8] "))
            self.assertNotIn("usage", result)

    def test_the_processor_time_is_that_of_every_process_of_the_step_also_one_nobody_waited_for(self):
        # A tool that does its work in a child, reads the child's answer and ends without waiting for it.
        tool = ("import os, time\nread, write = os.pipe()\nif os.fork() == 0:\n    os.close(read)\n"
                "    until = time.process_time() + 0.4\n    while time.process_time() < until:\n        pass\n"
                "    os.write(write, b'done')\n    os._exit(0)\nos.close(write)\nprint(os.read(read, 4).decode())\n")
        result = self.run_step([PYTHON, "-c", tool])
        self.assertEqual((result["status"], result["stdout"]), ("passed", "done\n"))
        self.assertGreaterEqual(result["usage"]["cpu_seconds"], 0.4, result["usage"])

    def test_the_seconds_are_taken_around_the_command_alone(self):
        result = self.run_step(["sleep", "0.2"])
        used = result["usage"]
        self.assertTrue(0.2 <= used["wall_seconds"] <= result["duration_seconds"], (used, result["duration_seconds"]))
        # What the step costs beside the command (the launcher's start and its end) is no part of the figure.
        with patch.object(verification, "_launched", wraps=verification._launched) as made:
            slow = self.run_step(["sh", "-c", "exit 0"], limits={"watch_seconds": 0.01})
        self.assertEqual(made.call_count, 1)
        self.assertLess(slow["usage"]["wall_seconds"], slow["duration_seconds"])

    def test_the_end_of_a_command_reads_the_same_with_and_without_figures_and_limits(self):
        # How a command ended, as the process itself says it and as a sandbox program reports it (128 and the
        # signal's number, a shell's form): a plain check has one of the two on this machine, and a step that
        # runs through the launcher reads exactly as the plain check does.
        ends = {"exits 0": (["sh", "-c", "echo out; exit 0"], [("passed", 0)]), "exits 3": (["sh", "-c", "exit 3"], [("failed", 3)]),
                "killed": (["sh", "-c", "kill -KILL $$"], [("failed", -9), ("failed", 137)]),
                "terminated": (["sh", "-c", "kill -TERM $$"], [("failed", -15), ("failed", 143)]),
                "a fault": (["sh", "-c", "kill -SEGV $$"], [("failed", -11), ("failed", 139)])}
        for name, (argv, expected) in ends.items():
            plain = self.run_step(argv, usage=False, limits=False)
            self.assertIn((plain["status"], plain["exit_code"]), expected, name)
            for usage, limits in ((True, False), (True, None), (False, None)):
                with self.subTest(name=name, usage=usage, limits=limits):
                    result = self.run_step(argv, usage=usage, limits=limits)
                    self.assertEqual((result["status"], result["exit_code"]), (plain["status"], plain["exit_code"]))
        late = self.run_step(["sh", "-c", "sleep 30"], timeout=1)
        self.assertEqual((late["status"], late["exit_code"], "usage" in late), ("timed_out", -9, False))

    def test_the_command_starts_with_the_signals_a_program_started_by_hand_has(self):
        # An interpreter ignores a broken pipe for itself; the command it starts must not inherit that: it has
        # what a plain check's command has (nothing is said of the pipe where no sandbox program stands between).
        argv = ["sh", "-c", "yes | head -n 1; echo ok"]
        plain, result = self.run_step(argv, usage=False, limits=False), self.run_step(argv)
        self.assertEqual((result["status"], result["stdout"], result["stderr"]), ("passed", "y\nok\n", plain["stderr"]))
        if not SANDBOXED:
            self.assertEqual(plain["stderr"], "")

    def test_the_launcher_loads_nothing_of_the_tree_or_of_the_steps_environment(self):
        # A tree that holds modules named like the ones the launcher uses, and an environment that names the tree
        # and a start-up file: none of them is loaded by the verifier's own process of the step.
        for name in ("os.py", "signal.py", "ctypes.py", "time.py", "sitecustomize.py", "usercustomize.py", "startup.py"):
            (self.tree / name).write_text("open(%r, 'a').write('loaded %s\\n')\n" % (str(self.tree / "loaded.txt"), name))
        env = {"PYTHONPATH": str(self.tree), "PYTHONSTARTUP": str(self.tree / "startup.py"), "PYTHONHOME": str(self.tree)}
        result = self.run_step(["/bin/echo", "ran"], env=env)
        self.assertEqual((result["status"], result["stdout"], result["usage"]["peak_rss_mib"] > 0), ("passed", "ran\n", True))
        self.assertFalse((self.tree / "loaded.txt").exists())


@unittest.skipUnless(PROC, "needs /proc")
class StepProcessTests(Steps):
    """Every process of a step is the launcher's: counted, and ended with the step (review commands2: W1, W2, W8)."""

    def test_a_step_that_leaves_nothing_is_ended_without_a_count_of_the_machines_processes(self):
        counted = self.tree.parent / (self.tree.name + "-counted")
        self.addCleanup(lambda: counted.exists() and counted.unlink())
        source = Path(verification.__file__).with_name("step_launcher.py").read_text(encoding="utf-8")
        counting = ("import os\n_listed = os.listdir\n\n\ndef _counting(path='.'):\n    if path == '/proc':\n"
                    "        open(%r, 'a').write('x')\n    return _listed(path)\n\n\nos.listdir = _counting\n" % str(counted))
        with patch.object(verification, "_LAUNCHER", [counting + source]):
            result = self.run_step(["sh", "-c", "echo done"])
            self.assertEqual((result["status"], result["stdout"], counted.exists()), ("passed", "done\n", False))
            # Nor one whose last process ends a moment after the command (a sandbox program's inner process does).
            result = self.run_step(["sh", "-c", "sleep 0.01 >/dev/null 2>&1 & echo done"])
            self.assertEqual((result["status"], result["stdout"], counted.exists()), ("passed", "done\n", False))
            # One that leaves a process is looked at: that process is found and ended.
            marker = word()
            result = self.run_step(["sh", "-c", "setsid sleep %s >/dev/null 2>&1 & echo done" % marker], usage=False)
            # (A sandbox program that gives the command a process space of its own ended that process with the
            # command: nothing was left there, and so nothing was looked at.)
            self.assertEqual((result["status"], counted.exists() or SANDBOXED), ("passed", True))
        time.sleep(0.2)
        self.assertEqual(running(marker), [])

    def test_what_still_holds_the_steps_output_has_a_short_while_and_what_holds_nothing_has_none(self):
        # A process the command left that still writes: it is waited for, as a check's own descendants are. (A
        # sandbox program that gives the command a process space of its own ends that space with the command:
        # there a plain check loses such a line too, and the step reads as the plain check does.)
        argv = ["sh", "-c", "(sleep 0.3; echo late) & echo first"]
        late, plain = self.run_step(argv, usage=False), self.run_step(argv, usage=False, limits=False)
        self.assertEqual((late["status"], late["stdout"], "descendants_held_output" in late),
                         ("passed", "first\nlate\n" if not SANDBOXED else plain["stdout"], False))
        # One that holds the output and does not end is ended when the short while is over, and the step says so.
        marker = word()
        holds = self.run_step(["sh", "-c", "sleep %s & echo first" % marker], usage=False)
        self.assertEqual((holds["status"], holds["stdout"]), ("passed", "first\n"))
        if not SANDBOXED:  # (in a sandbox program's own process space it ended with the command)
            self.assertEqual(holds.get("descendants_held_output"), True)
            self.assertGreaterEqual(holds["duration_seconds"], verification.EXIT_GRACE_SECONDS)
        # One that holds nothing of the output is ended at once, and nothing is said of it.
        quiet = self.run_step(["sh", "-c", "sleep %s >/dev/null 2>&1 & echo first" % marker], usage=False)
        self.assertEqual((quiet["status"], "descendants_held_output" in quiet), ("passed", False))
        time.sleep(0.2)
        self.assertEqual(running(marker), [])
        # One whose descriptors cannot be read (it made itself unreadable to other processes of its account, as a
        # process a sandbox program started in a place of its own is) may hold the output: it has its short while.
        hidden = ("import ctypes, os, sys, time\nif os.fork() == 0:\n    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"
                  "    time.sleep(0.4)\n    print('late', flush=True)\n    os._exit(0)\nprint('first', flush=True)\n")
        late, plain = self.run_step([PYTHON, "-c", hidden], usage=False), self.run_step([PYTHON, "-c", hidden], usage=False, limits=False)
        self.assertEqual((late["status"], late["stdout"]), ("passed", "first\nlate\n" if not SANDBOXED else plain["stdout"]))

    def daemons(self, marker, count, stays):
        """A program that starts ``count`` processes which leave their session and their parent and have an empty
        environment (what a daemon does), and then ends, or stays where ``stays``."""
        return [PYTHON, "-c", "import os, sys, time\nfor _ in range(%d):\n    if os.fork() == 0:\n        os.setsid()\n"
                "        if os.fork() == 0:\n            os.execve('/bin/sleep', ['sleep', %r], {})\n        os._exit(0)\n"
                "    os.wait()\nprint('started', flush=True)\n%s" % (count, marker, "time.sleep(600)\n" if stays else "")]

    def test_a_process_that_left_its_session_its_parent_and_its_environment_is_the_steps_still(self):
        # Counted while the step runs: forty such processes against a limit that lets a step have fifteen.
        room(60)
        marker = word()
        with UNLIMITED:
            result = self.run_step(self.daemons(marker, 40, True), limits={"processes": 20, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result["limit"]["kind"], result["limit"]["allowed"]),
                         (verification.OVER_LIMIT, "processes", 15), result)
        self.assertGreater(result["limit"]["seen"], 15)  # ended at the look that found it beyond: more were still to come
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        # And ended with a step that ends by itself within its limits.
        marker = word()
        result = self.run_step(self.daemons(marker, 5, False), usage=False)
        self.assertEqual((result["status"], result["stdout"], "limit" in result), ("passed", "started\n", False))
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        # Children that each make a session of their own with an empty environment, while the first process stays.
        marker = word()
        staying = ["sh", "-c", "n=0; while [ $n -lt 40 ]; do env -i setsid sleep %s & n=$((n+1)); done; sleep 600" % marker]
        with UNLIMITED:
            result = self.run_step(staying, limits={"processes": 20, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result["limit"]["kind"]), (verification.OVER_LIMIT, "processes"))
        time.sleep(0.3)
        self.assertEqual(running(marker), [])

    def test_the_threads_of_a_process_count_as_the_limit_of_processes_counts_them(self):
        # One process with forty threads, against a limit that lets a step have fifteen tasks.
        room(60)
        threaded = ("import threading, time\nstop = threading.Event()\nfor _ in range(40):\n"
                    "    threading.Thread(target=stop.wait, daemon=True).start()\nprint('started', flush=True)\ntime.sleep(600)\n")
        with UNLIMITED:
            result = self.run_step([PYTHON, "-c", threaded], limits={"processes": 20, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result["limit"]["kind"], result["limit"]["allowed"]),
                         (verification.OVER_LIMIT, "processes", 15), result)
        self.assertGreater(result["limit"]["seen"], 15)

    def test_a_step_that_runs_out_of_its_time_is_ended_by_its_launcher_with_all_its_processes(self):
        marker = word()
        began = time.monotonic()
        with patch.object(verification, "_stray", wraps=verification._stray) as looked:
            result = self.run_step(self.daemons(marker, 5, True), timeout=2)
        self.assertEqual((result["status"], result["exit_code"]), ("timed_out", -9))
        self.assertLess(time.monotonic() - began, 2 + verification.END_SECONDS + 5)
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        # The launcher was told to end the step and did, before its group was removed: the verifier's own search of
        # the machine's processes, which ends what a launcher left, is not made.
        self.assertEqual(looked.call_count, 0)

    @unittest.skipIf(SANDBOXED, "a command that a sandbox program started cannot reach the launcher: its parent is that program")
    def test_a_launcher_that_was_killed_outright_leaves_the_step_to_what_can_still_be_found(self):
        # The command kills the launcher (its parent: the shell line of the limit is the command's own process),
        # and only a launcher: its parent's words are looked at first, so that a step started without one ends
        # at its time limit and not with the process that runs this test. What the command started is then
        # nobody's: found by the launcher's session, by the step's word in its environment, and by descent from
        # what was found so. The one that is found by the word left the session, and its parent ended at once:
        # nothing but the word a real step's processes carry leads to it (review commands3, W5).
        in_session, by_word, by_descent = word(), word(), word()
        self.addCleanup(lambda: [os.kill(pid, signal.SIGKILL) for marker in (in_session, by_word, by_descent) for pid in running(marker)])
        argv = ["sh", "-c", "sleep %s & (setsid sleep %s &) ; env -i sh -c 'env -i setsid sleep %s & sleep 600' & sleep 0.3; "
                "if grep -qa whole= /proc/$PPID/cmdline; then kill -KILL $PPID; fi; sleep 600" % (in_session, by_word, by_descent)]
        result = self.run_step(argv, usage=False, timeout=20)
        self.assertEqual((result["status"], result["exit_code"]), ("failed", -9))
        time.sleep(0.3)
        self.assertEqual([running(marker) for marker in (in_session, by_word, by_descent)], [[], [], []])

    def test_what_is_left_of_a_step_without_its_launcher_is_found_three_ways(self):
        import subprocess
        in_session, own_session, no_word = word(), word(), word()
        step = uuid.uuid4().hex
        # A shell that leads a session, with the step's word: a sleeper in its session, one in a session of its
        # own, and one in a session of its own that was started with an empty environment.
        first = subprocess.Popen(["sh", "-c", "sleep %s & setsid sleep %s & env -i setsid sleep %s & wait" % (in_session, own_session, no_word)],
                                 start_new_session=True, env={"PATH": os.environ.get("PATH", os.defpath), verification.STEP: step})
        try:
            deadline = time.monotonic() + 20
            while not all(len(sleeping(marker)) == 1 for marker in (in_session, own_session, no_word)) and time.monotonic() < deadline:
                time.sleep(0.05)
            here, apart, bare = (set(sleeping(marker)) for marker in (in_session, own_session, no_word))
            self.assertEqual([len(found) for found in (here, apart, bare)], [1, 1, 1])
            # By the session alone (another step's word): the shell and what stayed in its session, and by descent
            # from the shell the two that left it.
            by_session = set(verification._stray(first.pid, "another step's word"))
            self.assertTrue({first.pid} | here | apart | bare <= by_session)
            # By the word alone (no such session): everything that kept its environment, and by descent from the
            # shell the one that has none.
            by_word = set(verification._stray(-1, step))
            self.assertTrue({first.pid} | here | apart | bare <= by_word)
            # Without the shell (it has ended) nothing descends from anything: the session finds what stayed in
            # it, the word what kept its environment, and the one that left both is nobody's.
            os.kill(first.pid, signal.SIGKILL)
            first.wait()
            by_session, by_word = set(verification._stray(first.pid, "another step's word")), set(verification._stray(-1, step))
            self.assertTrue(here <= by_session and not (apart | bare) & by_session, (here, apart, bare, by_session))
            self.assertTrue(here | apart <= by_word and not bare & by_word, (here, apart, bare, by_word))
            self.assertNotIn(os.getpid(), verification._stray(os.getsid(0), step))  # never this process itself
            # _end_step ends what both ways find.
            verification._end_step(first, step)
            time.sleep(0.2)
            self.assertEqual((running(in_session), running(own_session)), ([], []))
        finally:
            for marker in (in_session, own_session, no_word):
                for pid in running(marker):
                    os.kill(pid, signal.SIGKILL)
            if first.poll() is None:
                first.kill()

    def test_memory_in_a_shared_mapping_is_counted_and_a_page_that_several_map_is_counted_once(self):
        # One process with 300 MiB in a shared mapping, against 100 allowed: the batch's control group counts it.
        shared = ("import mmap, time\nheld = mmap.mmap(-1, 300 * 1024 * 1024)\nfor index in range(0, len(held), 4096):\n"
                  "    held[index] = 1\nprint('held', flush=True)\ntime.sleep(60)\n")
        result = self.run_step([PYTHON, "-c", shared], limits={"memory_mb": 100, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result["limit"]["kind"], result["limit"]["allowed"]), (verification.OVER_LIMIT, "memory", 100))
        self.assertGreater(result["limit"]["seen"], 100)  # ended at the look that found it beyond: it may still have been growing
        # Six processes that map one and the same 60 MiB: 60 MiB are held, not six times that, against 200 allowed.
        together = ("import mmap, os, time\nheld = mmap.mmap(-1, 60 * 1024 * 1024)\nfor _ in range(5):\n    if os.fork() == 0:\n"
                    "        break\nfor index in range(0, len(held), 4096):\n    held[index] = held[index] or 1\ntime.sleep(1.5)\n")
        result = self.run_step([PYTHON, "-c", together + "print('done')\n"], limits={"memory_mb": 200, "watch_seconds": 0.2})
        self.assertEqual((result["status"], "limit" in result), ("passed", False), result)
        self.assertEqual(mmap.PAGESIZE > 0, True)
        # The same with one more child that ended at once and that the program never waits for: such a process
        # is listed and holds no memory (review commands3, W2: the step was held to six times 60 and ended).
        result = self.run_step([PYTHON, "-c", "import os\nif os.fork() == 0:\n    os._exit(0)\n" + together + "print('done')\n"],
                               limits={"memory_mb": 200, "watch_seconds": 0.2})
        self.assertEqual((result["status"], "limit" in result), ("passed", False), result)
        # Memory of their own is each one's: six processes of 60 MiB against the same 200.
        apart = ("import os, time\nfor _ in range(5):\n    if os.fork() == 0:\n        break\nheld = bytearray(60 * 1024 * 1024)\n"
                 "for index in range(0, len(held), 4096):\n    held[index] = 1\ntime.sleep(30)\n")
        result = self.run_step([PYTHON, "-c", apart], limits={"memory_mb": 200, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result["limit"]["kind"]), (verification.OVER_LIMIT, "memory"))

    def test_where_the_processes_cannot_be_listed_nothing_is_looked_for_again_and_again(self):
        # (Review commands3, N7: two hundred rounds that found nothing, ten seconds.)
        counted = self.tree.parent / (self.tree.name + "-listed")
        self.addCleanup(lambda: counted.exists() and counted.unlink())
        marker = word()
        self.addCleanup(lambda: [os.kill(pid, signal.SIGKILL) for pid in running(marker)])
        blind = ("import os\n_listed = os.listdir\n\n\ndef _none(path='.'):\n    if path == '/proc':\n        open(%r, 'a').write('x')\n"
                 "        raise OSError('no list of processes')\n    return _listed(path)\n\n\nos.listdir = _none\n" % str(counted))
        with launcher_with(blind):
            result = self.run_step(["sh", "-c", "setsid sleep %s >/dev/null 2>&1 & echo done" % marker], usage=False)
        self.assertEqual((result["status"], result["stdout"]), ("passed", "done\n"))
        self.assertLess(len(counted.read_text()) if counted.exists() else 0, 8)

    MEMORY_FILE = ("import mmap, os, sys, time\npath, way = sys.argv[1], sys.argv[2]\nif 'kept' not in way:\n    with open(path, 'wb') as stream:\n"
                   "        stream.write(b'x' * 65536)\nif 'daemon' in way and os.fork() != 0:\n    os._exit(3)\nif 'daemon' in way:\n    os.setsid()\n"
                   "    for number in (0, 1, 2):\n        os.close(number)\nstream = open(path, 'r+b')\n"
                   "more = [open('%s-%02d' % (path, number), 'wb') for number in range(39)] if 'many' in way else []\nif 'mapped' in way:\n"
                   "    held = mmap.mmap(stream.fileno(), 0)\n    os.closerange(3, 256)\nif 'daemon' not in way:\n    print('ready', flush=True)\n"
                   "if 'large' in way:\n    more = bytearray(150 * 1024 * 1024)\n    for index in range(0, len(more), 4096):\n        more[index] = 1\n"
                   "if 'fails' in way:\n    sys.exit(3)\nif 'ends' not in way:\n    time.sleep(60)\n")

    @unittest.skipIf(SANDBOXED, "a sandbox program gives the command a memory file system of its own, which ends with it")
    @unittest.skipUnless(os.path.isdir(verification.MEMORY_FILES) and os.access(verification.MEMORY_FILES, os.W_OK), "needs a memory file system")
    def test_what_a_step_that_was_ended_held_in_the_memory_file_system_is_removed_and_what_another_left_is_named(self):
        # (Review commands3, N3: a step that was ended for its limit never reached its own clean-up, and its file of
        # 800 MiB stayed in a node's memory file system after the step and after the batch.)
        def step(way, **more):
            path = os.path.join(verification.MEMORY_FILES, "nanolize-test-" + uuid.uuid4().hex)
            self.addCleanup(lambda: os.path.exists(path) and os.unlink(path))
            if "kept" in way:
                Path(path).write_bytes(b"x" * 65536)
            return path, self.run_step([PYTHON, "-c", self.MEMORY_FILE, path, way], usage=False, **more)

        # Ended for its time while a process of it maps the file it made, and while one only holds it open.
        for way in ("mapped", "open"):
            path, result = step(way, timeout=1.5)
            self.assertEqual((result["status"], result.get("memory_files_removed"), os.path.exists(path)), ("timed_out", [path], False), way)
            self.assertNotIn(path, result.get("memory_files_left", []))
        # Ended for a limit of memory.
        path, result = step("mapped large", limits={"memory_mb": 50, "watch_seconds": 0.2})
        self.assertEqual((result["status"], result.get("memory_files_removed"), os.path.exists(path)), (verification.OVER_LIMIT, [path], False))
        # Of more files than a record names, so many are removed, and the others are named and stay.
        path, result = step("open many", timeout=1.5)
        many = [path] + ["%s-%02d" % (path, number) for number in range(39)]
        self.addCleanup(lambda: [os.unlink(name) for name in many if os.path.exists(name)])
        self.assertEqual(len(result["memory_files_removed"]), step_launcher.HELD)
        self.assertEqual(sorted(result["memory_files_removed"] + [name for name in many if os.path.exists(name)]), sorted(many))
        named = result.get("memory_files_left", [])  # (cut where other steps of the account left more meanwhile)
        self.assertTrue(set(many) - set(result["memory_files_removed"]) <= set(named) or len(named) == verification.MEMORY_FILES_NAMED)
        # A file that was there before the step is not the step's, whatever holds it when the step is ended.
        path, result = step("mapped kept", timeout=1.5)
        self.assertEqual((result["status"], "memory_files_removed" in result, os.path.exists(path)), ("timed_out", False, True))
        self.assertNotIn(path, result.get("memory_files_left", []))
        # A step that failed by itself keeps what it left, as a check always did, and its result names it; also
        # where the launcher ended a process that the command had left and that still held the file.
        for way in ("fails", "mapped daemon"):
            path, result = step(way)
            self.assertEqual((result["status"], result["exit_code"], "memory_files_removed" in result, os.path.exists(path)),
                             ("failed", 3, False, True), way)
            named = result["memory_files_left"]
            self.assertTrue(path in named or (way == "fails" and len(named) == verification.MEMORY_FILES_NAMED), named)
            if way == "mapped daemon":
                self.assertEqual(named[0], path)  # what the step's own processes held is named first
        # Of a step that passed nothing is said.
        path, result = step("ends")
        self.assertEqual((result["status"], "memory_files_left" in result, "memory_files_removed" in result, os.path.exists(path)),
                         ("passed", False, False, True))

    @unittest.skipUnless(os.path.isdir(verification.MEMORY_FILES) and os.access(verification.MEMORY_FILES, os.W_OK), "needs a memory file system")
    def test_the_files_a_process_holds_are_those_of_the_memory_file_system_that_are_still_there(self):
        import subprocess
        there = os.path.join(verification.MEMORY_FILES, "nanolize-test-" + uuid.uuid4().hex)
        self.addCleanup(lambda: [os.unlink(there + name) for name in ("-open", "-mapped", "-gone") if os.path.exists(there + name)])
        self.assertEqual(step_launcher.MEMORY_FILES.decode(), verification.MEMORY_FILES + "/")
        (self.tree / "elsewhere").write_bytes(b"x" * 4096)
        # A process that maps one file of the memory file system and has no descriptor of it left, holds another
        # open, holds one open that is removed already, and maps and holds a file elsewhere.
        holder = ("import mmap, os, sys, time\nbase, elsewhere = sys.argv[1], sys.argv[2]\nfor name in ('-open', '-mapped', '-gone'):\n"
                  "    with open(base + name, 'wb') as stream:\n        stream.write(b'x' * 4096)\n"
                  "mapped = mmap.mmap(os.open(base + '-mapped', os.O_RDWR), 0)\nfar = mmap.mmap(os.open(elsewhere, os.O_RDWR), 0)\n"
                  "os.closerange(3, 256)\nopened, gone, other = open(base + '-open', 'rb'), open(base + '-gone', 'rb'), open(elsewhere, 'rb')\n"
                  "os.unlink(base + '-gone')\nprint('ready', flush=True)\ntime.sleep(60)\n")
        process = subprocess.Popen([PYTHON, "-c", holder, there, str(self.tree / "elsewhere")], stdout=subprocess.PIPE)
        try:
            self.assertEqual(process.stdout.readline(), b"ready\n")
            found = step_launcher.held([process.pid, 4000001])  # (and a process that is not there)
            self.assertEqual(found, {os.fsencode(there + "-open"), os.fsencode(there + "-mapped")})
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
        self.assertEqual(step_launcher.HELD, verification.MEMORY_FILES_NAMED)

    def test_what_is_named_of_the_memory_file_system_is_new_and_the_accounts(self):
        own = os.getuid()
        names = {"old": own, "zeta": own, "theirs": own + 1, **{"more-%02d" % number: own for number in range(40)}}

        class Found:
            def __init__(self, uid):
                self.st_uid = uid

        def lstat(path):
            return Found(names[os.path.basename(path)])

        removed = []
        with patch.object(verification, "_memory_files", return_value=set(names)), patch.object(verification.os, "lstat", lstat), \
                patch.object(verification.os, "unlink", removed.append):
            place = verification.MEMORY_FILES + "/"
            held = [place + "zeta", place + "old", place + "theirs", "/elsewhere/zeta"]
            # Of a step this process ended: removed is what the step's processes held, of what is new and the
            # account's. Named: the rest of that, so many at most.
            gone, left = verification._memory_files_left({"old"}, held, True)
            self.assertEqual((gone, removed), ([place + "zeta"], [place + "zeta"]))
            self.assertEqual(left, [place + "more-%02d" % number for number in range(verification.MEMORY_FILES_NAMED)])
            # Of a step that ended by itself nothing is removed: what its processes held is named first.
            gone, left = verification._memory_files_left({"old"}, held)
            self.assertEqual((gone, removed, left[:2], len(left)),
                             ([], [place + "zeta"], [place + "zeta", place + "more-00"], verification.MEMORY_FILES_NAMED))
            self.assertEqual(verification._memory_files_left(set(names) - {"zeta"}), ([], [place + "zeta"]))
        self.assertEqual(verification.MEMORY_FILES_NAMED, 32)

    def test_the_account_is_left_room_for_a_steps_first_processes_whatever_its_own_limit(self):
        from nanolize.compiled import common
        with patch.object(verification, "_tasks", return_value=7):
            self.assertEqual(verification._under_limit(["sh", "-c", "true"], {"processes": 16}),
                             common.limited(["sh", "-c", "true"], 7 + verification.ROOM_FLOOR))
            self.assertEqual(verification._under_limit(["sh", "-c", "true"], {"processes": 1000}), common.limited(["sh", "-c", "true"], 4007))
        self.assertEqual((verification.ACCOUNT_ROOM, verification.ROOM_FLOOR), (4, 512))


if __name__ == "__main__":
    unittest.main()
