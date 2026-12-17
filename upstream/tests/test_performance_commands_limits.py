# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A build step and a run of a measurement are steps under limits (verification.limited, _run_process).

What such a step starts is code of the project or of a candidate, on a node that other jobs share. One temporary
program of an author session once left a quarter of a million processes on a node. A step under limits is started
behind a limit of processes, its processes and the memory they hold are counted while it runs, and one that passes
a limit is ended with all its processes and says which limit it was. A check without limits is started as it was.
"""
import os
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from nanolize import check_sandbox, performance, performance_commands as commands, performance_evidence, verification

import test_performance_commands_build as built

PROC = Path("/proc/self/stat").exists() and os.name == "posix"
SANDBOXED = bool(check_sandbox.kind())  # a check's command is started by a sandbox program on this machine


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


# In the place of the limit of the account's processes: the command as it is, so that the watch decides alone.
UNLIMITED = patch.object(verification, "_under_limit", lambda command, limits, env=None, root=None: command)


def room(needed):
    """Skip the test that calls this where the machine lets the account start fewer than ``needed`` more
    processes (its limit of processes less what the account runs now): the test starts that many, and what
    it shows is what the launcher makes of them, not what the machine refuses."""
    import resource
    most, counted = resource.getrlimit(resource.RLIMIT_NPROC)[0], verification._tasks()
    if most != resource.RLIM_INFINITY and counted is not None and most - counted < needed + 64:
        raise unittest.SkipTest("this machine lets the account start %d more processes; the test starts %d" % (most - counted, needed))


def forks(marker, most=120):
    """A shell line that starts processes one after another and never ends by itself, each of which leaves its
    group, its session and, once the shell is ended, its parent: what the processes of a fork bomb do. It stops
    starting them after ``most``: whatever becomes of the rule that ends it, a test starts no more than that."""
    return ("n=0; while [ $n -lt %d ]; do setsid sleep %s & n=$((n+1)); sleep 0.005; done; sleep 600" % (most, marker))


run = built.run


@unittest.skipUnless(PROC, "needs /proc")
class StepTests(unittest.TestCase):
    """What the process runner does with a step under limits."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)

    def test_a_program_that_starts_processes_without_end_is_ended_at_the_limit_and_leaves_none(self):
        room(120)
        marker = "300." + str(uuid.uuid4().int)[:9]  # the sleepers of this test, by their argument
        bomb = check(["sh", "-c", forks(marker)])
        began = time.monotonic()
        # The launcher's look alone (UNLIMITED): how many more processes the account's limit lets a step start
        # depends on what else the account runs on this machine, which a test cannot hold still.
        with UNLIMITED:
            result = verification._run_process(self.tree, {**bomb, "_limits": {"processes": 40, "watch_seconds": 0.2}})
        self.assertEqual((result["status"], (result.get("limit") or {}).get("kind"), (result.get("limit") or {}).get("allowed")),
                         (verification.OVER_LIMIT, "processes", 30), result)  # WATCH_SHARE of the forty
        self.assertGreater(result["limit"]["seen"], 30)
        self.assertLess(time.monotonic() - began, 30)
        time.sleep(0.3)
        self.assertEqual(running(marker), [])  # none outlives the step, whatever group or session it went to
        # A program that ends by itself with its processes still there (one that was refused a further process
        # does): looked at once more when it ends, whenever the next look in turn would have been.
        marker = "305." + str(uuid.uuid4().int)[:9]
        burst = check(["sh", "-c", "for n in $(seq 60); do setsid sleep %s & done; exit 2" % marker])
        with UNLIMITED:
            result = verification._run_process(self.tree, {**burst, "_limits": {"processes": 40, "watch_seconds": 3600}})
        if SANDBOXED and result["status"] == "failed":
            # A sandbox program that gives the command a process space of its own ends that space with the
            # command: nothing is left to count, and the step ended as its command did.
            self.assertEqual(result["exit_code"], 2)
        else:
            self.assertEqual((result["status"], (result.get("limit") or {}).get("kind")), (verification.OVER_LIMIT, "processes"), result)
        time.sleep(0.3)
        self.assertEqual(running(marker), [])
        self.assertEqual((verification.WATCH_SHARE, verification.LIMITS["processes"], verification.WATCH_SECONDS), (0.75, 4096, 2.0))

    def test_a_program_whose_processes_hold_too_much_memory_is_ended_and_says_so(self):
        holder = check([sys.executable, "-c", "import time\nheld = bytearray(300 * 1024 * 1024)\n"
                        "for index in range(0, len(held), 4096):\n    held[index] = 1\nprint('held', flush=True)\ntime.sleep(60)\n"])
        result = verification._run_process(self.tree, {**holder, "_limits": {"processes": 4096, "memory_mb": 100, "watch_seconds": 0.2}})
        self.assertEqual((result["status"], result["limit"]["kind"], result["limit"]["allowed"]), (verification.OVER_LIMIT, "memory", 100))
        self.assertGreater(result["limit"]["seen"], 100)
        # Without a limit of its own the step is held to a share of the memory this process may use.
        from nanolize import pair
        with patch.object(pair, "memory_gb", return_value=2.0):
            self.assertEqual(verification._memory_allowed({"processes": 4096}), int(0.9 * 2 * 2 ** 30))
        with patch.object(pair, "memory_gb", return_value=None):
            self.assertIsNone(verification._memory_allowed({"processes": 4096}))
        self.assertEqual(verification._memory_allowed({"processes": 4096, "memory_mb": 512}), 512 * 2 ** 20)

    def test_the_memory_this_process_may_use_is_the_least_of_its_groups_the_schedulers_word_and_the_machine(self):
        # (Review commands3, M2: on a node whose batch of 10 GB is in a control group below the first, or in one of
        # version 1, only the first group's file was read: a step was allowed nine tenths of the machine.)
        from nanolize import pair
        base = self.tree / "groups"
        gib = 2 ** 30

        def put(path, text):
            (base / path).parent.mkdir(parents=True, exist_ok=True)
            (base / path).write_text(text)

        def read(own, environ=None):
            put("own", own)
            return pair.memory_gb(base / "meminfo", base / "sys" / "memory.max", base / "own", environ or {})

        put("meminfo", "MemTotal:       %d kB\nMemFree:        1 kB\n" % (176 * gib // 1024))
        # Version 2: the group this process is in has no limit of its own, the one above it has the batch's.
        put("sys/memory.max", "max\n")
        put("sys/batch/memory.max", str(10 * gib) + "\n")
        put("sys/batch/step/memory.max", "max\n")
        self.assertEqual((read("0::/batch/step\n"), read("0::/batch\n"), read("0::/\n"), read("0::/other\n")), (10.0, 10.0, 176.0, 176.0))
        put("sys/batch/step/memory.max", str(4 * gib) + "\n")
        self.assertEqual((read("0::/batch/step\n"), read("0::/batch\n")), (4.0, 10.0))
        # Version 1: the memory group's own files, below the place of that controller; a group that counts
        # something else says nothing, and a group of version 2 beside it is read as well.
        unlimited = "9223372036854771712\n"
        for path, limit in (("", unlimited), ("slurm", unlimited), ("slurm/uid_1", unlimited), ("slurm/uid_1/job_2", str(10 * gib) + "\n"),
                            ("slurm/uid_1/job_2/step_batch", str(10 * gib) + "\n"), ("slurm/uid_1/job_2/step_batch/task_0", unlimited)):
            put("sys/memory/" + path + "/memory.limit_in_bytes", limit)
        put("sys/memory/elsewhere/memory.limit_in_bytes", str(gib) + "\n")
        put("sys/batch/memory.limit_in_bytes", str(gib) + "\n")
        node = "12:cpuset:/elsewhere\n7:memory:/slurm/uid_1/job_2/step_batch/task_0\n0::/system.slice/slurmd.service\n"
        self.assertEqual((read(node), read("7:cpu,memory:/slurm/uid_1\n"), read("7:memory:/slurm/uid_1/../../../batch\n")), (10.0, 176.0, 176.0))
        self.assertEqual(read("7:cpu,memory:/elsewhere\n"), 1.0)
        put("sys/system.slice/memory.max", str(6 * gib) + "\n")
        self.assertEqual(read(node), 6.0)
        (base / "sys/system.slice/memory.max").unlink()
        # The scheduler's word, where the node's own service started this process: megabytes for the node, or for
        # each processor times the batch's processors here. A shell that only carries an allocation's variables
        # (no node's name) is not held to it.
        here = {"SLURMD_NODENAME": "cpu-1"}
        self.assertEqual(read("0::/\n", {**here, "SLURM_MEM_PER_NODE": "8192"}), 8.0)
        self.assertEqual(read("0::/\n", {**here, "SLURM_MEM_PER_CPU": "1024", "SLURM_CPUS_ON_NODE": "6"}), 6.0)
        self.assertEqual(read("0::/\n", {**here, "SLURM_MEM_PER_CPU": "1024"}), 176.0)
        self.assertEqual(read("0::/\n", {"SLURM_MEM_PER_NODE": "8192"}), 176.0)
        self.assertEqual(read("0::/\n", {**here, "SLURM_MEM_PER_NODE": "many"}), 176.0)
        self.assertEqual(read(node, {**here, "SLURM_MEM_PER_NODE": "20480"}), 10.0)  # the least of all of them
        self.assertEqual(read(node, {**here, "SLURM_MEM_PER_NODE": "512"}), 0.5)
        # The machine's, where every group allows more; and this process's own environment where none is given.
        put("meminfo", "MemTotal:       %d kB\n" % (2 * gib // 1024))
        self.assertEqual(read(node), 2.0)
        with patch.dict(os.environ, {"SLURMD_NODENAME": "cpu-1", "SLURM_MEM_PER_NODE": "1024"}):
            self.assertEqual(pair.memory_gb(base / "meminfo", base / "sys" / "memory.max", base / "own"), 1.0)
        # Where the process's own list of its groups cannot be read, the first group's file is read alone.
        put("sys/memory.max", str(gib) + "\n")
        self.assertEqual(pair.memory_gb(base / "meminfo", base / "sys" / "memory.max", base / "missing", {}), 1.0)
        self.assertIsNone(pair.memory_gb(base / "none", base / "none" / "memory.max", base / "none", {}))

    def test_a_step_within_its_limits_ends_as_it_would_and_its_processes_go_with_it(self):
        marker = "301." + str(uuid.uuid4().int)[:9]
        made = check(["sh", "-c", "setsid sleep %s & echo done" % marker])
        result = verification._run_process(self.tree, verification.limited(made))
        self.assertEqual((result["status"], result["stdout"], "limit" in result), ("passed", "done\n", False))
        time.sleep(0.2)
        self.assertEqual(running(marker), [])  # what left its group is the step's still, and is ended with it
        failed = verification._run_process(self.tree, verification.limited(check(["sh", "-c", "exit 3"])))
        self.assertEqual((failed["status"], failed["exit_code"]), ("failed", 3))
        # A program that is not there could not be started, as without limits: it is no program that ran and failed.
        (self.tree / "data.txt").write_text("no program")
        (self.tree / "folder").mkdir()
        for argv in (["no-such-program-of-this-test"], ["build/bench"], ["./data.txt"], ["./folder"]):
            with self.subTest(argv=argv):
                absent = verification._run_process(self.tree, verification.limited(check(argv)))
                plain = verification._run_process(self.tree, check(argv))
                self.assertEqual((absent["status"], absent["exit_code"], absent["error"].split(":")[0] in ("FileNotFoundError", "PermissionError")),
                                 ("execution_failed", None, True))
                self.assertEqual(plain["status"], "execution_failed")
        (self.tree / "tool").write_text("#!/bin/sh\necho from the tree\n")
        (self.tree / "tool").chmod(0o755)
        self.assertEqual(verification._run_process(self.tree, verification.limited(check(["./tool"])))["stdout"], "from the tree\n")

    def test_the_step_is_started_behind_the_limit_of_the_accounts_processes_now_and_its_own_more(self):
        import resource  # noqa: F401  (the child reads its limit with it)
        reads = check([sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_NPROC)[0])"])
        with patch.object(verification, "_tasks", return_value=1000):
            result = verification._run_process(self.tree, verification.limited(reads, processes=500))
        # The account's processes now and four times the step's number more; a limit the machine already has
        # below that stays as it is (the shell line of the limit only ever lowers it).
        own = resource.getrlimit(resource.RLIMIT_NPROC)[0]
        expected = 1000 + verification.ACCOUNT_ROOM * 500
        self.assertEqual((result["status"], result["stdout"].strip()),
                         ("passed", str(expected if own == resource.RLIM_INFINITY else min(own, expected))))
        # The form is the one the compiled toolkits start a program with, whatever shell /bin/sh is.
        from nanolize.compiled import common
        with patch.object(verification, "_tasks", return_value=7):
            self.assertEqual(verification._under_limit(["sh", "-c", "true"], {"processes": 500}), common.limited(["sh", "-c", "true"], 2007))
            self.assertEqual(verification.ACCOUNT_ROOM, 4)
        with patch.object(verification, "_tasks", return_value=None):  # a system that cannot count them
            self.assertEqual(verification._under_limit(["sh"], {"processes": 50}), ["sh"])

    def test_a_check_without_limits_is_started_as_it_was_and_nothing_of_it_is_counted(self):
        marker = "302." + str(uuid.uuid4().int)[:9]
        with patch.object(verification, "_tasks", side_effect=AssertionError("counted")), \
                patch.object(verification, "_under_limit", side_effect=AssertionError("wrapped")):
            result = verification._run_process(self.tree, check(["sh", "-c", "echo plain"]))
        self.assertEqual((result["status"], result["stdout"]), ("passed", "plain\n"))
        self.assertEqual(running(marker), [])

    def test_a_step_under_limits_is_said_so_on_its_check(self):
        self.assertGreater(verification._tasks(), 0)  # the account's processes, this one among them
        # Counted as the limit of processes counts them: each thread, and no process of another account.
        import threading
        def another(name):
            try:
                return name.isdigit() and os.stat("/proc/" + name).st_uid != os.getuid()
            except OSError:
                return False  # it ended meanwhile
        others = [name for name in os.listdir("/proc") if another(name)][:3]
        with patch.object(verification.os, "listdir", return_value=[*others, "self", "meminfo"]):
            self.assertEqual(verification._tasks(), 0)
        with patch.object(verification.os, "listdir", return_value=[str(os.getpid()), "self", "meminfo"]):
            before = verification._tasks()
            stop = threading.Event()
            more = [threading.Thread(target=stop.wait, daemon=True) for _ in range(20)]
            for thread in more:
                thread.start()
            try:
                # (Twenty more, give or take a thread of an earlier test of this process that ends meanwhile.)
                self.assertTrue(before >= 1 and 17 <= verification._tasks() - before <= 20, before)
            finally:
                stop.set()
        with patch.object(verification.os, "listdir", side_effect=OSError("no /proc")):
            self.assertIsNone(verification._tasks())
        self.assertEqual(verification.limited({"name": "c"}), {"name": "c", "_limits": {"processes": 4096}})
        self.assertEqual(verification.limited({"name": "c"}, processes=64, memory_mb=512)["_limits"], {"processes": 64, "memory_mb": 512})


class ClaimTests(unittest.TestCase):
    """Every build step and run of a command claim is such a step, and one that was ended says so by its own reason."""

    def test_a_claim_may_name_its_limits_and_one_that_does_not_has_the_defaults(self):
        kept, = commands.listed([built.claim(limits={"processes": 64, "memory_mb": 512})])
        self.assertEqual(kept["limits"], {"processes": 64, "memory_mb": 512})
        row, = commands.pending([kept], {}, 20)
        self.assertEqual((row["limits"], commands.asked(row, True)["limits"]), ({"processes": 64, "memory_mb": 512},) * 2)
        plain, = commands.pending(commands.listed([built.claim()]), {}, 20)
        self.assertFalse("limits" in plain or "limits" in commands.asked(plain, False))
        for value in ({}, {"processes": 8}, {"processes": 10 ** 7}, {"memory_mb": 1}, {"processes": "64"}, {"threads": 4}, [64], True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "kernel-speed: limits is an object {processes, memory_mb}"):
                commands.listed([built.claim(limits=value)])

    def test_a_run_and_a_build_step_are_started_under_limits_and_say_which_limit_ended_them(self):
        started = []

        def process(tree, check, **more):
            started.append((check["name"], check.get("_limits")))
            return {"name": check["name"], "status": verification.OVER_LIMIT, "exit_code": -9, "stdout": "", "stderr": "",
                    "duration_seconds": 0.5, "limit": {"kind": "processes", "allowed": 3072, "seen": 3500},
                    "memory_files_removed": ["/dev/shm/held"], "memory_files_left": ["/dev/shm/written"]}
        kept, = commands.listed([built.claim(build=[{"argv": ["make"]}])])
        named, = commands.listed([built.claim(build=[{"argv": ["make"]}], limits={"processes": 64})])
        with patch.object(commands.core, "_run_process", process):
            for claim, limits in ((kept, {"processes": 4096}), (named, {"processes": 64})):
                started.clear()
                row, = commands.pending([claim], {}, 20)
                item = commands.asked(row, True)
                found = commands._run(Path("."), item, row["check"])
                build = commands._built(Path("."), item, "original", None, time.monotonic() + 60, {})
                self.assertEqual(started, [("performance-command-kernel-speed", limits), ("performance-build-kernel-speed-1", limits)])
                self.assertEqual((found["status"], found["limit"]["kind"]), (verification.OVER_LIMIT, "processes"))
                self.assertEqual((build["status"], build["step"], build["limit"]["seen"]), ("over_limit", 1, 3500))
                # And what the step held in the memory file system when it was ended, and what else it left there.
                for record in (found, build, commands._shown(build)):
                    self.assertEqual((record["memory_files_removed"], record["memory_files_left"]), (["/dev/shm/held"], ["/dev/shm/written"]))
        passed = {"name": "run", "status": "passed", "exit_code": 0, "stdout": "", "stderr": "", "duration_seconds": 0.5}
        with patch.object(commands.core, "_run_process", lambda tree, check, **more: dict(passed)):
            found = commands._run(Path("."), item, row["check"])
        self.assertEqual({"limit", "memory_files_removed", "memory_files_left"} & set(found), set())  # nothing of a run that passed

    def test_a_run_that_was_ended_for_a_limit_is_no_failed_command(self):
        limit = {"kind": "memory", "allowed": 900, "seen": 1200}
        files = {"memory_files_removed": ["/dev/shm/held"], "memory_files_left": ["/dev/shm/written"]}
        ended = run({"rows_per_second": None}, verification.OVER_LIMIT, limit=limit, output_tail={"stdout": "", "stderr": ""}, **files)
        row, = commands.pending(commands.listed([built.claim()]), {}, 20)
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": [ended]}})
        self.assertEqual((frozen["status"], frozen["reason"], frozen["limit"]), ("not_measured", "over_limit", limit))
        # The row, the comparison's entry and the trial's side name what the run left in the memory file system.
        self.assertEqual({key: frozen[key] for key in files}, files)
        self.assertIn("over_limit", commands.REASONS)
        measured = commands.frozen(row, {"reason": None, "runs": {"original": [run({"rows_per_second": 500.0})] * 3}})
        measured["numbers"][0]["id"] = "perf-1"
        entry, = commands.compared(measured, {"reason": None, "runs": {"original": [run({"rows_per_second": 500.0})], "candidate": [ended]}})
        self.assertEqual((entry["status"], entry["reason"], entry["limit"]), ("error", "over_limit", limit))
        self.assertEqual({key: entry[key] for key in files}, files)
        self.assertIn("over_limit", performance_evidence.COMMAND_ERRORS)  # an author and a tool's answer are told it by name
        said = commands.tried([row], {commands.path("kernel-speed"): {"reason": None, "runs": {"original": [ended]}}})["claims"][0]
        self.assertEqual((said["original"]["outcome"], said["original"]["reason"], said["original"]["limit"]), ("failed", "over_limit", limit))
        self.assertEqual({key: said["original"][key] for key in files}, files)
        # A run that failed by itself and left a file there: the row names it, though no limit was passed.
        left = run({"rows_per_second": None}, "failed", output_tail={"stdout": "", "stderr": ""}, memory_files_left=["/dev/shm/written"])
        failed = commands.frozen(row, {"reason": None, "runs": {"original": [left]}})
        self.assertEqual((failed["reason"], failed["memory_files_left"], "limit" in failed), ("fails_on_original", ["/dev/shm/written"], False))
        # A build that was ended for a limit is a build that did not pass, and says which limit.
        built_over = {"status": "over_limit", "seconds": 2.0, "steps": [], "step": 1, "exit_code": -9, "limit": limit,
                      "output_tail": {"stdout": "", "stderr": ""}}
        with_build, = commands.pending(commands.listed([built.claim(build=built.BUILD)]), {}, 20)
        unbuilt = commands.frozen(with_build, {"reason": None, "runs": {"original": []}, "builds": {"original": built_over}})
        self.assertEqual((unbuilt["reason"], unbuilt["built"]["status"], unbuilt["built"]["limit"]),
                         ("build_failed_on_original", "over_limit", limit))

    def test_a_designed_benchmarks_run_is_a_step_under_limits_too(self):
        from nanolize import leaf_test_validity as validity
        seen = []

        def timed(trees, check, *rest, **more):
            seen.append(check.get("_limits"))
            return {"reason": None, "cases": {}}

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            (tree / "bench").mkdir(parents=True)
            (tree / "bench" / "bench_x.py").write_text("def bench_x():\n    pass\n")
            return None
        item = {"path": "bench/bench_x.py", "kind": "time", "capability": "core", "functions": ["bench_x"],
                "check": {"name": "performance-bench", "argv": [sys.executable, "-B", "bench/bench_x.py"], "timeout": 60}}
        with tempfile.TemporaryDirectory() as directory, patch.object(validity, "export", export), \
                patch.object(validity, "_signature", lambda tree: {}), patch.object(validity, "_directories", lambda tree: []), \
                patch.object(validity, "_altered", lambda *arguments: False), patch.object(performance, "_time_file", timed):
            answer = performance._measure_here(Path(directory), {"root": "/original", "commit": "a" * 40}, {"commit": "c" * 40}, [item],
                                               {}, {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 0},
                                               time.monotonic() + 60, False, None)
        self.assertIsNone(answer["reason"], answer)
        self.assertEqual(seen, [{"processes": verification.LIMITS["processes"]}])


@unittest.skipUnless(built.COMPILER and PROC, "needs a C compiler, a shell and /proc")
class BenchmarkTests(built.Project):
    """A benchmark that starts processes without end, as a claim's command on the small C project."""

    def test_a_benchmark_that_forks_without_end_is_ended_and_the_claim_says_over_limit(self):
        room(120)
        marker = "303." + str(uuid.uuid4().int)[:9]
        forking = {**built.claim(argv=["sh", "-c", forks(marker)], limits={"processes": 64}), "id": "forks", "timeout": 60}
        began = time.monotonic()
        with UNLIMITED:
            _, found, _ = self.frozen(forking)
        row, = found["rows"]
        self.assertEqual((row["status"], row["reason"], row["limit"]["kind"]), ("not_measured", "over_limit", "processes"))
        self.assertLess(time.monotonic() - began, 40)  # ended at the limit, not at the run's time limit
        time.sleep(0.3)
        self.assertEqual(running(marker), [])


if __name__ == "__main__":
    unittest.main()
