# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the review of the first slice of command claims that build found, each held by a test.

- A tree in which a claim is built was lent what the job's preparation had left: a build that goes by time stamps
  did nothing on the original, which then ran a program compiled elsewhere (a candidate 60% slower passed), and a
  build that keeps a cache of its configuration failed on the lent one.
- A candidate that committed a product of the build beside a slower source was linked with the product and passed.
- Reading a failed build's output had no bound; a build that several claims share was asked for once for each; a
  linker's failure told an author nothing; a path that names the tree itself removed the tree.
- And the rules of the slice that no test noticed when they were taken out.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import baseline_guard, check_executor, check_sandbox, check_trial, performance, performance_commands as commands
from nanolize import leaf_test_validity as validity, verification, verification_bundle

import test_performance_commands_build as built

SETTINGS = built.SETTINGS
# A build that trusts the tree it finds: it does nothing where the program is there already.
TRUSTING = [{"argv": ["sh", "-c", "test -f build/bench || { mkdir -p build && cc -O1 -o build/bench bench/bench.c lib/kernel.c; }"],
             "timeout": 120}]
# A build that goes by what is there, object by object, as a tool that works by time stamps does.
STAMPS = [{"argv": ["sh", "-c", "mkdir -p build && { test -f build/kernel.o || cc -O1 -c -o build/kernel.o lib/kernel.c; } "
                    "&& cc -O1 -o build/bench bench/bench.c build/kernel.o"], "timeout": 120}]
MARKED = '#!/bin/sh\necho "speed: 250.0 rows/s"\n'  # what the preparation left as the program: its figure tells it apart


run = built.run


def passing(started=None, **result):
    """In the process runner's place: every step passes (or ends as ``result`` says), and ``started`` keeps the checks."""
    def process(tree, check, **more):
        if started is not None:
            started.append(check)
        return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "speed: 5.0 rows/s\n", "stderr": "",
                "duration_seconds": 0.1, **result}
    return process


class PathTests(unittest.TestCase):
    """A file of the verifier's own has a path inside the tree, and writing one never takes the tree away."""

    def test_a_path_that_names_the_tree_itself_is_no_files_path_and_nothing_is_written_for_one(self):
        for name in (".", "./", ""):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "files must be a list of 1 to 8 files"):
                commands.listed([built.claim(files=[{"path": name, "content": "mine"}])])
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory) / "tree"
            tree.mkdir()
            (tree / "kept.txt").write_text("kept")
            for name in (".", "", "../outside", "/abs/file", "a/../../outside"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "no path of a file inside the tree"):
                    commands._write(tree, {"good.txt": b"good", name: b"mine"})
                self.assertEqual((tree.is_dir(), sorted(path.name for path in tree.iterdir())), (True, ["kept.txt"]))  # nothing was written
            self.assertFalse((Path(directory) / "outside").exists())

    def test_a_link_at_the_path_of_a_file_is_replaced_and_never_written_through(self):
        with tempfile.TemporaryDirectory() as directory:
            tree, outside = Path(directory) / "tree", Path(directory) / "outside.txt"
            tree.mkdir()
            outside.write_text("the candidate's link leads here")
            (tree / "bench.c").symlink_to(outside)
            (tree / "dangling").symlink_to(Path(directory) / "nothing")
            (tree / "folder").mkdir()
            (tree / "folder" / "inner").write_text("x")
            commands._write(tree, {"bench.c": b"the original's", "dangling": b"a file", "folder": b"a file too"})
            self.assertEqual(outside.read_text(), "the candidate's link leads here")
            self.assertEqual([((tree / name).is_symlink(), (tree / name).read_bytes()) for name in ("bench.c", "dangling", "folder")],
                             [(False, b"the original's"), (False, b"a file"), (False, b"a file too")])

    def test_the_files_of_two_claims_do_not_lie_on_each_others_path(self):
        one = built.claim(files=[{"path": "shell", "content": "x"}])
        with self.assertRaisesRegex(ValueError, r"files names shell.*has a file on the path of \(shell/build.sh\)"):
            commands.listed([one, {**built.claim(files=[{"path": "shell/build.sh", "content": "y"}]), "id": "second"}])
        commands.listed([one, {**built.claim(files=[{"path": "other/build.sh", "content": "y"}]), "id": "second"}])


class RuleTests(unittest.TestCase):
    """Rules of the first slice that a reviewer could take out without a test noticing."""

    def item(self, **more):
        kept, = commands.listed([built.claim(build=[{"argv": ["make", "configure"]}, {"argv": ["make", "all"], "timeout": 900}], **more)])
        return commands.asked(commands.pending([kept], {"cache_directories": ["/data/ccache"]} if more.get("caches") else {}, 20)[0], True)

    def test_a_run_of_the_command_has_no_network_unless_the_claim_says_so_and_a_step_has_it(self):
        kept, = commands.listed([built.claim(build=[{"argv": ["make"]}])])
        self.assertNotIn("network", commands.check(kept))
        self.assertIs(commands.steps(kept)[0]["network"], True)
        started = []
        with patch.object(commands.core, "_run_process", passing(started)):
            commands._run(Path("."), kept, commands.check(kept))
        self.assertNotIn("network", started[0])  # the run is started as the check says: without
        with_network, = commands.listed([built.claim(network=True)])
        self.assertIs(commands.check(with_network)["network"], True)

    def test_a_step_gets_its_side_its_tree_and_no_more_time_than_the_batch_has_left(self):
        kept, = commands.listed([built.claim(build=[{"argv": ["make"], "timeout": 600}])])
        row, = commands.pending([kept], {"cache_directories": ["/data/ccache"]}, 20)
        item, started = commands.asked(row, False), []
        with patch.object(commands.core, "_run_process", passing(started)):
            for name in ("original", "original_again", "candidate"):
                commands._built(Path("/tree"), item, name, "call-1/" + name, time.monotonic() + 30, {})
            # Whose tree a step runs in (a second run after a stopping signal is recorded by it), the cache directory of
            # its side, and a time limit that ends with the batch.
            self.assertEqual([check[check_executor.TREE] for check in started], ["original", "original", "candidate"])
            self.assertEqual([check[check_sandbox.SIDE] for check in started], ["call-1/original", "call-1/original_again", "call-1/candidate"])
            self.assertTrue(all(1.0 <= check["timeout"] <= 30 for check in started), [check["timeout"] for check in started])
            started.clear()
            plain = commands.asked(commands.pending([kept], {}, 20)[0], True)  # no cache directory: no side is named
            commands._built(Path("/tree"), plain, "original", "call-1/original", time.monotonic() + 3600, {})
            self.assertEqual((check_sandbox.SIDE in started[0], started[0]["timeout"]), (False, 600))

    def test_a_step_that_does_not_pass_ends_the_build_and_the_build_is_not_started_again_for_a_second_claim(self):
        started, done = [], {}
        long = "x" * 50000
        failing = passing(started, status="failed", exit_code=2, stdout=long + "out-end", stderr=long + "err-end")
        with patch.object(commands.core, "_run_process", failing):
            first = commands._built(Path("/tree"), self.item(), "original", None, time.monotonic() + 60, done)
            self.assertEqual(([check["argv"] for check in started], first["status"], first["step"], len(first["steps"])),
                             ([["make", "configure"]], "failed", 1, 1))  # the second step is not run
            # The record keeps the end of what the step printed, not all of it.
            self.assertEqual((len(first["output_tail"]["stdout"]), first["output_tail"]["stdout"][-7:], first["output_tail"]["stderr"][-7:]),
                             (commands.TAIL, "out-end", "err-end"))
            second = commands._built(Path("/tree"), {**self.item(), "id": "second", "path": commands.path("second")}, "original",
                                     None, time.monotonic() + 60, done)
            self.assertEqual((len(started), second), (1, first))  # the same steps in the same tree: what the first build showed
        # Why a step could not be started is kept, and shown.
        unstarted = passing(status="execution_failed", exit_code=None, error="FileNotFoundError: no such program")
        with patch.object(commands.core, "_run_process", unstarted):
            record = commands._built(Path("/tree"), self.item(), "original", None, time.monotonic() + 60, {})
        self.assertEqual((record["status"], record["error"], commands._shown(record)["error"]),
                         ("not_started", "FileNotFoundError: no such program", "FileNotFoundError: no such program"))

    def test_one_run_before_a_job_writes_the_claims_files_and_runs_nothing_after_a_build_that_did_not_pass(self):
        kept, = commands.listed([built.claim(build=[{"argv": ["make"]}], files=[{"path": "shell/build.sh", "content": "mine\n"}])])
        with tempfile.TemporaryDirectory() as directory:
            tree, started = Path(directory), []
            with patch.object(commands.core, "_run_process", passing(started, status="failed", exit_code=2)):
                once = commands.run_once(tree, kept)
            self.assertEqual((tree / "shell" / "build.sh").read_text(), "mine\n")  # into the tree it is given
            self.assertEqual((once["status"], once["build"]["status"], [check["name"] for check in started]),
                             ("not_built", "failed", ["performance-build-kernel-speed-1"]))  # and no run
        # Into the export of a commit too, before its commit, and such an export is lent nothing.
        asked = []

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            tree.mkdir()
            rewrite(tree, {})
            asked.append(((tree / "shell" / "build.sh").read_text(), lent))
            return None
        with patch.object(validity, "export", export), patch.object(commands.core, "_run_process", passing()):
            once = commands.run_once(Path("/checkout"), kept, commit="a" * 40)
        self.assertEqual((asked, once["status"], once["build"]["status"]), ([("mine\n", {"lend": False})], "passed", "built"))

    def test_two_claims_of_a_batch_that_give_one_path_two_contents_end_the_comparison(self):
        def item(identifier, content):
            row, = commands.pending(commands.listed([{**built.claim(files=[{"path": "shell/build.sh", "content": content}]),
                                                      "id": identifier}]), {}, 20)
            return commands.asked(row, False)
        with patch.object(validity, "export", side_effect=AssertionError("a tree was exported")):
            answer = commands.measure_here(Path("/root"), {"root": "/original", "commit": "a" * 40}, {"commit": "c" * 40},
                                           [item("one", "one\n"), item("two", "two\n")], time.monotonic() + 60, False, None)
        self.assertEqual((answer["reason"], answer["files"]), ("contract_files_changed", {}))

    def test_an_author_is_told_at_most_the_places_a_record_keeps(self):
        many = {"step": 1, "places": [{"file": "a.c", "line": line, "word": "error", "sha256": "a" * 64} for line in range(1, 60)]}
        self.assertEqual(len(commands.author_places(many, {"a.c": "a" * 64})["places"]), commands.MAX_PLACES)

    def test_a_bundles_verification_names_its_interpreter_in_a_step_that_is_stated_with_one(self):
        manifest = {"performance_commands": [
            {"argv": ["{python}", "bench.py"], "build": [{"argv": ["{python}", "setup.py", "build"]}, {"argv": ["make"]}]},
            {"argv": ["build/bench"], "build": "prepare"}, {"argv": ["build/bench"]}]}
        verification_bundle._claims_interpreter(manifest, "/venv/bin/python")
        first, second, third = manifest["performance_commands"]
        self.assertEqual((first["argv"][0], [step["argv"][0] for step in first["build"]], second, third),
                         ("/venv/bin/python", ["/venv/bin/python", "make"], {"argv": ["build/bench"], "build": "prepare"},
                          {"argv": ["build/bench"]}))


class ReadingTests(unittest.TestCase):
    """What is read of a failed build's output: bounded, from both ends, with the linker's count."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name).resolve() / "tree"
        (self.tree / "lib").mkdir(parents=True)
        (self.tree / "lib" / "kernel.c").write_text("a\nb\nc\n")

    def test_the_reading_ends_after_a_number_of_error_lines_or_some_seconds_and_says_so(self):
        many = "\n".join("../gone%d.c:1:1: error: x" % number for number in range(commands.MAX_ERROR_LINES + 50))
        read = commands.diagnosis(many + "\nlib/kernel.c:2:1: error: after the bound", self.tree)
        self.assertEqual(read, {"places": [], "places_cut": True})  # the line behind the bound is not read
        within = commands.diagnosis("\n".join("../gone%d.c:1:1: error: x" % number for number in range(50))
                                    + "\nlib/kernel.c:2:1: error: read", self.tree)
        self.assertEqual(([place["line"] for place in within["places"]], "places_cut" in within), ([2], False))
        clock = iter([0.0, 1.0, commands.PLACES_SECONDS + 2.0])
        with patch.object(commands.time, "monotonic", lambda: next(clock)):
            late = commands.diagnosis("lib/kernel.c:1:1: error: x\nlib/kernel.c:2:1: error: y\nlib/kernel.c:3:1: error: z", self.tree)
        self.assertEqual(([place["line"] for place in late["places"]], late["places_cut"]), ([1], True))
        self.assertEqual((commands.MAX_ERROR_LINES, commands.PLACES_SECONDS), (5000, 5.0))

    def test_what_was_found_of_a_name_is_remembered(self):
        walked, real = [], os.walk

        def walk(top, *arguments, **more):
            walked.append(top)
            return real(top, *arguments, **more)
        resolved, realpath = [], os.path.realpath

        def counted(path, *arguments, **more):
            resolved.append(str(path))
            return realpath(path, *arguments, **more)
        text = "\n".join(["lib/kernel.c:%d:1: error: x" % (number % 3 + 1) for number in range(600)]
                         + ["../build/gone.c:1:1: error: y"] * 600)
        with patch.object(commands.os, "walk", walk), patch.object(commands.os.path, "realpath", counted):
            read = commands.diagnosis(text, self.tree)
        self.assertEqual(len(read["places"]), 3)
        self.assertLessEqual(len(walked), 1)  # the tree is listed once, for a name from a build directory
        self.assertLessEqual(len(resolved), 4)  # and a name is looked up once, however many lines name it

    def test_a_linkers_lines_are_counted_and_no_name_is_kept(self):
        text = ("/usr/bin/ld: /tmp/ccA.o: in function `main':\nbench.c:(.text+0x15): undefined reference to `kernel_cost'\n"
                "/usr/bin/ld: bench.c:(.text+0x30): undefined reference to `kernel_cost'\n"
                "ld: error: undefined symbol: kernel_cost\nbench.obj : error LNK2019: unresolved external symbol kernel_cost\n"
                "collect2: error: ld returned 1 exit status\n")
        read = commands.diagnosis(text, self.tree)
        self.assertEqual(read, {"places": [], "undefined_references": 4})
        self.assertNotIn("kernel_cost", str(read))
        self.assertNotIn("undefined_references", commands.diagnosis("lib/kernel.c:1:1: error: x", self.tree))
        # What an author is told of it, and what the evidence side lets through.
        told = commands.author_places({"step": 2, "undefined_references": 4}, {})
        self.assertEqual(told, {"step": 2, "places": [], "benchmark_places": 0, "undefined_references": 4})
        self.assertNotIn("undefined_references", commands.author_places({"step": 2, "undefined_references": "many"}, {}))
        from nanolize import performance_evidence
        item = {"status": "error", "reason": "build_failed", "build_told": {**told, "undefined_references": 4}}
        self.assertEqual(performance_evidence._build_told(item)["build"]["undefined_references"], 4)
        for odd in (0, -1, "4", 10 ** 7, True):
            self.assertNotIn("undefined_references", performance_evidence._build_told(
                {**item, "build_told": {**told, "undefined_references": odd}})["build"])

    def test_a_step_that_prints_more_than_is_read_is_read_at_its_end_too(self):
        # The process runner keeps the end of a stream for a run that asks for it, and for no other.
        prints = [sys.executable, "-c", "import sys\nsys.stderr.write('x' * 200000 + '\\nthe end of it\\n')\nsys.exit(1)"]
        check, = verification._checks([{"name": "step", "argv": prints, "timeout": 60}])
        result = verification._run_process(self.tree, {**check, "_tail_bytes": 4096}, output_limit=65536, stop_on_overflow=False)
        self.assertEqual((result["output_truncated"], len(result["stderr"]), result["stderr_tail"][-15:], len(result["stderr_tail"])),
                         (True, 65536, "\nthe end of it\n", 4096))
        self.assertNotIn("stdout_tail", result)
        plain = verification._run_process(self.tree, check, output_limit=65536, stop_on_overflow=False)
        self.assertFalse({"stderr_tail", "stdout_tail"} & set(plain))
        # A build step asks for it, and its record's places and tail are from the end too.
        noisy = [sys.executable, "-c", "import sys\nsys.stderr.write('warning: x\\n' * 30000 + 'lib/kernel.c:3:1: error: at the end\\n')\n"
                 "sys.exit(1)"]
        kept, = commands.listed([built.claim(build=[{"argv": noisy}])])
        item = commands.asked(commands.pending([kept], {}, 20)[0], True)
        with patch.object(commands, "MAX_BUILD_OUTPUT_BYTES", 65536), patch.object(commands, "BUILD_TAIL_BYTES", 4096):
            record = commands._built(self.tree, item, "original", None, time.monotonic() + 60, {})
        self.assertEqual((record["status"], record["output_truncated"], [(place["file"], place["line"]) for place in record["places"]]),
                         ("failed", True, [("lib/kernel.c", 3)]))
        self.assertTrue(record["output_tail"]["stderr"].endswith("error: at the end\n"))


class ErrorLineTests(unittest.TestCase):
    """The owner's record keeps the lines that say what went wrong, wherever in the output they stand."""

    def test_the_lines_that_hold_an_error_are_kept_beside_the_outputs_end(self):
        # A parallel build: the compiler's error, and behind it the lines of the steps that ran beside it.
        beside = ["[%d/900] Building CXX object src/CMakeFiles/lib.dir/file%d.cpp.o" % (number, number) for number in range(120)]
        output = "\n".join(["[1/900] Building CXX object a.o", "lib/kernel.c:3:16: error: expected expression before ';' token",
                            "    3 |   return 2000 +;", "      |                ^", "compilation terminated.", *beside,
                            "ninja: build stopped: subcommand failed.", "make: *** [all] Error 1"])
        self.assertGreater(len(output) - output.index("error: expected"), commands.TAIL)  # the end alone does not hold it
        kept = commands.error_lines(output)
        self.assertEqual(kept, ["lib/kernel.c:3:16: error: expected expression before ';' token", "    3 |   return 2000 +;",
                                "      |                ^", "compilation terminated.", "make: *** [all] Error 1"])
        self.assertEqual(commands.error_lines("warning: unused\nall good\n"), [])
        many = commands.error_lines("\n".join("f.c:%d:1: error: %s" % (number, "x" * 500) for number in range(100)))
        self.assertEqual((len(many), {len(line) for line in many}), (commands.MAX_ERROR_KEPT, {commands.MAX_ERROR_LINE}))
        # A failed step's record has them, the record of the claim and of the criterion too.
        failing = passing(status="failed", exit_code=1, stdout="", stderr=output)
        kept_claim, = commands.listed([built.claim(build=[{"argv": ["ninja"]}])])
        row, = commands.pending([kept_claim], {}, 20)
        with patch.object(commands.core, "_run_process", failing), tempfile.TemporaryDirectory() as directory:
            record = commands._built(Path(directory), commands.asked(row, True), "original", None, time.monotonic() + 60, {})
        self.assertEqual((record["error_lines"], "error: expected" in record["output_tail"]["stderr"]), (kept, False))
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": []}, "builds": {"original": record}})
        self.assertEqual((frozen["reason"], frozen["error_lines"]), ("build_failed_on_original", kept))
        measured = commands.frozen(row, {"reason": None, "builds": {"original": {"status": "built", "seconds": 1.0, "steps": []}},
                                         "runs": {"original": [run({"rows_per_second": 500.0})] * 3}})
        measured["numbers"][0]["id"] = "perf-1"
        entry, = commands.compared(measured, {"reason": None, "runs": {"original": [], "candidate": []}, "builds": {
            "original": {"status": "built", "seconds": 1.0, "steps": []}, "candidate": record}})
        self.assertEqual((entry["reason"], entry["error_lines"]), ("build_failed", kept))
        # They are the owner's: what an author may be told has no line of them.
        self.assertNotIn("expected expression", str(commands.author_places(entry["build"], {})))


class SharedBuildTests(unittest.TestCase):
    """A build that several claims of a batch share is built once, and asked for once."""

    def rows(self, count, **more):
        claims = [{**built.claim(build=built.BUILD, argv=["build/bench", str(number)], **more), "id": "claim-%d" % number}
                  for number in range(count)]
        return commands.pending(commands.listed(claims), {}, 20)

    def test_each_distinct_build_counts_once_in_what_a_batch_asks_for(self):
        limits, runs = 60 + 120, 3 * 60
        one = [commands.asked(row, True) for row in self.rows(1)]
        eight = [commands.asked(row, True) for row in self.rows(8)]
        self.assertEqual((commands.batch_seconds(one), commands.batch_seconds(eight)), (limits + runs, limits + 8 * runs))
        self.assertEqual(sum(item["batch_seconds"] for item in eight), 8 * (limits + runs))  # each claim alone asks for its build
        # A comparison: three arms of the one build, and every claim's runs.
        compared = [commands.asked(row, False) for row in self.rows(4)]
        self.assertEqual(commands.batch_seconds(compared), 3 * limits + 4 * 3 * (2 * 60 + 60))
        # Another build is another build, the longest asking of one build counts, and a claim without a build asks as it did.
        other, = commands.pending(commands.listed([{**built.claim(build=[{"argv": ["make"], "timeout": 300}]), "id": "other"}]), {}, 20)
        plain, = commands.pending(commands.listed([{**built.claim(), "id": "plain"}]), {}, 20)
        timed = {**self.rows(1)[0], "build_seconds": 10.0}
        mixed = [commands.asked(row, True) for row in (*self.rows(2), other, plain, timed)]
        self.assertEqual(commands.batch_seconds(mixed), limits + 300 + 5 * runs)
        # Whichever of them comes first: the claim whose original was timed asks less for the same build.
        self.assertEqual(commands.batch_seconds([commands.asked(timed, True), commands.asked(self.rows(1)[0], True)]), limits + 2 * runs)
        self.assertEqual(commands.batch_seconds([commands.asked(timed, True)]), (2 * 10.0 + 60) + runs)
        self.assertEqual(commands.batch_seconds([commands.asked(plain, False)]), 3 * (60 + 60))
        self.assertEqual(commands.batch_seconds([]), 0)

    def test_the_job_and_the_trial_ask_a_node_for_that(self):
        files, sent = [commands.asked(row, True) for row in self.rows(3)], []

        class Remote:
            def batch_seconds(self, seconds, measured=None):
                return seconds

            def call(self, function, seconds, **arguments):
                sent.append(seconds)
                return {"node": {}, "seconds": 0.0, "reason": None,
                        "files": {item["path"]: {"reason": None, "runs": {"original": []}} for item in arguments["files"]}}
        with patch.object(check_executor, "remote", return_value=Remote()):
            performance._batch(Path("/root"), {"root": "/original", "commit": "a" * 40}, {}, files, {}, SETTINGS,
                               time.time() + 10 ** 6, True, None)
        self.assertEqual(sent, [300 + commands.batch_seconds(files)])
        self.assertEqual(commands.batch_seconds(files), (60 + 120) + 3 * 3 * 60)
        # The trial before a job, of three claims that share the build: one run of each side, and the build once.
        plan = {"manifest": {"performance_commands": commands.listed([
            {**built.claim(build=built.BUILD, argv=["build/bench", str(number)]), "id": "claim-%d" % number} for number in range(3)])}}
        asked = []

        def on_node(settings, found, directory, tree, checks, queue, seconds, heard=None, measure=None):
            asked.append(seconds)
            return None, {"cause": None, "message": "no node"}
        with tempfile.TemporaryDirectory() as directory, patch.object(check_trial, "_on_node", on_node):
            (Path(directory) / "bench").mkdir()
            (Path(directory) / "bench" / "bench.c").write_text(built.BENCH)
            check_trial._commands(plan, {"prepare_checks": [], "run_seconds": 30, "queue_seconds": 600}, {"kind": "slurm"},
                                  {"kind": "slurm"}, Path("/trial"), Path(directory), "a" * 40, None, {"status": "not_needed"}, 45)
        self.assertEqual(asked, [check_trial.COMMAND_MARGIN + (60 + 120) + 3 * 60])


class ProductTests(unittest.TestCase):
    """What a build created in a tree, and taking it out of another."""

    def test_the_products_are_the_paths_the_build_created_and_only_files_are_taken_out(self):
        with tempfile.TemporaryDirectory() as directory:
            tree, other = Path(directory) / "original", Path(directory) / "candidate"
            for root in (tree, other):
                for name, text in {"lib/kernel.c": "source", "config.h": "before", "bench/bench.c": "bench", ".git/index": "git's"}.items():
                    (root / name).parent.mkdir(parents=True, exist_ok=True)
                    (root / name).write_text(text)
            before = commands._listed(tree)
            self.assertEqual(sorted(before), ["bench/bench.c", "config.h", "lib/kernel.c"])  # nothing of Git's store
            (tree / "build").mkdir()
            (tree / "build" / "kernel.o").write_text("object")
            (tree / "build" / "bench").write_text("program")
            (tree / "config.h").write_text("written again by the build")
            (tree / "bench" / "bench.c").write_text("touched by the build")
            (tree / "lib" / "link").symlink_to(tree / "lib" / "kernel.c")
            (tree / "out").symlink_to(tree / "build")  # a link to a directory is a path the build created too
            # What the tree held before the build is no product of it, however the build wrote into it: the
            # header it stamped and the source it touched are the project's files.
            products = commands._products(tree, before)
            self.assertEqual(products, ["build/bench", "build/kernel.o", "lib/link", "out"])
            # The candidate holds some of them: a committed object, a link, a directory where a product is a file,
            # and its own config, which stays as its author left it.
            (other / "build" / "bench").mkdir(parents=True)
            (other / "build" / "kernel.o").write_text("an object the candidate committed")
            (other / "lib" / "link").symlink_to(other / "lib" / "kernel.c")
            (other / "config.h").write_text("the candidate's own")
            (other / "out").write_text("a file where the build makes a link")
            removed = commands._without(other, products)
            self.assertEqual(removed, {"other": 2, "link": 1})  # the object (no compiled file by its bytes), the file and the link
            self.assertEqual(sorted(path.relative_to(other).as_posix() for path in other.rglob("*") if not path.is_dir() and ".git" not in path.parts),
                             ["bench/bench.c", "config.h", "lib/kernel.c"])
            self.assertEqual((other / "config.h").read_text(), "the candidate's own")
            self.assertTrue((other / "build" / "bench").is_dir())
            self.assertEqual(commands._without(other, products), {})  # nothing is left at those paths


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class LentTests(built.Project):
    """A tree in which a claim is built is lent nothing of the job's preparation, on either side."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.slow = cls.commit("slow", {"lib/kernel.c": built.KERNEL % 4000})
        # What the job's preparation left in the checkout, which Git ignores: the program (marked), the cache of a
        # configuration, and a library that is lent by its name.
        (cls.root / "build").mkdir()
        (cls.root / "build" / "bench").write_text(MARKED)
        (cls.root / "build" / "bench").chmod(0o755)
        (cls.root / "build" / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/somewhere/else\n")
        (cls.root / "lib" / "libkernel.so").write_bytes(b"\x7fELF a library the preparation built")
        (cls.root / ".git" / "info" / "exclude").write_text("*.so\n")
        cls.prepared, _ = baseline_guard._prepared(cls.root, ["build/bench", "build/CMakeCache.txt"])
        assert [entry["path"] for entry in cls.prepared] == ["build/CMakeCache.txt", "build/bench"], cls.prepared
        assert git_clean(cls.root)

    def frozen_with(self, *claims):
        manifest = {"performance_commands": commands.listed(list(claims), self.root)}
        pending = commands.pending(manifest["performance_commands"], manifest, 20, self.root)
        found = commands.freeze(self.root, self.head, pending, SETTINGS, time.time() + 600, prepared=self.prepared)
        contract = performance.build_contract(self.root, SETTINGS, self.head, None, [], {}, 0.0, scope="declared", claims=[],
                                              commands=found["rows"], commands_place=found["place"])
        return manifest, found, contract

    def test_the_original_is_built_here_whatever_the_preparation_left_and_a_claim_without_a_build_is_lent_it(self):
        trusting = built.claim(build=TRUSTING)
        # A claim without a build runs what the preparation left, as on main; the freeze lends it now too.
        plain = {**built.claim(argv=["sh", "-c", "test -e lib/libkernel.so && build/bench"]), "id": "plain"}
        manifest, found, contract = self.frozen_with(trusting, plain)
        first, second = found["rows"]
        self.assertEqual((first["status"], first["numbers"][0]["original"], second["status"], second["numbers"][0]["original"]),
                         ("measured", 500.0, "measured", 250.0))  # built here: 500; the preparation's program: 250
        self.assertGreater(first["build_seconds"], 0)
        # A comparison: both sides of the built claim are built here, so a candidate twice as slow is slower. (Lent
        # the preparation's program, the original ran that and printed 250 too, and the candidate passed.)
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}
        record = performance.compare(config, {}, contract, original={"root": self.root, "commit": self.head, "prepared": self.prepared},
                                     candidate={"root": self.root, "commit": self.slow}, deadline=time.time() + 600)
        entry = record["benchmarks"][0]
        self.assertEqual((entry["status"], entry["original"], entry["original_again"], entry["candidate"]), ("slower", 500.0, 500.0, 250.0))
        # The claim without a build is as on main: its original was lent the preparation's program, and a candidate's
        # side is lent nothing of a preparation, so its command finds no program there.
        self.assertEqual((record["benchmarks"][1]["status"], record["benchmarks"][1]["reason"]), ("error", "command_failed"))

    def test_a_build_that_refuses_a_cache_it_did_not_write_or_a_library_it_did_not_build_finds_none(self):
        refusing = built.claim(build=[{"argv": ["sh", "-c", "test ! -e build/CMakeCache.txt && test ! -e lib/libkernel.so && mkdir -p build "
                                                "&& cc -O1 -o build/bench bench/bench.c lib/kernel.c"], "timeout": 120}])
        _, found, _ = self.frozen_with(refusing)
        row, = found["rows"]
        self.assertEqual((row["status"], row.get("reason"), row["numbers"][0]["original"]), ("measured", None, 500.0))

    def test_the_trees_of_built_claims_are_asked_for_without_anything_lent(self):
        asked = []

        def export(source, commit, frozen, tree, deadline, rewrite=None, files=(), **lent):
            asked.append((("built " if tree.parent.name == "built" else "") + tree.name, lent))
            (tree / "bench").mkdir(parents=True)
            (tree / "bench" / "bench.c").write_text(built.BENCH)
            return None
        rows = commands.pending(commands.listed([built.claim(build=TRUSTING), {**built.claim(), "id": "plain"}]), {}, 20)
        with patch.object(validity, "export", export), patch.object(commands, "_runs", return_value={"reason": None, "runs": {}}):
            commands.measure_here(self.root, {"root": str(self.root), "commit": self.head, "prepared": self.prepared},
                                  {"commit": self.slow}, [commands.asked(row, False) for row in rows], time.monotonic() + 60, False, None)
        lent = {"prepared": self.prepared}
        self.assertEqual(asked, [("original", lent), ("built original", {"lend": False}), ("built original_again", {"lend": False}),
                                 ("candidate", {}), ("built candidate", {"lend": False})])
        # And an export that is told so lends nothing: neither the recorded files nor the library by its name.
        with tempfile.TemporaryDirectory() as directory:
            for name, more in (("lent", {}), ("clean", {"lend": False})):
                tree = Path(directory) / name
                self.assertIsNone(validity.export(self.root, self.head, None, tree, time.monotonic() + 60, prepared=self.prepared, **more))
                self.assertEqual(((tree / "build" / "bench").exists(), (tree / "lib" / "libkernel.so").exists()),
                                 (name == "lent",) * 2)


def git_clean(root):
    return built.git(root, "status", "--porcelain") == ""


@unittest.skipUnless(built.COMPILER, "needs a C compiler and a shell")
class CommittedProductTests(built.Project):
    """A candidate that commits a product of the build is built from its own source all the same."""

    def test_an_object_the_candidate_committed_beside_a_slower_source_is_taken_out_before_its_build(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["cc", "-O1", "-c", "-o", str(Path(directory) / "kernel.o"), "lib/kernel.c"], cwd=self.root, check=True,
                           env={"PATH": built.TOOLS})
            compiled = (Path(directory) / "kernel.o").read_bytes()  # from the original's source, which an author is lent
        built.git(self.root, "checkout", "-q", "-b", "prebuilt", self.head)
        try:
            (self.root / "lib" / "kernel.c").write_text(built.KERNEL % 4000)
            (self.root / "build").mkdir()
            (self.root / "build" / "kernel.o").write_bytes(compiled)
            built.git(self.root, "add", "-A")
            built.git(self.root, "add", "-f", "build/kernel.o")  # a candidate's commit takes ignored files too
            built.git(self.root, "commit", "-q", "-m", "prebuilt")
            prebuilt = built.git(self.root, "rev-parse", "HEAD")
        finally:
            built.git(self.root, "checkout", "-q", "-f", self.head)
            shutil.rmtree(self.root / "build", ignore_errors=True)
        honest = self.commit("honest-slow", {"lib/kernel.c": built.KERNEL % 4000})
        manifest, found, contract = self.frozen(built.claim(build=STAMPS))
        self.assertEqual(found["rows"][0]["numbers"][0]["original"], 500.0)
        record = self.compare(manifest, contract, prebuilt)
        entry, = record["benchmarks"]
        # Linked with the committed object it printed the original's 500 and passed.
        self.assertEqual((entry["status"], entry["candidate"], entry["slower_percent"]), ("slower", 250.0, 100.0))
        listed, = record["commands"]
        self.assertEqual((listed["builds"]["candidate"]["products_removed"], "products_removed" in listed["builds"]["original"]), (1, False))
        # A candidate that holds no product of the build is built as it is, and its record names none.
        plain = self.compare(manifest, contract, honest)
        self.assertEqual((plain["benchmarks"][0]["status"], "products_removed" in plain["commands"][0]["builds"]["candidate"]),
                         ("slower", False))

    def test_a_candidate_that_dropped_what_only_the_benchmark_calls_is_told_how_many_names_the_linker_missed(self):
        dropped = self.commit("dropped", {"lib/kernel.c": '#include "kernel.h"\nlong kernel_price(void) { return 2000; }\n'})
        manifest, _, contract = self.frozen(built.claim(build=built.BUILD))
        entry, = self.compare(manifest, contract, dropped)["benchmarks"]
        self.assertEqual((entry["status"], entry["reason"], entry["build"]["step"], entry["build"].get("places")),
                         ("error", "build_failed", 2, None))  # the linker names no line of a file
        self.assertGreaterEqual(entry["build"]["undefined_references"], 1)
        told = commands.author_places(entry["build"], {})
        self.assertEqual((told["places"], told["undefined_references"]), ([], entry["build"]["undefined_references"]))


if __name__ == "__main__":
    unittest.main()
