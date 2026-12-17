# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A number of a command claim that the verifier measures itself (performance_commands: ``measured``).

Some projects claim that a command is fast and have no benchmark that prints a figure. Main recorded how long
every run took and compared nothing by it. A number may now name what is measured of the run's process itself:
the seconds it took, its processor seconds, its largest resident set.
"""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import performance, performance_commands as commands, verification

SETTINGS = {"tolerance_percent": 20, "repetitions": 3, "max_repairs": 2}
# The project's tool: it works as long as its library says, and prints no figure.
TOOL = ("import time\nimport pkg\nuntil = time.process_time() + pkg.WORK\nwhile time.process_time() < until:\n    pass\nprint('done')\n")


def claim(**more):
    return {"id": "tool-speed", "measures": "How long the tool works on its input.", "argv": [sys.executable, "-B", "tool.py"],
            "scripts": ["tool.py"], "gpus": 0, "timeout": 60, "env": {"PYTHONPATH": "."},
            "numbers": [{"name": "cpu", "measured": "cpu_seconds", "tolerance_percent": 100}], **more}


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *arguments],
                          check=True, capture_output=True, text=True).stdout.strip()


class DeclarationTests(unittest.TestCase):
    def test_a_measured_number_names_what_is_measured_and_lower_is_better(self):
        kept, = commands.listed([claim(numbers=[
            {"name": "seconds", "measured": "wall_seconds"}, {"name": "cpu", "measured": "cpu_seconds", "direction": "lower",
                                                              "tolerance_percent": 30, "max_spread_percent": 12},
            {"name": "memory_mib", "measured": "peak_rss_mib"}, {"name": "printed", "regex": r"took ([0-9.]+) s", "direction": "lower"}])])
        self.assertEqual(kept["numbers"], [
            {"name": "seconds", "measured": "wall_seconds", "direction": "lower"},
            {"name": "cpu", "measured": "cpu_seconds", "direction": "lower", "tolerance_percent": 30, "max_spread_percent": 12},
            {"name": "memory_mib", "measured": "peak_rss_mib", "direction": "lower"},
            {"name": "printed", "regex": r"took ([0-9.]+) s", "direction": "lower"}])
        self.assertEqual(commands.MEASURED, ("wall_seconds", "cpu_seconds", "peak_rss_mib"))
        row, = commands.pending([kept], {}, 20)
        self.assertEqual([number.get("measured") for number in row["numbers"]], ["wall_seconds", "cpu_seconds", "peak_rss_mib", None])
        self.assertEqual(commands.asked(row, True)["numbers"][0], {"name": "seconds", "measured": "wall_seconds"})
        # A contract holds such a row.
        frozen = commands.frozen(row, {"reason": None, "runs": {"original": [
            {"status": "passed", "exit_code": 0, "seconds": 1.0, "numbers": {"seconds": 1.0, "cpu": 0.9, "memory_mib": 20.0, "printed": 1.0},
             "missing": [], "output_truncated": False}] * 3}})
        with tempfile.TemporaryDirectory() as directory:
            performance.write_contract(directory, performance.build_contract(
                Path(directory), SETTINGS, "0" * 40, None, [], {}, 0.0, scope="declared", claims=[], commands=[frozen]))
            self.assertEqual([number.get("measured") for number in performance.contract(directory)["commands"][0]["numbers"]],
                             ["wall_seconds", "cpu_seconds", "peak_rss_mib", None])
        for number, message in (
                ({"name": "n", "measured": "wall_seconds", "regex": "(x)"}, "is measured by the verifier and is an object"),
                ({"name": "n", "measured": "wall_seconds", "json": "a"}, "is measured by the verifier"),
                ({"name": "n", "measured": "seconds"}, "measured must be one of wall_seconds, cpu_seconds, peak_rss_mib"),
                ({"name": "n", "measured": "wall_seconds", "direction": "higher"}, 'direction of a measured number is "lower"'),
                ({"name": "Peak", "measured": "wall_seconds"}, "name must be 1 to 40"),
                ({"name": "n", "measured": "wall_seconds", "tolerance_percent": 0}, "tolerance_percent must be a number above 0"),
                # A number that names no way at all, and one that names two, is refused as before.
                ({"name": "n", "direction": "lower"}, "exactly one of regex and json"),
                ({"name": "n", "regex": "(x)", "json": "a", "direction": "lower"}, "exactly one of regex and json")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, "tool-speed: number #1.*" + message):
                commands.listed([claim(numbers=[number])])
        with self.assertRaisesRegex(ValueError, "memory is an object"):
            commands.listed([claim(memory={"measured": "peak_rss_mib"})])  # the memory figure is one the command prints


class RunTests(unittest.TestCase):
    def test_a_run_is_asked_for_what_the_system_counted_only_where_a_number_is_measured(self):
        started = []

        def process(tree, check, **more):
            started.append(check.get("_usage"))
            return {"name": check["name"], "status": "passed", "exit_code": 0, "stdout": "took 2.5 s\n" + "x" * 10, "stderr": "",
                    "duration_seconds": 2.6, "usage": {"wall_seconds": 2.55, "cpu_seconds": 2.4, "peak_rss_mib": 31.5}, **self.more}
        self.more = {}
        measured, = commands.listed([claim(numbers=[{"name": "seconds", "measured": "wall_seconds"},
                                                    {"name": "cpu", "measured": "cpu_seconds"},
                                                    {"name": "memory_mib", "measured": "peak_rss_mib"},
                                                    {"name": "printed", "regex": r"took ([0-9.]+) s", "direction": "lower"}])])
        plain, = commands.listed([claim(numbers=[{"name": "printed", "regex": r"took ([0-9.]+) s", "direction": "lower"}])])
        with patch.object(commands.core, "_run_process", process):
            found = commands._run(Path("."), measured, commands.check(measured))
            self.assertEqual((found["numbers"], found["missing"]),
                             ({"seconds": 2.55, "cpu": 2.4, "memory_mib": 31.5, "printed": 2.5}, []))
            self.assertNotIn("usage", found)
            commands._run(Path("."), plain, commands.check(plain))
            self.assertEqual(started, [True, None])  # a claim without a measured number asks for nothing
            # A run that printed more than is read: its patterns find nothing, and what was measured of it stands.
            self.more = {"output_truncated": True}
            found = commands._run(Path("."), measured, commands.check(measured))
            self.assertEqual((found["numbers"], found["missing"]),
                             ({"seconds": 2.55, "cpu": 2.4, "memory_mib": 31.5, "printed": None}, ["printed"]))
            # A run that did not pass has no number, measured or printed; one for which nothing was counted lacks it.
            self.more = {"status": "failed", "exit_code": 1}
            self.assertEqual(set(commands._run(Path("."), measured, commands.check(measured))["numbers"].values()), {None})
            self.more = {"usage": None}
            self.assertEqual(commands._run(Path("."), measured, commands.check(measured))["missing"], ["seconds", "cpu", "memory_mib"])

    @unittest.skipUnless(hasattr(__import__("os"), "wait4"), "needs the usage of a reaped process")
    def test_the_process_runner_takes_the_seconds_the_processor_time_and_the_resident_set_as_it_reaps_the_process(self):
        works = ("import time\nheld = bytearray(64 * 1024 * 1024)\nfor index in range(0, len(held), 4096):\n    held[index] = 1\n"
                 "until = time.process_time() + 0.3\nwhile time.process_time() < until:\n    pass\ntime.sleep(0.2)\nprint('done')\n")
        check, = verification._checks([{"name": "run", "argv": [sys.executable, "-c", works], "timeout": 60}])
        with tempfile.TemporaryDirectory() as directory:
            result = verification._run_process(Path(directory), {**check, "_usage": True})
            used = result["usage"]
            self.assertEqual((result["status"], result["exit_code"], result["stdout"], sorted(used)),
                             ("passed", 0, "done\n", ["cpu_seconds", "peak_rss_mib", "wall_seconds"]))
            self.assertTrue(0.3 <= used["cpu_seconds"] < 5 and used["wall_seconds"] >= 0.5 and used["wall_seconds"] <= result["duration_seconds"]
                            and 64 <= used["peak_rss_mib"] < 2048, used)
            self.assertNotIn("usage", verification._run_process(Path(directory), check))  # a check that does not ask
            # The exit status is the process's own, as without it; and the limits of a step do not stand in its way.
            fails, = verification._checks([{"name": "run", "argv": [sys.executable, "-c", "import sys; sys.exit(3)"], "timeout": 60}])
            failed = verification._run_process(Path(directory), {**fails, "_usage": True})
            self.assertEqual((failed["status"], failed["exit_code"], "usage" in failed), ("failed", 3, True))
            limited = verification._run_process(Path(directory), {**verification.limited(check), "_usage": True})
            self.assertEqual((limited["status"], limited["usage"]["peak_rss_mib"] >= 64), ("passed", True))


class MeasuredProjectTests(unittest.TestCase):
    """A project whose tool prints no figure: its processor time is frozen and compared."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name).resolve() / "tree"
        (cls.root / "pkg").mkdir(parents=True)
        (cls.root / "pkg" / "__init__.py").write_text("WORK = 0.15\n")
        (cls.root / "tool.py").write_text(TOOL)
        git(cls.root, "init", "-q", ".")
        git(cls.root, "add", "-A")
        git(cls.root, "commit", "-q", "-m", "original")
        cls.head = git(cls.root, "rev-parse", "HEAD")
        git(cls.root, "checkout", "-q", "-b", "slow", cls.head)
        (cls.root / "pkg" / "__init__.py").write_text("WORK = 0.75\n")
        git(cls.root, "commit", "-q", "-am", "slow")
        cls.slow = git(cls.root, "rev-parse", "HEAD")
        git(cls.root, "checkout", "-q", "-f", cls.head)

    def test_a_tool_that_prints_no_figure_is_measured_by_its_processor_time_and_a_slower_one_is_slower(self):
        manifest = {"performance_commands": commands.listed([claim()], self.root)}
        pending = commands.pending(manifest["performance_commands"], manifest, 20, self.root)
        found = commands.freeze(self.root, self.head, pending, SETTINGS, time.time() + 600)
        row, = found["rows"]
        number, = row["numbers"]
        self.assertEqual((row["status"], number["criterion"], number["measured"], len(number["samples"])), ("measured", True, "cpu_seconds", 3))
        self.assertTrue(0.15 <= number["original"] < 0.6, number)  # the work, and what starting an interpreter costs
        contract = performance.build_contract(self.root, SETTINGS, self.head, None, [], {}, 0.0, scope="declared", claims=[],
                                              commands=found["rows"], commands_place=found["place"])
        config = {"performance": {**SETTINGS, "scope": "declared", "claims": []}, "manifest": manifest}
        for commit, status in ((self.head, "passed"), (self.slow, "slower")):
            record = performance.compare(config, {}, contract, original={"root": self.root, "commit": self.head},
                                         candidate={"root": self.root, "commit": commit}, deadline=time.time() + 600)
            entry, = record["benchmarks"]
            self.assertEqual((entry["status"], entry["direction"]), (status, "lower"), entry)
        self.assertGreater(entry["slower_percent"], 100)  # five times the work

    def test_the_page_says_how_such_a_number_is_written(self):
        root = Path(__file__).resolve().parents[1]
        page = " ".join((root / "skills" / "nanolize-run" / "references" / "owner-checks.md").read_text(encoding="utf-8").split())
        for words in ('`{"name": "seconds", "measured": "wall_seconds"}` in the place of a pattern',
                      "`wall_seconds`: from the start of the command to the end of the last process it started",
                      "the claim says `over_limit` with the limit `seconds`",
                      "`cpu_seconds`: the processor time of every process the command started, also one it did not wait for",
                      "a command that holds less than about ten reads as that for `peak_rss_mib`",
                      "no `regex` or `json` stands beside `measured`"):
            self.assertIn(words, page)


if __name__ == "__main__":
    unittest.main()
