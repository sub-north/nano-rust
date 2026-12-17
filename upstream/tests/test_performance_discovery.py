# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The finder of what a project says and measures about its own performance (performance_discovery).

It lists candidates for the claims of the ``performance`` setting and decides nothing. The rules
held here: it reads the files Git tracks as data and imports and executes nothing of them; it
follows no link and opens nothing that is no regular file; it assumes no file name or place; its
order is the same everywhere; and every bound it reaches is said in the result.
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from nanolize import cli, mcp_server, operations
from nanolize import performance_discovery as discovery

# Every Python file of a fixture would leave this file behind if it were imported or run.
MARK = "import pathlib\npathlib.Path(__file__).with_name('EXECUTED').write_text('x')\n"


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "project"
        self.root.mkdir()

    def write(self, files):
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text if isinstance(text, bytes) else text.encode())

    def git(self, *arguments):
        return subprocess.check_output(["git", *arguments], cwd=self.root, stderr=subprocess.PIPE, text=True).strip()

    def commit(self):
        if not (self.root / ".git").exists():
            self.git("init", "--quiet", "--initial-branch=main")
            self.git("config", "user.name", "Fixture")
            self.git("config", "user.email", "fixture@example.test")
        self.git("add", "-A", ".")
        self.git("commit", "--quiet", "--allow-empty", "-m", "Fixture")

    def found(self):
        result = discovery.discover_performance_claims(self.root)
        self.assertEqual(list(self.root.rglob("EXECUTED")), [], "a file of the repository was run")
        return result

    def rows(self, result, kind=None):
        return [(item["kind"], item["file"], item["line"], item["text"]) for item in result["candidates"]
                if kind is None or item["kind"] == kind]


class LayoutTests(Fixture):
    """Projects keep what they say and what they measure in different places."""
    def test_a_readme_sentence_and_a_tools_script_with_benchmark_functions_in_tests(self):
        self.write({
            "README.md": "# Vision\n\n* Models can be exported.\n* It [trains much faster](https://example.test/b.html).\n",
            "docs/notes/benchmarks.md": "# Benchmarks\n\nWe measure the training throughput of one model.\n\n"
                                        "| Implementation | Throughput (img/s) |\n|---|---|\n| ours | 62 |\n",
            "tools/benchmark.py": MARK + "import argparse\n\n\ndef benchmark_train(args):\n    pass\n\n\n"
                                         "def benchmark_eval(args):\n    pass\n\n\nif __name__ == '__main__':\n    benchmark_train(None)\n",
            "vision/data/loader.py": MARK + "def load():\n    return 1\n",
            "tests/layers/test_ops.py": MARK + "import timeit\nimport unittest\n\n\ndef benchmark_paste():\n"
                                               "    def bench():\n        pass\n    timeit.timeit(bench, number=1)\n\n\n"
                                               "class TestOps(unittest.TestCase):\n    def test_paste(self):\n        pass\n",
        })
        self.commit()
        result = self.found()
        self.assertEqual(result["operation"], "performance_claim_candidates")
        self.assertEqual(result["git_head"], self.git("rev-parse", "HEAD"))
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        self.assertEqual(self.rows(result), [
            ("statement", "README.md", 4, "* It [trains much faster](https://example.test/b.html)."),
            ("statement", "docs/notes/benchmarks.md", 1, "# Benchmarks"),
            ("statement", "docs/notes/benchmarks.md", 3, "We measure the training throughput of one model."),
            ("statement", "docs/notes/benchmarks.md", 5, "| Implementation | Throughput (img/s) |"),
            ("benchmark", "docs/notes/benchmarks.md", 1, "docs/notes/benchmarks.md"),
            ("benchmark", "tests/layers/test_ops.py", 3, "import timeit"),
            ("benchmark", "tests/layers/test_ops.py", 7, "benchmark_paste"),
            ("benchmark", "tools/benchmark.py", 1, "tools/benchmark.py"),
            ("benchmark", "tools/benchmark.py", 6, "benchmark_train"),
            ("benchmark", "tools/benchmark.py", 10, "benchmark_eval"),
        ])
        reasons = {(item["file"], item["line"]): item["reason"] for item in result["candidates"]}
        self.assertEqual(reasons[("README.md", 4)], "compares speeds: faster")
        self.assertEqual(reasons[("docs/notes/benchmarks.md", 3)], "names a measure: throughput (under a heading on performance)")
        self.assertEqual(reasons[("tools/benchmark.py", 1)], "its name says benchmark")
        self.assertEqual(reasons[("tools/benchmark.py", 6)], "a function named benchmark_*")
        # Code that times something in a test file says where it sits: it is, as a rule, no benchmark of the project's.
        self.assertEqual(reasons[("tests/layers/test_ops.py", 3)], "uses timeit (in a test file)")
        self.assertEqual(reasons[("tests/layers/test_ops.py", 7)], "a function named benchmark_* (in a test file)")
        self.assertEqual(result["summary"], {"files": 5, "files_read": 5, "files_read_by_language": {"python": 3}, "statement": 4, "benchmark": 6,
                                             "automation": 0})

    def test_a_benchmark_suite_below_the_tests_is_told_from_a_timing_helper_in_an_ordinary_test(self):
        fixture = "def test_parse(benchmark):\n    benchmark(len, 'x')\n"
        helper = "import timeit\n\n\ndef test_fast():\n    assert timeit.timeit(len, number=1) < 1\n"
        self.write({
            "README.md": "# Tiny\n\nIt is small.\n",
            "docs/development.rst": "Development\n===========\n\nRun the tests with ``pytest tests/test_core.py``.\n\n"
                                    "The load benchmarks are run with::\n\n    $ python -m tests.benchmark_list --bare\n",
            ".github/workflows/benchmark.yml": "name: Benchmark\njobs:\n  run:\n    steps:\n"
                                               "      - run: pytest tests/prof/perf --codspeed\n"
                                               "      - run: pytest tests/test_core.py\n",
            "tests/test_core.py": MARK + helper,                  # an ordinary test that times something
            "tests/test_benchmarks.py": MARK + fixture,          # a suite: pytest-benchmark's fixture
            "tests/prof/perf/test_structs.py": MARK + helper,    # the workflow runs its directory to measure
            "tests/benchmark_list.py": MARK + "import timeit\n",  # a script beside the tests, which the document names
            "tests/benchmarks/bench_json.py": MARK + "def bench_dump():\n    pass\n",  # no test file, in a directory named for it
            "tests/benchmarks/test_load.py": MARK + helper,      # a test file there, which nothing names
            "tests_speed.py": MARK + helper,                     # collected as tests by its name, wherever it lies
            "benchmarks/test_bench.py": MARK + helper,           # a benchmark directory's files are named test_* for pytest
            "benchmarks/examples/large.py": MARK + "import timeit\n",
            "examples/timing.py": MARK + "import timeit\n",
            "docs/examples/speed.rst": "Speed\n=====\n\nIt is 3x faster.\n",
        })
        self.commit()
        result = self.found()
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        reasons = {}
        for item in result["candidates"]:
            if item["kind"] == "benchmark":
                reasons.setdefault(item["file"], []).append(item["reason"])
        self.assertEqual(reasons, {
            ".github/workflows/benchmark.yml": ["its name says benchmark"],
            "benchmarks/": ["a directory whose name says benchmark: 2 files"],
            "benchmarks/examples/large.py": ["uses timeit"],
            "benchmarks/test_bench.py": ["its name says bench", "uses timeit"],
            "docs/examples/speed.rst": ["its name says speed (in an example)"],
            "examples/timing.py": ["its name says timing (in an example)", "uses timeit (in an example)"],
            "tests/benchmark_list.py": ["its name says benchmark (named in docs/development.rst)",
                                        "uses timeit (named in docs/development.rst)"],
            # A directory says nothing of where it sits: its files do.
            "tests/benchmarks/": ["a directory whose name says benchmark: 2 files"],
            "tests/benchmarks/bench_json.py": ["its name says bench", "a function named bench_*"],
            "tests/benchmarks/test_load.py": ["uses timeit (in a test file)"],
            "tests/prof/perf/": ["a directory whose name says perf: 1 file"],
            "tests/prof/perf/test_structs.py": ["uses timeit (named in .github/workflows/benchmark.yml)"],
            "tests/test_benchmarks.py": ["its name says benchmark", "uses pytest-benchmark (its fixture or its marker)"],
            # The document and the workflow name it in lines that run the tests: no word of measuring there.
            "tests/test_core.py": ["uses timeit (in a test file)"],
            "tests_speed.py": ["its name says speed (in a test file)", "uses timeit (in a test file)"],
        })
        # A statement and a line of the automation say nothing of where they sit.
        others = {(item["kind"], item["file"], item["line"]): item["reason"] for item in result["candidates"]
                  if item["kind"] != "benchmark"}
        self.assertEqual(others, {
            ("statement", "docs/development.rst", 6): "names a measure: benchmarks",
            ("statement", "docs/examples/speed.rst", 1): "names a measure: Speed",
            ("statement", "docs/examples/speed.rst", 4): "compares speeds: 3x faster (under a heading on performance)",
            ("automation", ".github/workflows/benchmark.yml", 1): "the project's automation names bench",
            ("automation", ".github/workflows/benchmark.yml", 5): "the project's automation names perf",
        })
        # The document that names a file comes before the automation that does, and the nearest to the root first.
        self.write({"README.md": "# Tiny\n\nRun the benchmark: `python tests/benchmark_list.py`, or all of `tests/prof/perf/`.\n"})
        self.commit()
        reasons = {item["file"]: item["reason"] for item in self.found()["candidates"] if item["kind"] == "benchmark"}
        self.assertEqual((reasons["tests/benchmark_list.py"], reasons["tests/prof/perf/test_structs.py"]),
                         ("uses timeit (named in README.md)", "uses timeit (named in README.md)"))

    def test_a_path_that_a_documents_line_names_is_read_from_the_documents_own_directory_first(self):
        fixture = "def test_parse(benchmark):\n    benchmark(len, 'x')\n"
        helper = "import timeit\n\n\ndef test_fast():\n    assert timeit.timeit(len, number=1) < 1\n"
        self.write({
            "README.md": "# Tiny\n\nIt is small.\n",
            # A sub-project's README speaks of its own tree: its tests/, not the root's.
            "packages/core/README.md": "# Core\n\nBenchmarks: run `pytest tests/test_speed.py --benchmark-only` in this directory.\n"
                                       "See [`tests/benchmarks/`](./tests/benchmarks/) for details, or run\n"
                                       "`python -m tests.bench_load` for the load benchmark.\n"
                                       "The root's suite is run with `python -m tests.bench_root` (a benchmark).\n",
            "packages/core/tests/test_speed.py": MARK + fixture,
            "packages/core/tests/benchmarks/test_decode.py": MARK + helper,
            "packages/core/tests/bench_load.py": MARK + "import timeit\n",
            "tests/test_speed.py": MARK + helper,              # an ordinary test of the root project with a timing helper
            "tests/benchmarks/test_decode.py": MARK + helper,
            "tests/bench_load.py": MARK + "import timeit\n",
            "tests/bench_root.py": MARK + "import timeit\n",    # the sub-project's tree has none: read from the root
        })
        self.commit()
        result = self.found()
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        reasons = {}
        for item in result["candidates"]:
            if item["kind"] == "benchmark" and not item["file"].endswith("/"):
                reasons.setdefault(item["file"], []).append(item["reason"])
        named = " (named in packages/core/README.md)"
        self.assertEqual(reasons, {
            "packages/core/tests/bench_load.py": ["its name says bench" + named, "uses timeit" + named],
            "packages/core/tests/benchmarks/test_decode.py": ["uses timeit" + named],
            "packages/core/tests/test_speed.py": ["its name says speed" + named,
                                                  "uses pytest-benchmark (its fixture or its marker)" + named],
            "tests/bench_load.py": ["its name says bench", "uses timeit"],
            "tests/bench_root.py": ["its name says bench" + named, "uses timeit" + named],
            "tests/benchmarks/test_decode.py": ["uses timeit (in a test file)"],
            "tests/test_speed.py": ["its name says speed (in a test file)", "uses timeit (in a test file)"],
        })
        self.assertEqual((discovery._named("tests/x.py", "pkg", {"pkg/tests/x.py"}), discovery._named("tests/x.py", "pkg", {"tests/x.py"}),
                          discovery._named("tests.x", "pkg", {"pkg/tests/x.py"}), discovery._named("tests.x", "", {"pkg/tests/x.py"}),
                          discovery._named("x", "pkg", {"pkg/x.py"})),
                         ("pkg/tests/x.py", "tests/x.py", "pkg/tests/x.py", "tests.x", "x"))

    def test_a_profile_inside_a_name_is_no_word_for_measuring(self):
        self.write({"README.md": "# Tiny\n", "tests/corpus/user_profile.py": MARK + "NAME = 'a'\n",
                    "tests/corpus/beta_user_profile_params.py": MARK + "NAME = 'b'\n", "user_profiles/admin.py": MARK + "NAME = 'c'\n",
                    "tools/profile_parse.py": MARK + "import cProfile\n", "profiling/run.py": MARK + "import cProfile\n"})
        self.commit()
        self.assertEqual([(item["file"], item["reason"]) for item in self.found()["candidates"]], [
            ("profiling/", "a directory whose name says profil: 1 file"), ("tools/profile_parse.py", "its name says profil")])

    def test_asv_with_its_configuration_its_classes_and_the_steps_that_run_it(self):
        self.write({
            "README.rst": "Bar\n===\n\nOverhead is low -- about 60ns per iteration (80ns with the\ngui), and is unit tested "
                          "against performance regression.\n",
            "asv.conf.json": '{\n    // where the benchmarks are\n    "benchmark_dir": "benchmarks",\n    "version": 1\n}\n',
            "benchmarks/__init__.py": "",
            "benchmarks/benchmarks.py": MARK + "class Loop:\n    def setup(self):\n        pass\n\n    def time_plain(self):\n"
                                               "        pass\n\n    def peakmem_plain(self):\n        pass\n\n\n"
                                               "def track_size():\n    return 1\n",
            "bar/clock.py": MARK + "def time_left(total):\n    return total\n\n\nclass Meter:\n    def tick(self):\n        pass\n",
            ".github/workflows/check.yml": "jobs:\n  test:\n    steps:\n    - run: pytest\n    - name: Benchmark\n"
                                           "      run: asv run -j 8 HEAD~3..HEAD\n",
            "tox.ini": "[tox]\nenvlist = py3, perf\n\n[testenv:perf]\ncommands = pytest -k perf\n",
            "Makefile": "test:\n\tpytest\n\ntestperf:\n\tpytest -k perf\n",
        })
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result, "statement"), [
            ("statement", "README.rst", 4, "Overhead is low -- about 60ns per iteration (80ns with the"),
            ("statement", "README.rst", 5, "gui), and is unit tested against performance regression."),
        ])
        self.assertEqual(self.rows(result, "benchmark"), [
            ("benchmark", "asv.conf.json", 1, "benchmark_dir: benchmarks"),
            ("benchmark", "benchmarks/", 1, "__init__.py, benchmarks.py"),
            ("benchmark", "benchmarks/benchmarks.py", 1, "benchmarks/benchmarks.py"),
            ("benchmark", "benchmarks/benchmarks.py", 3, "Loop: time_plain, peakmem_plain"),
            ("benchmark", "benchmarks/benchmarks.py", 14, "track_size"),
        ])
        # A function of asv's form counts in a benchmark file alone: elsewhere time_left is an ordinary name.
        self.assertFalse([row for row in self.rows(result) if row[1] == "bar/clock.py"])
        self.assertEqual(self.rows(result, "automation"), [
            ("automation", ".github/workflows/check.yml", 5, "- name: Benchmark"),
            ("automation", ".github/workflows/check.yml", 6, "run: asv run -j 8 HEAD~3..HEAD"),
            ("automation", "Makefile", 4, "testperf:"),
            ("automation", "Makefile", 5, "pytest -k perf"),
            ("automation", "tox.ini", 2, "envlist = py3, perf"),
            ("automation", "tox.ini", 4, "[testenv:perf]"),
            ("automation", "tox.ini", 5, "commands = pytest -k perf"),
        ])
        reasons = {(item["file"], item["line"]): item["reason"] for item in result["candidates"]}
        self.assertEqual(reasons[("benchmarks/", 1)], "a directory whose name says benchmark: 2 files")
        self.assertEqual(reasons[("asv.conf.json", 1)], "the configuration of airspeed velocity (asv)")
        self.assertEqual(reasons[("benchmarks/benchmarks.py", 3)], "a class of asv's form (time_*, track_*, mem_*, peakmem_*)")
        self.assertEqual(reasons[(".github/workflows/check.yml", 6)], "the project's automation names asv")
        self.assertEqual(reasons[("README.rst", 4)], "names a measure: Overhead")

    def test_task_configuration_inside_the_packaging_files(self):
        # A project may keep its tox environments, its hatch scripts and its pytest markers in pyproject.toml
        # or setup.cfg, and have no tox.ini at all.
        self.write({
            "README.md": "A progress bar.\n",
            "pyproject.toml": '[project]\nname = "bar"\n\n[tool.tox]\nlegacy_tox_ini = """\n[tox]\nenvlist = py3, perf\n\n'
                              '[testenv:perf]\ncommands = pytest -k perf\n"""\n\n[tool.hatch.envs.default.scripts]\n'
                              'bench = "asv run"\n',
            "setup.cfg": "[metadata]\nname = bar\n\n[tool:pytest]\nmarkers =\n    benchmark: a timed test\n",
            "pkg/sub/pyproject.toml": '[project]\nname = "sub"\n',
        })
        self.commit()
        self.assertEqual(self.rows(self.found()), [
            ("automation", "pyproject.toml", 7, "envlist = py3, perf"),
            ("automation", "pyproject.toml", 9, "[testenv:perf]"),
            ("automation", "pyproject.toml", 10, "commands = pytest -k perf"),
            ("automation", "pyproject.toml", 14, 'bench = "asv run"'),
            ("automation", "setup.cfg", 6, "benchmark: a timed test"),
        ])

    def test_pytest_benchmark_by_its_fixture_and_by_its_marker(self):
        self.write({
            "README.md": "A sorting library.\n",
            "tests/test_sorting.py": MARK + "import pytest\n\n\ndef test_sort(benchmark):\n    benchmark(sorted, [3, 1])\n\n\n"
                                            "@pytest.mark.benchmark(group='sort')\ndef test_stable():\n    pass\n\n\n"
                                            "def helper(benchmark=False):\n    pass\n\n\nclass TestMore:\n"
                                            "    def test_large(self, benchmark):\n        pass\n",
        })
        self.commit()
        self.assertEqual(self.rows(self.found()), [
            ("benchmark", "tests/test_sorting.py", 6, "test_sort"),
            ("benchmark", "tests/test_sorting.py", 11, "test_stable"),
            ("benchmark", "tests/test_sorting.py", 20, "TestMore.test_large"),
        ])

    def test_a_project_that_says_and_measures_nothing_has_no_candidate(self):
        self.write({"README.md": "# Tiny\n\nReads a key of a configuration.\n", "tiny/core.py": MARK + "def read():\n    pass\n",
                    "tests/test_core.py": MARK + "def test_read():\n    pass\n", "setup.cfg": "[metadata]\nname = tiny\n"})
        self.commit()
        result = self.found()
        self.assertEqual((result["candidates"], result["complete"], result["warnings"]), ([], True, []))
        # The README, the packaging file and the two Python files are opened; a Python file without a word of
        # measuring is not parsed.
        self.assertEqual(result["summary"], {"files": 4, "files_read": 4, "files_read_by_language": {"python": 2}, "statement": 0, "benchmark": 0,
                                             "automation": 0})
        with patch.object(discovery.ast, "parse") as parse:
            self.found()
        parse.assert_not_called()

    def test_a_directory_that_is_no_git_working_tree_is_walked(self):
        self.write({"README.md": "It is 3 times faster than the standard library.\n", "bench/run.py": MARK + "def bench_all():\n    pass\n",
                    ".git/benchmark.py": "def benchmark_hidden():\n    pass\n", "node_modules/pkg/benchmark.js": "x\n",
                    ".venv/lib/perf.py": "import timeit\n"})
        with patch.object(discovery, "run_git", return_value=subprocess.CompletedProcess([], 128, b"", b"")):
            result = self.found()
        self.assertIsNone(result["git_head"])
        self.assertEqual(self.rows(result), [
            ("statement", "README.md", 1, "It is 3 times faster than the standard library."),
            ("benchmark", "bench/", 1, "run.py"),
            ("benchmark", "bench/run.py", 2 + MARK.count("\n") - 1, "bench_all"),
        ])
        # A repository stands there (.git) and Git could not be asked: said, and the list is not called complete.
        self.assertEqual((result["complete"], result["warnings"]), (False, [
            "A Git repository stands here and Git could not be asked which files it tracks (it refused the repository, "
            "or could not read it): the files below the directory were looked at instead, tracked or not"]))
        # A plain directory, with no repository at it or above it, is walked without a word.
        import shutil
        shutil.rmtree(self.root / ".git")
        with patch.object(discovery, "run_git", return_value=subprocess.CompletedProcess([], 128, b"", b"")), \
                patch.object(discovery.os.path, "lexists", return_value=False):
            plain = self.found()
        self.assertEqual((self.rows(plain), plain["complete"], plain["warnings"], plain["git_head"]),
                         (self.rows(result), True, [], None))
        # Inside a Git directory Git answers, and says that it is no working tree.
        with patch.object(discovery, "run_git", return_value=subprocess.CompletedProcess([], 0, b"false\n", b"")):
            inside = self.found()
        self.assertEqual((inside["complete"], inside["warnings"]), (False, [
            "Git says that this directory is no working tree (it lies inside a Git directory): the files below it were "
            "looked at as plain files"]))

    def test_a_directory_git_tracks_nothing_of_says_so_and_is_not_complete(self):
        nothing = ("Git tracks no file below this directory (it is untracked or ignored in the repository around it, or "
                   "nothing was added yet): nothing was looked at")
        files = {"README.md": "It is 3x faster than before, 5 ms per call.\n", "benchmarks/bench_a.py": "def benchmark_a(): pass\n"}
        self.write({"tracked.txt": "x\n", ".gitignore": "ignored/\n"})
        self.commit()
        for folder in ("project", "ignored"):  # untracked, and ignored, in the repository around it
            self.write({folder + "/" + name: text for name, text in files.items()})
            with self.subTest(folder=folder):
                result = discovery.discover_performance_claims(self.root / folder)
                self.assertEqual((result["candidates"], result["summary"]["files"], result["complete"], result["warnings"]),
                                 ([], 0, False, [nothing]))
        # A new repository with nothing added.
        fresh = self.base / "fresh"
        fresh.mkdir()
        (fresh / "README.md").write_text("It is 3x faster than before.\n")
        subprocess.check_output(["git", "init", "--quiet"], cwd=fresh, stderr=subprocess.PIPE)
        result = discovery.discover_performance_claims(fresh)
        self.assertEqual((result["candidates"], result["git_head"], result["complete"], result["warnings"]),
                         ([], None, False, [nothing]))
        # Once Git tracks the folder, it is read.
        self.git("add", "project")
        self.git("commit", "--quiet", "-m", "The project")
        result = discovery.discover_performance_claims(self.root / "project")
        self.assertEqual((result["summary"]["files"], result["complete"], result["warnings"]), (2, True, []))
        self.assertIn(("statement", "README.md", 1, "It is 3x faster than before, 5 ms per call."), self.rows(result))

    def test_the_walk_of_a_plain_directory_is_bounded_and_says_what_it_could_not_list(self):
        self.write({"README.md": "It is faster.\n", "docs/perf.md": "throughput 100 img/s\n", "a/b/c/notes.md": "x\n"})
        # No repository at the directory or above it, wherever this test's own directory lies.
        plain = patch.multiple(discovery, run_git=lambda *args, **kwargs: subprocess.CompletedProcess([], 128, b"", b""))
        nowhere = patch.object(discovery.os.path, "lexists", return_value=False)
        with plain, nowhere, patch.object(discovery, "MAX_SECONDS", -1.0):
            result = self.found()
        self.assertEqual((result["complete"], result["warnings"][0], result["summary"]["files"]),
                         (False, "The directory was not walked to its end: -1 seconds had passed", 1))
        if os.geteuid() == 0:
            self.skipTest("no directory is closed to the superuser")
        os.chmod(self.root / "docs", 0)
        self.addCleanup(os.chmod, self.root / "docs", 0o700)
        with plain, nowhere:
            result = self.found()
        self.assertEqual((result["complete"], result["warnings"], result["summary"]["files"]),
                         (False, ["1 directory could not be listed"], 2))
        self.assertEqual(self.rows(result), [("statement", "README.md", 1, "It is faster.")])


class ReadOnlyTests(Fixture):
    def test_only_what_git_tracks_is_looked_at(self):
        self.write({"README.md": "A library.\n", "tracked.py": "x = 1\n"})
        self.commit()
        self.write({"NOTES.md": "It is much faster now.\n", "benchmarks/bench_new.py": "def bench_new():\n    pass\n"})
        self.assertEqual(self.found()["candidates"], [])

    def test_no_link_is_followed_and_nothing_but_a_regular_file_is_opened(self):
        (self.base / "outside.md").write_text("It is ten times faster outside.\n")
        (self.base / "outside").mkdir()
        (self.base / "outside" / "benchmark.py").write_text("def benchmark_outside():\n    pass\n")
        self.write({"docs/speed.md": "The throughput doubles.\n", "tools/real.py": "import timeit\n"})
        os.symlink("../outside.md", self.root / "README.md")          # a file outside
        os.symlink("docs/speed.md", self.root / "SPEED.md")           # a file inside
        os.symlink("../outside", self.root / "linked")                # a directory outside
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result), [("statement", "docs/speed.md", 1, "The throughput doubles."),
                                             ("benchmark", "SPEED.md", 1, "SPEED.md"),
                                             ("benchmark", "docs/speed.md", 1, "docs/speed.md"),
                                             ("benchmark", "tools/real.py", 1, "import timeit")])
        self.assertEqual((result["complete"], result["warnings"]), (True, ["2 links were not followed"]))
        # A tracked file whose directory has become a link since: what the link leads to is not read.
        self.git("rm", "--quiet", "-r", "--cached", "tools")
        (self.root / "tools" / "real.py").unlink()
        (self.root / "tools").rmdir()
        os.symlink("../outside", self.root / "tools")
        with patch.object(discovery, "_listed", return_value=(["tools/benchmark.py"], None, 0, False)):
            result = self.found()
        self.assertEqual(self.rows(result), [("benchmark", "tools/benchmark.py", 1, "tools/benchmark.py")])
        self.assertEqual(result["warnings"], ["1 link was not followed"])

    def test_a_name_that_steps_out_of_the_repository_is_not_opened(self):
        # Git's index is a file of the repository: one made by hand can list "../README.md".
        (self.base / "README.md").write_text("OUTSIDE: the neighbour project is 10x faster, latency 5 ms\n")
        (self.base / "private").mkdir()
        (self.base / "private" / "bench_keys.py").write_text("import timeit\ndef benchmark_OUTSIDE_token():\n    pass\n")
        self.write({"docs/speed.md": "The throughput doubles.\n", "README.md": "A library.\n"})
        self.commit()
        names = ["../README.md", "../private/bench_keys.py", "docs/../../README.md", "docs/../../private/bench_keys.py",
                 "/README.md", "./README.md", "docs//speed.md", "docs/./speed.md", "docs/speed.md/", "README.md", "docs/speed.md"]
        with patch.object(discovery, "_listed", return_value=(sorted(names), None, 0, False)):
            result = self.found()
        self.assertNotIn("OUTSIDE", json.dumps(result))
        self.assertEqual(self.rows(result), [("statement", "docs/speed.md", 1, "The throughput doubles."),
                                             ("benchmark", "docs/speed.md", 1, "docs/speed.md")])
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["9 names that Git lists are no path below this directory (a step of it is empty, . or "
                                  "..): not looked at"]))
        self.assertEqual(result["summary"]["files"], 2)
        # And the reading itself opens no such path, whoever asks for it.
        root = os.fsencode(os.path.realpath(self.root))
        for name in ("../README.md", "docs/../../README.md", "docs/../README.md", "./README.md", "docs//speed.md", ""):
            with self.subTest(name=name):
                self.assertEqual(discovery._read(root, name), "other")
        self.assertEqual(discovery._read(root, "README.md"), b"A library.\n")

    def test_an_index_made_by_hand_that_lists_names_outside_reads_nothing_outside(self):
        import hashlib
        (self.base / "README.md").write_text("OUTSIDE: the neighbour project is 10x faster, latency 5 ms\n")
        (self.base / "private").mkdir()
        (self.base / "private" / "bench_keys.py").write_text("import timeit\ndef benchmark_OUTSIDE_token():\n    pass\n")
        self.write({"aa/README.md": "inside\n", "bbbbbbbbbb/bench_keys.py": "x = 1\n", "notes.txt": "nothing\n"})
        self.commit()
        self.git("update-index", "--index-version", "2")  # names stand whole in it, each as long as its replacement
        index = self.root / ".git" / "index"
        data = index.read_bytes()[:-20]
        self.assertIn(b"aa/README.md", data)
        data = data.replace(b"aa/README.md", b"../README.md").replace(b"bbbbbbbbbb/bench_keys.py", b"../private/bench_keys.py")
        index.write_bytes(data + hashlib.sha1(data).digest())
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=self.root, capture_output=True)
        if listed.returncode or b"../README.md" not in listed.stdout:
            self.skipTest("this Git does not list an index entry that steps out of the repository")
        result = self.found()
        self.assertNotIn("OUTSIDE", json.dumps(result))
        self.assertEqual((result["candidates"], result["summary"]["files"], result["complete"]), ([], 1, False))
        self.assertEqual(result["warnings"], ["2 names that Git lists are no path below this directory (a step of it is "
                                              "empty, . or ..): not looked at"])

    def test_a_named_pipe_is_not_opened(self):
        self.write({"README.md": "A library.\n"})
        os.mkfifo(self.root / "bench.py")
        with patch.object(discovery, "_listed", return_value=(["README.md", "bench.py"], None, 0, False)):
            result = self.found()  # opening the pipe would wait for a writer for ever
        self.assertEqual(self.rows(result), [("benchmark", "bench.py", 1, "bench.py")])
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["1 file was not read: no regular files, or could not be read"]))

    def test_nothing_of_the_repository_is_imported_and_git_is_the_only_program_started(self):
        self.write({"README.md": "Fast.\n", "conftest.py": MARK, "setup.py": MARK, "noxfile.py": MARK + "import nox\n",
                    "benchmarks/bench_it.py": MARK + "raise SystemExit('run')\n", "benchmarks/__init__.py": MARK,
                    "sitecustomize.py": MARK})
        self.commit()
        before, started = set(sys.modules), []
        real = subprocess.run

        def run(argv, *args, **kwargs):
            started.append(argv[0])
            return real(argv, *args, **kwargs)

        with patch("subprocess.run", run):
            result = self.found()
        self.assertEqual(set(started), {"git"})
        self.assertFalse({name for name in set(sys.modules) - before
                          if name.split(".")[0] in ("conftest", "setup", "noxfile", "benchmarks", "sitecustomize", "nox")})
        self.assertIn(("benchmark", "benchmarks/bench_it.py", 1, "benchmarks/bench_it.py"), self.rows(result))
        self.assertEqual(self.git("status", "--porcelain"), "")  # and nothing is written into it

    def test_a_python_file_that_does_not_parse_is_read_as_text(self):
        self.write({"tools/speed_test.py": "import timeit\n\ndef bench_old(n):\n    print 'python 2', n\n",
                    "tools/other.py": "def benchmark_x(:\n"})
        self.commit()
        self.assertEqual([(item["line"], item["reason"], item["text"]) for item in self.found()["candidates"]
                          if item["file"] == "tools/speed_test.py"],
                         [(1, "its name says speed (in a test file)", "tools/speed_test.py"),
                          (1, "uses timeit (the file does not parse) (in a test file)", "import timeit"),
                          (3, "a function named bench_* (the file does not parse) (in a test file)", "bench_old")])

    def test_a_file_that_is_no_text_or_not_utf8_does_not_stop_it(self):
        self.write({"README.md": "Caf\xe9 is 2x faster than tea.\n".encode("latin-1"),
                    "docs/logo.md": b"\x89PNG\x00\x00 faster \x00", "docs/guide.md": "Latency stays low.\n",
                    "tools/bench_binary.py": b"\x00\x01def bench_x(): pass\n"})
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result), [("statement", "README.md", 1, "Caf� is 2x faster than tea."),
                                             ("statement", "docs/guide.md", 1, "Latency stays low."),
                                             ("benchmark", "tools/bench_binary.py", 1, "tools/bench_binary.py")])
        self.assertTrue(result["complete"])


class BoundTests(Fixture):
    """Every bound that is reached is said, and the result is then not complete."""
    def many(self):
        self.write({"README.md": "".join(f"Line {number} is faster.\n" for number in range(1, 31)),
                    "docs/a.md": "Throughput.\n" * 3, "docs/b.md": "Latency.\n" * 3,
                    "bench/one.py": "".join(f"def bench_{number}():\n    pass\n" for number in range(5)),
                    "Makefile": "perf:\n\tasv run\n\tasv publish\n"})
        self.commit()

    def test_the_candidates_of_a_file_and_of_a_kind(self):
        self.many()
        with patch.dict(discovery.MAX_OF_FILE, {"statement": 2, "benchmark": 3, "automation": 1}), \
                patch.dict(discovery.MAX_OF_KIND, {"statement": 5, "benchmark": 4, "automation": 1}):
            result = self.found()
        self.assertEqual(self.rows(result), [
            ("statement", "README.md", 1, "Line 1 is faster."), ("statement", "README.md", 2, "Line 2 is faster."),
            ("statement", "docs/a.md", 1, "Throughput."), ("statement", "docs/a.md", 2, "Throughput."),
            ("statement", "docs/b.md", 1, "Latency."),
            ("benchmark", "bench/", 1, "one.py"),
            ("benchmark", "bench/one.py", 1, "bench_0"), ("benchmark", "bench/one.py", 3, "bench_1"),
            ("benchmark", "bench/one.py", 5, "bench_2"),
            ("automation", "Makefile", 1, "perf:")])
        self.assertFalse(result["complete"])
        self.assertEqual(result["warnings"], [
            "README.md: 2 of 30 statement candidates are listed",
            "docs/a.md: 2 of 3 statement candidates are listed",
            "At most 5 statement candidates are listed: the list ends in docs/b.md, with 1 of its 3",
            "bench/one.py: 3 of 5 benchmark candidates are listed",
            "Makefile: 1 of 3 automation candidates are listed"])
        self.assertEqual(result["summary"], {"files": 5, "files_read": 5, "files_read_by_language": {"python": 1}, "statement": 5, "benchmark": 4,
                                             "automation": 1})

    def test_where_the_bound_of_a_kind_cuts_one_warning_names_the_file_and_the_files_after_it(self):
        self.write({"README.md": "It is faster.\n" * 2, "docs/api.md": "Throughput.\n" * 4, "docs/performance.md": "Latency.\n" * 3,
                    "docs/usage.md": "Overhead.\n" * 2, "docs/zoo.md": "Speed.\n"})
        self.commit()

        def listed(result):
            files = [item["file"] for item in result["candidates"] if item["kind"] == "statement"]
            return [(file, files.count(file)) for file in dict.fromkeys(files)]

        # The page on performance stands before the other documents as near to the root, so the cut falls after it.
        with patch.dict(discovery.MAX_OF_KIND, {"statement": 7}):
            result = self.found()
        self.assertEqual(listed(result), [("README.md", 2), ("docs/performance.md", 3), ("docs/api.md", 2)])
        self.assertEqual((result["complete"], result["summary"]["statement"], result["warnings"]), (False, 7, [
            "At most 7 statement candidates are listed: the list ends in docs/api.md, with 2 of its 4, and holds nothing "
            "of the 2 files after it (docs/usage.md: 2, docs/zoo.md: 1)"]))
        # The bound is reached at the end of a file.
        with patch.dict(discovery.MAX_OF_KIND, {"statement": 5}):
            result = self.found()
        self.assertEqual(listed(result), [("README.md", 2), ("docs/performance.md", 3)])
        self.assertEqual(result["warnings"], ["At most 5 statement candidates are listed: the list holds nothing of 3 files "
                                              "(docs/api.md: 4, docs/usage.md: 2, docs/zoo.md: 1)"])
        # A file that is cut for its own bound says what is listed of it; the file the kind's bound falls in is
        # said once, by the kind's warning.
        with patch.dict(discovery.MAX_OF_KIND, {"statement": 9}), patch.dict(discovery.MAX_OF_FILE, {"statement": 3}):
            result = self.found()
        self.assertEqual(listed(result), [("README.md", 2), ("docs/performance.md", 3), ("docs/api.md", 3), ("docs/usage.md", 1)])
        self.assertEqual(result["warnings"], [
            "docs/api.md: 3 of 4 statement candidates are listed",
            "At most 9 statement candidates are listed: the list ends in docs/usage.md, with 1 of its 2, and holds nothing "
            "of the 1 file after it (docs/zoo.md: 1)"])
        # Many files after it: five are named.
        self.write({f"docs/zz{number}.md": "Speed.\n" for number in range(6)})
        self.commit()
        with patch.dict(discovery.MAX_OF_KIND, {"statement": 6}):
            result = self.found()
        self.assertEqual(result["warnings"], [
            "At most 6 statement candidates are listed: the list ends in docs/api.md, with 1 of its 4, and holds nothing "
            "of the 8 files after it (docs/usage.md: 2, docs/zoo.md: 1, docs/zz0.md: 1, docs/zz1.md: 1, docs/zz2.md: 1 "
            "and 3 more)"])
        # Nothing is cut: no warning, and every file in its order.
        result = self.found()
        self.assertEqual((result["complete"], result["warnings"], [file for file, _ in listed(result)][:4]),
                         (True, [], ["README.md", "docs/performance.md", "docs/api.md", "docs/usage.md"]))

    def test_where_a_files_statements_are_cut_its_prose_is_kept_before_its_example_output(self):
        # A README with its progress lines first and what the project claims far below, as a progress bar's has.
        blocks = "".join(f"Example {number}::\n\n    100%|██████| {number}/9 [00:01<00:00, {number}.5it/s]\n\n"
                         for number in range(1, 7))  # lines 3, 7, 11, 15, 19, 23
        self.write({"README.rst": blocks + "Overhead is low.\n\nThe monitor thread adds overhead.\n\nIt is fast.\n"})
        self.commit()
        with patch.dict(discovery.MAX_OF_FILE, {"statement": 5}):
            result = self.found()
        rows = [(item["line"], item["reason"]) for item in result["candidates"]]
        self.assertEqual(rows, [
            (3, "gives a number with a unit: 1.5it/s (in a block of code or of example output)"),
            (7, "gives a number with a unit: 2.5it/s (in a block of code or of example output)"),
            (25, "names a measure: Overhead"), (27, "names a measure: overhead"), (29, "compares speeds: fast")])
        self.assertEqual(result["warnings"], ["README.rst: 5 of 9 statement candidates are listed: those left out stand in "
                                              "blocks of code or of example output"])
        # Fewer places than sentences of prose: prose is left out too, and the warning does not say otherwise.
        with patch.dict(discovery.MAX_OF_FILE, {"statement": 2}):
            result = self.found()
        self.assertEqual([item["line"] for item in result["candidates"]], [25, 27])
        self.assertEqual(result["warnings"], ["README.rst: 2 of 9 statement candidates are listed"])
        # Nothing is cut: every line is listed, in the file's order.
        self.assertEqual([item["line"] for item in self.found()["candidates"]], [3, 7, 11, 15, 19, 23, 25, 27, 29])

    def test_where_a_files_statements_are_cut_what_stands_under_its_headings_on_performance_is_kept_first(self):
        # A README whose section on performance comes late, after many sentences that use the same words.
        usage = "".join(f"Option {number} makes it faster.\n\n" for number in range(1, 7))        # lines 3 to 13
        self.write({"README.md": "# Fast JSON\n\n" + usage + "## Performance\n\nLatency is 5 ms.\n\n"
                                 "Throughput is 300 MB/s.\n\n### Memory\n\nIt uses less memory.\n\n## License\n\n"
                                 "A faster license.\n"})
        self.commit()
        with patch.dict(discovery.MAX_OF_FILE, {"statement": 6}):
            result = self.found()
        # The three lines under "Performance" and under "Memory" below it, then the first sentences of the file.
        self.assertEqual([(item["line"], item["reason"].endswith(discovery.HEADED)) for item in result["candidates"]],
                         [(3, False), (5, False), (7, False), (17, True), (19, True), (23, True)])
        self.assertEqual(result["warnings"], ["README.md: 6 of 11 statement candidates are listed"])
        self.assertEqual([item["line"] for item in self.found()["candidates"]], [3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 27])

    def test_a_section_underlined_with_tildes_is_kept_first_where_a_reStructuredText_files_statements_are_cut(self):
        # Progress output in a literal block, a line of tildes between two paragraphs (a transition) and then the
        # section on performance, underlined with tildes: none of these lines is a fence of Markdown.
        output = "".join(f"    {number}0%|███ | {number}/9 [00:01<00:00, {number}.5it/s]\n" for number in range(1, 9))  # 10 to 17
        self.write({"README.rst": "Tiny\n====\n\nOptions\n~~~~~~~\n\nExample::\n\n\n" + output + "\n~~~~~~~~\n\nPerformance\n"
                                  "~~~~~~~~~~~\n\nParsing runs at 1.5 GB/s on one core.\nIt is 3x faster than the standard "
                                  "library.\n"})
        self.commit()
        with patch.dict(discovery.MAX_OF_FILE, {"statement": 4}):
            result = self.found()
        self.assertEqual([(item["line"], item["reason"]) for item in result["candidates"]], [
            (10, "gives a number with a unit: 1.5it/s (in a block of code or of example output)"),
            (21, "names a measure: Performance"),  # the heading's own line
            (24, "gives a number with a unit: 1.5 GB/s (under a heading on performance)"),
            (25, "compares speeds: 3x faster (under a heading on performance)")])
        self.assertEqual(result["warnings"], ["README.rst: 4 of 11 statement candidates are listed: those left out stand in "
                                              "blocks of code or of example output"])

    def test_a_file_larger_than_is_read(self):
        self.write({"README.md": "It is faster.\n" + "x" * 5000, "docs/small.md": "Low overhead.\n"})
        self.commit()
        with patch.object(discovery, "MAX_FILE_BYTES", 4096):
            result = self.found()
        self.assertEqual(self.rows(result), [("statement", "docs/small.md", 1, "Low overhead.")])
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["1 file was not read: larger than 4096 bytes"]))

    def test_the_files_read_the_bytes_read_and_the_time(self):
        self.many()
        for limit, value, words in (("MAX_READ", 2, "2 files were read"), ("MAX_TOTAL_BYTES", 1, "1 bytes were read"),
                                    ("MAX_SECONDS", -1.0, "-1 seconds had passed")):
            with self.subTest(limit=limit), patch.object(discovery, limit, value):
                result = self.found()
                self.assertFalse(result["complete"])
                self.assertEqual(result["warnings"][0], "Not every file was read: reading stopped after " + words)
                # The documents nearest the root are read first, so the README's lines are there when anything is.
                read = {row[1] for row in self.rows(result, "statement")}
                self.assertEqual(read, {"README.md"} if limit != "MAX_SECONDS" else set())
                # What a name alone says needs no reading.
                self.assertIn(("benchmark", "bench/", 1, "one.py"), self.rows(result))

    def test_the_walk_says_its_stop_at_the_bound_also_when_a_name_is_dropped_afterwards(self):
        # The bound falls in a directory of many files: what the walk had listed beyond it is not kept either.
        self.write({"a/README.md": "It is faster.\n", **{f"b/file{number}.txt": "x\n" for number in range(8)},
                    "c/README.md": "Throughput doubles.\n", "a/odd\x01name.txt": "x\n"})
        plain = patch.multiple(discovery, run_git=lambda *args, **kwargs: subprocess.CompletedProcess([], 128, b"", b""))
        with plain, patch.object(discovery.os.path, "lexists", return_value=False), patch.object(discovery, "MAX_LISTED", 6):
            result = self.found()
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["The directory was not walked to its end: it holds more than 6 files"]))
        self.assertNotIn("c/README.md", [item["file"] for item in result["candidates"]])

    def test_the_files_looked_at_by_name(self):
        self.many()
        with patch.object(discovery, "MAX_LISTED", 3):
            result = self.found()
        self.assertEqual(result["warnings"][0], "5 files: only the first 3 by path were looked at")
        self.assertEqual(result["summary"]["files"], 3)

    def test_a_candidates_text_is_cut_and_a_line_too_long_to_read_is_said(self):
        self.write({"README.md": "It is faster " + "and faster " * 40 + "still.\n" + "faster " * 800 + "\n",
                    "Makefile": "perf:\n\tasv run\n" + "x" * 4001 + "\n" + "y" * 4001 + "\n",
                    "tools/old.py": "def bench_old(n):\n    print 'python 2'\nDATA = '" + "z" * 5000 + "'\n",
                    "tools/new.py": "def bench_new():\n    pass\nDATA = '" + "z" * 5000 + "'\n"})
        self.commit()
        result = self.found()
        (only,) = [item for item in result["candidates"] if item["kind"] == "statement"]
        self.assertEqual((only["line"], len(only["text"]), only["text"][-1]), (1, discovery.MAX_TEXT, "…"))
        # Never in silence: each file that is read by its lines says how many of them it could not read. A
        # Python file that parses is not read by lines.
        self.assertEqual((result["complete"], result["warnings"]), (False, [
            "3 files hold lines longer than 4000 characters, which were not read: Makefile (2 lines), README.md (1 line), "
            "tools/old.py (1 line)"]))

    def test_many_files_with_lines_too_long_have_one_warning_and_leave_the_others_room(self):
        image = "![x](data:image/png;base64," + "A" * 5000 + ")\n"
        self.write({**{f"docs/page{number:02}.md": "Latency is low.\n" + image for number in range(40)},
                    "README.md": "".join(f"Line {number} is faster.\n" for number in range(1, 26))})
        self.commit()
        result = self.found()
        self.assertEqual(result["warnings"], [
            "40 files hold lines longer than 4000 characters, which were not read: docs/page00.md (1 line), docs/page01.md "
            "(1 line), docs/page02.md (1 line), docs/page03.md (1 line), docs/page04.md (1 line) and 35 more",
            "README.md: 20 of 25 statement candidates are listed"])

    def test_a_file_whose_lines_end_in_carriage_returns_alone_is_read_by_those_lines(self):
        self.write({"README.md": b"# x\rIt is 10x faster.\r" + b"filler line\r" * 400 + b"The end is slower.\r",
                    "docs/crlf.md": b"# y\r\nThroughput doubles.\r\n", "tox.ini": b"[tox]\r[testenv:perf]\rcommands = asv run\r"})
        self.commit()
        result = self.found()
        self.assertEqual(self.rows(result), [
            ("statement", "README.md", 2, "It is 10x faster."), ("statement", "README.md", 403, "The end is slower."),
            ("statement", "docs/crlf.md", 2, "Throughput doubles."),
            ("automation", "tox.ini", 2, "[testenv:perf]"), ("automation", "tox.ini", 3, "commands = asv run")])
        self.assertEqual((result["complete"], result["warnings"]), (True, []))

    def test_the_order_does_not_follow_the_order_the_files_are_listed_in(self):
        self.many()
        first = self.found()
        names = discovery._listed(self.root, 0.0, self.fail)[0]
        with patch.object(discovery, "_listed", return_value=(sorted(names, reverse=True), first["git_head"], 0, False)):
            # The list is sorted where it is made; a walk that returned it otherwise changes nothing of the result's order.
            again = self.found()
        self.assertEqual(sorted(json.dumps(item, sort_keys=True) for item in again["candidates"]),
                         sorted(json.dumps(item, sort_keys=True) for item in first["candidates"]))
        self.assertEqual([item["file"] for item in first["candidates"] if item["kind"] == "statement"],
                         ["README.md"] * 20 + ["docs/a.md"] * 3 + ["docs/b.md"] * 3)


class NameTests(Fixture):
    """A file's name is read as UTF-8 whatever the machine's locale says."""
    def test_a_name_in_another_script_is_looked_at_and_one_that_is_no_utf8_is_counted(self):
        self.write({"docs/性能.md": "吞吐量 throughput 提高了。\n", "README.md": "A library.\n"})
        (self.root / "docs").joinpath("notes.md").write_text("Latency.\n")
        os.rename(self.root / "docs" / "notes.md", os.fsencode(self.root / "docs") + b"/n\xe9.md")
        self.commit()
        expected = [("statement", "docs/性能.md", 1, "吞吐量 throughput 提高了。")]
        result = self.found()
        self.assertEqual(self.rows(result), expected)
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["1 file was not looked at: the name is no UTF-8"]))
        # The same under a locale that knows ASCII alone, in a process of its own.
        script = ("import json, sys\nfrom nanolize.performance_discovery import discover_performance_claims\n"
                  "found = discover_performance_claims(sys.argv[1])\n"
                  "sys.stdout.buffer.write(json.dumps([found['candidates'], found['warnings']]).encode())\n")
        output = subprocess.run([sys.executable, "-X", "utf8=0", "-c", script, os.fsencode(self.root)],
                                env={**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"},
                                capture_output=True, check=True).stdout
        candidates, warnings = json.loads(output)
        self.assertEqual([(item["kind"], item["file"], item["line"], item["text"]) for item in candidates], expected)
        self.assertEqual(warnings, result["warnings"])

    def test_git_that_does_not_answer_in_time_is_a_refusal(self):
        self.write({"README.md": "A library.\n"})
        self.commit()
        with patch.object(discovery, "run_git", side_effect=subprocess.TimeoutExpired("git", 20)), \
                self.assertRaisesRegex(ValueError, "^Git did not list the tracked files in time$"):
            discovery.discover_performance_claims(self.root)


class CommitTests(Fixture):
    """What is read is the working tree; a claim is held against the commit."""
    def setUp(self):
        super().setUp()
        self.write({"README.md": "# x\nA library.\n", "docs/speed.md": "Throughput doubles.\n",
                    "tools/benchmark.py": "def benchmark_all():\n    pass\n", "tox.ini": "[testenv:perf]\n"})
        self.commit()
        self.head = self.git("rev-parse", "HEAD")

    def test_a_tree_as_committed_has_no_word_of_it(self):
        result = self.found()
        self.assertEqual((result["git_head"], result["complete"], result["warnings"]), (self.head, True, []))
        # A checkout with other line ends than the commit's holds the same lines.
        (self.root / "docs" / "speed.md").write_bytes(b"Throughput doubles.\r\n")
        self.assertEqual((self.found()["complete"], self.found()["warnings"]), (True, []))

    def test_a_file_that_gave_a_candidate_and_differs_from_the_commit_is_named(self):
        (self.root / "README.md").write_text("# x\nIt is now 10x faster (uncommitted).\n")  # changed
        self.write({"NEW.md": "Latency is low.\n"})
        self.git("add", "NEW.md")  # added, and not committed
        (self.root / "setup.py").write_text("x = 1\n")  # untracked: not looked at
        result = self.found()
        self.assertIn(("statement", "README.md", 2, "It is now 10x faster (uncommitted)."), self.rows(result))
        self.assertEqual((result["git_head"], result["complete"]), (self.head, False))
        self.assertEqual(result["warnings"], [
            "2 files that gave candidates differ from the commit " + self.head[:12] + " (changed or added, and not "
            "committed): NEW.md, README.md. What is listed of them is the working tree's, and a claim is held against "
            "the commit"])
        # A change in a file that gives no candidate from its content is nothing to say.
        self.git("checkout", "--quiet", "--", "README.md")
        self.git("rm", "--quiet", "--cached", "NEW.md")
        (self.root / "README.md").write_text("# x\nA small library.\n")
        self.assertEqual((self.found()["complete"], self.found()["warnings"]), (True, []))

    def test_one_file_and_more_than_five(self):
        (self.root / "docs" / "speed.md").write_text("Throughput triples.\n")
        self.assertEqual(self.found()["warnings"], [
            "1 file that gave candidates differs from the commit " + self.head[:12] + " (changed or added, and not "
            "committed): docs/speed.md. What is listed of them is the working tree's, and a claim is held against the "
            "commit"])
        self.write({f"docs/n{number}.md": "Latency.\n" for number in range(7)})
        self.git("add", "docs")
        (warning,) = self.found()["warnings"]
        self.assertIn("8 files that gave candidates differ from the commit", warning)
        self.assertIn("): docs/n0.md, docs/n1.md, docs/n2.md, docs/n3.md, docs/n4.md and 3 more. What", warning)

    def test_benchmark_code_and_task_configuration_are_compared_with_the_commit_too(self):
        self.write({"asv.conf.json": '{"benchmark_dir": "benchmarks"}\n'})
        self.commit()
        head = self.git("rev-parse", "HEAD")
        self.assertEqual(self.found()["warnings"], [])
        (self.root / "tools" / "benchmark.py").write_text("def benchmark_all():\n    pass\n\ndef benchmark_more():\n    pass\n")
        (self.root / "asv.conf.json").write_text('{"benchmark_dir": "bench"}\n')
        (self.root / "tox.ini").write_text("[testenv:perf]\ncommands = pytest -k perf\n")
        self.assertEqual(self.found()["warnings"], [
            "3 files that gave candidates differ from the commit " + head[:12] + " (changed or added, and not committed): "
            "asv.conf.json, tools/benchmark.py, tox.ini. What is listed of them is the working tree's, and a claim is held "
            "against the commit"])

    def test_names_go_to_git_as_they_are_and_all_of_them(self):
        # A name that Git would read as a pattern or as magic, and more names than one call takes.
        self.write({":speed.md": "Throughput doubles.\n", "docs/*.md": "Latency is low.\n",
                    **{f"docs/n{number:03}.md": "Latency.\n" for number in range(120)}})
        self.commit()
        head = self.git("rev-parse", "HEAD")
        result = self.found()
        self.assertEqual((result["complete"], result["warnings"]), (True, []))
        self.assertEqual(result["summary"]["statement"], 123)
        (self.root / "docs" / "n110.md").write_text("Latency is lower now.\n")
        (self.root / ":speed.md").write_text("Throughput triples.\n")
        self.assertEqual(self.found()["warnings"], [
            "2 files that gave candidates differ from the commit " + head[:12] + " (changed or added, and not committed): "
            ":speed.md, docs/n110.md. What is listed of them is the working tree's, and a claim is held against the commit"])

    def test_a_repository_without_a_commit_says_so(self):
        fresh = self.base / "fresh"
        fresh.mkdir()
        (fresh / "README.md").write_text("It is 3x faster than before.\n")
        for arguments in (("init", "--quiet"), ("add", "README.md")):
            subprocess.check_output(["git", *arguments], cwd=fresh, stderr=subprocess.PIPE)
        result = discovery.discover_performance_claims(fresh)
        self.assertEqual([item["file"] for item in result["candidates"]], ["README.md"])
        self.assertEqual((result["git_head"], result["complete"], result["warnings"]), (None, False, [
            "The repository has no commit yet: what is listed is the working tree's, and a claim is held against a commit"]))

    def test_git_fetches_nothing_and_so_starts_no_program_the_repository_names(self):
        from test_performance_claims import gits, promisor
        for number, (version, path) in enumerate(gits()):
            for missing in ("^{tree}", "^{commit}"):
                root = self.base / f"partial{number}{missing[2:-1]}"
                root.mkdir()
                (root / "README.md").write_text("# Tiny\n\nIt is 3x faster than before, 5 ms per call.\n")
                with self.subTest(git=version, missing=missing), patch.dict(os.environ, {"PATH": path}):
                    # An older Git does not know --initial-branch.
                    for arguments in (("init", "--quiet"), ("symbolic-ref", "HEAD", "refs/heads/main"), ("config", "user.name", "Fixture"),
                                      ("config", "user.email", "fixture@example.test"), ("add", "."),
                                      ("commit", "--quiet", "-m", "One")):
                        subprocess.check_output(["git", *arguments], cwd=root, stderr=subprocess.PIPE)
                    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
                    marker = promisor(self, root, missing)
                    result = discovery.discover_performance_claims(root)
                    self.assertFalse(marker.exists(), "a program named by the repository's configuration was run")
                    self.assertEqual([(item["file"], item["line"]) for item in result["candidates"]], [("README.md", 3)])
                    self.assertEqual((result["complete"], result["warnings"]), (False, [
                        "The files that gave candidates could not be compared with the commit " + head[:12]]))

    def test_every_git_call_is_told_to_fetch_nothing(self):
        (self.root / "README.md").write_text("# x\nIt is now 10x faster.\n")
        seen, real = [], subprocess.run

        def run(argv, **options):
            if argv[0] == "git":
                seen.append((argv, options.get("env", {})))
            return real(argv, **options)

        with patch.object(subprocess, "run", run):
            self.found()
        self.assertEqual(len(seen), 4)  # is it a working tree, the tracked files, the commit, what the commit holds
        for argv, environment in seen:
            self.assertEqual((environment.get("GIT_NO_LAZY_FETCH"), environment.get("GIT_ALLOW_PROTOCOL")), ("1", ""))
            self.assertLess(argv.index("protocol.allow=never"), argv.index("-C"))

    def test_git_is_not_asked_to_compare_the_working_tree_and_its_silence_is_said(self):
        (self.root / "README.md").write_text("# x\nIt is now 10x faster.\n")
        asked, real = [], discovery.run_git

        def run(root, *arguments, **options):
            asked.append([word for word in arguments if isinstance(word, str) and not word.startswith("-")][0])
            if "ls-tree" in arguments:
                return subprocess.CompletedProcess([], 128, b"", b"")
            return real(root, *arguments, **options)

        with patch.object(discovery, "run_git", run):
            result = self.found()
        # Nothing that reads the working tree through the repository's own filters: no diff, no status.
        self.assertEqual(set(asked), {"rev-parse", "ls-files", "ls-tree"})
        self.assertEqual((result["complete"], result["warnings"]),
                         (False, ["The files that gave candidates could not be compared with the commit " + self.head[:12]]))
        with patch.object(discovery, "_uncommitted", wraps=discovery._uncommitted) as compared, \
                patch.object(discovery, "run_git", side_effect=lambda root, *arguments, **options: (
                    (_ for _ in ()).throw(subprocess.TimeoutExpired("git", 30)) if "ls-tree" in arguments
                    else real(root, *arguments, **options))):
            late = self.found()
        compared.assert_called_once()
        self.assertEqual(late["warnings"], result["warnings"])


class DocumentTests(unittest.TestCase):
    def test_which_files_are_read_for_statements_and_in_which_order(self):
        for name, rank in (("README.md", 0), ("README", 0), ("readme.rst", 0), ("README.zh-CN.md", 0), ("INSTALL.md", 1),
                           ("notes.txt", 1), ("MODEL_ZOO.md", 1), ("tools/README.md", 2), ("docs/notes/speed.md", 3),
                           ("doc/index.rst", 3), ("pkg/docs/usage.txt", 3),
                           ("CHANGELOG.md", None), ("docs/changelog.md", None), ("HISTORY.rst", None), ("NEWS", None),
                           ("docs/releases/1.0.md", None), ("LICENSE", None), ("LICENSE.txt", None),
                           ("docs/requirements.txt", None), ("CODE_OF_CONDUCT.md", None), ("README.png", None),
                           ("pkg/notes.md", None), ("docs/conf.py", None), ("src/readme_helper.py", None)):
            with self.subTest(name=name):
                self.assertEqual(discovery._document(name), rank)

    def test_which_lines_stand_in_a_block_of_code_or_of_example_output(self):
        text = "\n".join((
            "It is 2x faster.",                                   # 1
            "```sh",                                              # 2
            "$ run --fast   # 300 it/s",                          # 3  a fence of code
            "```",                                                # 4
            "Run it like this::",                                 # 5  a paragraph that opens a literal block
            "",                                                   # 6
            "    857366it [00:03, 246471.31it/s]",                # 7
            "",                                                   # 8
            "    real 0m3.458s, 120 MB/s",                        # 9
            "Back in prose: latency is 5 ms.",                    # 10
            ".. code:: python",                                   # 11
            "",                                                   # 12
            "    timeit.timeit(fast, number=3)  # 12 ms",         # 13
            "",                                                   # 14
            ".. note::",                                          # 15 a directive of prose opens no literal block
            "",                                                   # 16
            "    The overhead is about 60ns per iteration.",      # 17
            "",                                                   # 18
            "```eval_rst",                                        # 19 a fence that holds text of the document
            "Throughput is 62 img/s.",                            # 20
            "```",                                                # 21
            "```{note}",                                          # 22
            "It is 3x faster on a GPU.",                          # 23
            "```",                                                # 24
            "``76%|████████        | 7568/10000 [00:33<00:10, 229.00it/s]``",   # 25 a progress bar, wherever it stands
            ">>> timeit(fast)  # 3 ms",                           # 26
            "  * nested: 40 fps"))                                # 27
        self.assertEqual(discovery._examples(text.split("\n")), {3, 7, 9, 13, 25, 26})
        said = {line: reason for line, reason, _ in discovery._statements(text)}
        self.assertEqual(sorted(said), [1, 3, 7, 9, 10, 13, 17, 20, 23, 25, 26, 27])
        self.assertEqual(sorted(line for line, reason in said.items() if reason.endswith(discovery.EXAMPLE)),
                         [3, 7, 9, 13, 25, 26])
        self.assertEqual(said[7], "gives a number with a unit: 246471.31it/s (in a block of code or of example output)")
        self.assertEqual(said[17], "names a measure: overhead")

    def test_which_lines_stand_under_a_heading_on_performance(self):
        text = "\n".join((
            "# orjson",                                # 1
            "It is a fast JSON library.",              # 2   prose above every such heading
            "## Usage",                                # 3
            "Serializing is 2x faster with bytes.",    # 4   under a heading on something else
            "## Performance",                          # 5
            "Throughput is high.",                     # 6
            "### Reproducing",                         # 7   a heading below it
            "Run the latency script.",                 # 8
            "```",                                     # 9
            "## Speed",                                # 10  no heading: inside a block of code
            "```",                                     # 11
            "## Questions",                            # 12
            "Is it slower on ARM?",                    # 13
            "Benchmarks",                              # 14  underlined, as in reStructuredText
            "==========",                              # 15
            "Latency is 5 ms.",                        # 16
            "Details",                                 # 17
            "-------",                                 # 18  a heading below it
            "Overhead is 60ns.",                       # 19
            "License",                                 # 20
            "=======",                                 # 21
            "A faster license check."))                # 22
        # Line 10 stands under "Reproducing" as the lines around it do; it is a line of code there, and no heading.
        self.assertEqual(discovery._headed(text.split("\n")), {6, 8, 10, 16, 17, 19, 20})
        said = {line: reason for line, reason, _ in discovery._statements(text)}
        self.assertEqual(sorted(line for line, reason in said.items() if reason.endswith(discovery.HEADED)), [6, 8, 16, 19])
        self.assertEqual(said[6], "names a measure: Throughput (under a heading on performance)")
        self.assertEqual((said[2], said[4], said[13], said[22]),
                         ("compares speeds: fast", "compares speeds: 2x faster", "compares speeds: slower", "compares speeds: faster"))
        self.assertEqual(said[10], "names a measure: Speed (in a block of code or of example output)")
        # A title that calls the project fast is no heading on performance: everything would stand under it.
        self.assertEqual(discovery._headed(["# A fast JSON library", "It is faster.", "## Faster parsing", "Use bytes."]), set())

    @staticmethod
    def read(text, name):
        """(the example lines, the lines under a heading on performance) of the document ``name``."""
        lines, form = text.split("\n"), discovery._form(name)
        examples = discovery._examples(lines, form)
        return sorted(examples), sorted(discovery._headed(lines, form, examples))

    def test_a_line_of_tildes_under_a_heading_is_no_fence(self):
        # The third level of a reStructuredText document is commonly underlined with tildes.
        text = "\n".join((
            "Usage",                                  # 1
            "-----",                                  # 2
            "Extra options",                          # 3
            "~~~~~~~~~~~~~",                          # 4
            "Note that this is slow (~2e5 it/s).",    # 5
            "Hooks",                                  # 6
            "~~~~~",                                  # 7
            "It adds 5 ms to a call.",                # 8
            "Performance",                            # 9
            "~~~~~~~~~~~",                            # 10
            "Parsing runs at 1.5 GB/s on one core.",  # 11
            "License",                                # 12
            "-------",                                # 13
            "A faster license check."))               # 14
        for name in ("README.rst", "README", "notes.txt"):
            with self.subTest(name=name):
                self.assertEqual(self.read(text, name), ([], [11, 12]))
                said = {line: reason for line, reason, _ in discovery._statements(text, name)}
                self.assertEqual((said[5], said[8], said[11], said[14]), (
                    "gives a number with a unit: 2e5 it/s", "gives a number with a unit: 5 ms",
                    "gives a number with a unit: 1.5 GB/s (under a heading on performance)", "compares speeds: faster"))
        # Markdown has no such heading: there the line opens a block, as its own rules say.
        self.assertEqual(self.read(text, "README.md"), (list(range(5, 15)), []))
        # A heading with a line above it and one below. reStructuredText has no fences at all; in a text
        # whose name says neither form the two lines are told from a block of one short line by the text.
        over = "\n".join(("~~~~~~~~~~~", "Performance", "~~~~~~~~~~~", "", "It is 3x faster.", "", "```", "5 ms", "```"))
        self.assertEqual(self.read(over, "README.rst"), ([], [4, 5, 6, 7, 8, 9]))
        self.assertEqual(self.read(over, "README"), ([8], [4, 5, 6, 8]))
        self.assertEqual(self.read(over, "README.md"), ([2, 8], []))
        # In a text whose name says neither form three backquotes are a fence also below a line of three letters;
        # more of them, as long as the line above, underline it.
        block = "Use\n```\ntiny --bench\n1.5 GB/s\n```\n\nIt is 3x faster.\n\nPerformance\n```````````\nLatency is 5 ms."
        self.assertEqual(self.read(block, "README"), ([3, 4], [11]))
        self.assertEqual(self.read("Use\n~~~\nIt is 3x faster.\n\nSpeed\n~~~~~\n5 ms a call.", "README"), ([], [7]))
        # An underline shorter than its line and than four characters is text there, as its own rules say.
        self.assertEqual(self.read("Performance\n---\nIt is 3x faster.", "README.rst"), ([], []))
        self.assertEqual(self.read("Performance\n----\nIt is 3x faster.", "README.rst"), ([], [3]))
        self.assertEqual(self.read("Performance\n---\nIt is 3x faster.", "README.md"), ([], [3]))

    def test_a_fence_is_closed_by_its_own_character_and_a_span_of_code_opens_none(self):
        text = "\n".join((
            "Install with ```pip install it``` and go.",     # 1
            "```pip install it```",                          # 2  a span of code on a line of its own: no fence
            "It is 2x faster.",                              # 3
            "````md",                                        # 4
            "```",                                           # 5  fewer than opened the block: a line of it
            "inside: 5 ms",                                  # 6
            "```",                                           # 7
            "~~~",                                           # 8  another character: a line of it
            "````",                                          # 9
            "after: 6 ms",                                   # 10
            "~~~sh",                                         # 11
            "```",                                           # 12
            "$ run  # 7 ms",                                 # 13
            "~~~~",                                          # 14 more than opened the block close it too
            "end: 8 ms"))                                    # 15
        for name in ("README.md", "README"):
            with self.subTest(name=name):
                self.assertEqual(self.read(text, name), ([5, 6, 7, 8, 12, 13], []))
                self.assertEqual([number for number, state in enumerate(discovery._fences(text.split("\n"),
                                                                                           discovery._form(name)), 1)
                                  if state == "fence"], [4, 9, 11, 14])
                said = {line: reason for line, reason, _ in discovery._statements(text, name)}
                self.assertEqual(sorted(line for line, reason in said.items() if reason.endswith(discovery.EXAMPLE)), [6, 13])
                self.assertEqual(sorted(said), [3, 6, 10, 13, 15])

    def test_the_headings_of_a_document_are_those_of_its_form(self):
        # Markdown: = and - underline the first and the second level, so a heading with # signs stands below one.
        text = "\n".join(("Performance", "===========", "## Reproducing", "Run the latency script.", "Details", "-------",
                          "Overhead is 60ns.", "~~~", "## Speed", "~~~", "License", "=======", "A faster license check."))
        self.assertEqual(self.read(text, "README.md"), ([9], [4, 5, 7, 9, 11]))
        # reStructuredText: a line that starts with # is text, and so is a comment in a block of shell commands.
        self.assertEqual(self.read("# Performance\nIt is 3x faster.", "README.rst"), ([], []))
        self.assertEqual(self.read("# Performance\nIt is 3x faster.", "README.md"), ([], [2]))
        text = "\n".join(("License", "-------", "", ".. code-block:: sh", "", "   # run the benchmark suite", "   make bench", "",
                          "MIT. The license does not limit speed of use."))
        for name in ("README.rst", "README", "README.md"):
            with self.subTest(name=name):
                self.assertEqual(self.read(text, name), ([6, 7], []))
                self.assertEqual(discovery._statements(text, name)[-1][:2], (9, "names a measure: speed"))

    def test_where_a_benchmark_candidates_file_sits(self):
        test, example = " (in a test file)", " (in an example)"
        for path, said in (("tests/tests_perf.py", test), ("tests/layers/test_roi_align.py", test),
                           ("pkg/test_speed.py", test), ("pkg/speed_test.py", test), ("conftest.py", test),
                           # A name that a test runner collects, wherever the file lies.
                           ("tests_perf.py", test), ("pkg/tests_speed.py", test),
                           ("examples/simple_examples.py", example), ("docs/tutorials/timing.py", example),
                           ("demo/predictor.py", example), ("example_bench.py", example), ("examples/benchmark.py", example),
                           ("tools/benchmark.py", ""), ("benchmarks/benchmarks.py", ""), ("detectron2/data/benchmark.py", ""),
                           ("asv.conf.json", ""), ("pkg/testing/bench.py", ""),
                           # A directory named for measuring says what is below it, where no directory of tests is on the path.
                           ("benchmarks/test_bench.py", ""), ("bench/test_benchmarks.py", ""), ("benchmarks/conftest.py", ""),
                           ("perf/test_speed.py", ""), ("benchmarks/examples/large.py", ""), ("examples/benchmarks/run.py", example),
                           # Below the tests: a file that is no test file by its name and is named for measuring, or lies
                           # in a directory there that is. A package named so above the tests says nothing of them.
                           ("tests/benchmark_sortedlist.py", ""), ("tests/benchmarks/bench_json.py", ""),
                           ("pkg/tests/benchmarks/time_x.py", ""), ("tests/benchmarks/test_benchmark.py", test),
                           ("tests/prof/perf/test_structs.py", test), ("tests/test_benchmarks.py", test),
                           ("speedy/tests/test_core.py", test), ("speedy/tests/helper.py", test),
                           ("benchmarks/tests/test_tool.py", test)):
            with self.subTest(path=path):
                self.assertEqual(discovery._sits(path), said)
        # What a benchmark runner's forms show to be its suite, and what a document or the automation names.
        for path in ("tests/test_benchmarks.py", "tests/prof/perf/test_structs.py", "test_speed.py", "tests/helper.py"):
            with self.subTest(path=path):
                self.assertEqual((discovery._sits(path, suite=True), discovery._sits(path, named="docs/dev.rst"),
                                  discovery._sits(path, suite=True, named="Makefile")),
                                 ("", " (named in docs/dev.rst)", " (named in Makefile)"))
        # Neither says anything of a file that is no test file and of one in an example.
        self.assertEqual((discovery._sits("tools/benchmark.py", named="README.md"), discovery._sits("examples/timing.py", True, "README.md"),
                          discovery._sits("benchmarks/test_bench.py", named="Makefile")), ("", example, ""))
        self.assertEqual(discovery._spellings("tests/prof/perf/test_structs.py"),
                         ["tests/prof/perf/test_structs.py", "tests.prof.perf.test_structs", "tests/prof/perf"])
        self.assertEqual((discovery._spellings("conftest.py"), discovery._spellings("tests/benchmark.sh")),
                         (["conftest.py"], ["tests/benchmark.sh"]))

    def test_which_lines_speak_of_performance(self):
        said = ("It trains much faster.", "Faster training with half the memory.", "about 60ns per iteration",
                "Throughput (img/s)", "runs at 30 fps", "a 3x speedup", "twice as fast as before", "Latency: 12 ms",
                "peak memory stays below 512 MB", "2.5 times faster than the reference", "0.21 s/iter on one GPU",
                "the overhead is negligible", "1200 img/s", "We benchmark the data loader.",
                # A word in lower case before a name or an acronym: the commonest sentence a README has about speed.
                "UltraJSON is an ultra fast JSON encoder and decoder written in pure C.", "A faster Python JSON library.",
                "Much faster PyTorch data loading than the default loader.", "Blazing fast HTTP server.",
                "Polars is a blazingly fast DataFrame library.", "The fastest JSON library for Python.",
                "Decoding is slower C code than the reference.", "Fast, and correct.", "Faster than the reference by far.",
                # A rate of anything, less memory, a change of a measured quantity, a complexity.
                "Twice as quick as the reference implementation.", "Processes 1.5M rows/s.",
                "Handles 50,000 requests per second on one core.", "Parses 300 documents per minute.",
                "2-3x less memory than pandas.", "Uses half the memory of the original.",
                "Startup time went from 1.2s to 0.3s.", "The index shrank from 120 MB to 40 MB.", "Runs in O(n log n).",
                "Lookup is O(1).", "this is slow (~2e5 it/s)", "Ingests 1e6 rows/s.", "Peaks at 1.2E3 MB.")
        silent = ("Fast R-CNN and Faster R-CNN are supported.", "| R50-C4 | 1x | 0.551 | 0.102 | 4.8 | 35.7 |",
                  "Models are stored in memory.", "Install the package first.", "See section 3.2 for details.",
                  "The schedule is 3x.", "version 2.0 is out", "a breakfast example",
                  "This is Faster R-CNN.", "We use Fast R-CNN as the baseline.", "configs/faster_rcnn_R_50_C4_1x.yaml",
                  "https://example.test/models/137257644/metrics.json", "see docs/2 dir/src for the files",
                  "It moved from version 1 to version 2.", "FOO(bar) is called first.", "Pages 3 and/or 4 apply.")
        for line in said:
            with self.subTest(line=line):
                self.assertEqual(len(discovery._statements(line)), 1)
        for line in silent:
            with self.subTest(line=line):
                self.assertEqual(discovery._statements(line), [])
        reasons = {line: discovery._statements(line)[0][1] for line in said}
        self.assertEqual(reasons["Blazing fast HTTP server."], "compares speeds: fast")
        self.assertEqual(reasons["Processes 1.5M rows/s."], "gives a number with a unit: 1.5M rows/s")
        self.assertEqual(reasons["2-3x less memory than pandas."], "names a measure: less memory")
        self.assertEqual(reasons["Startup time went from 1.2s to 0.3s."], "gives a number with a unit: from 1.2s to 0.3s")
        self.assertEqual(reasons["Runs in O(n log n)."], "states a complexity: O(n log n)")


INSIDE = ("Write the candidates outside the repository that is read (its working tree and its Git directory), or inside "
          "its .nanolize directory")
UNWRITABLE = "The output cannot be written there: its directory cannot be made or written"


class EntryTests(Fixture):
    """The command and the MCP tool give the finder's own result."""
    def setUp(self):
        super().setUp()
        self.write({"README.md": "It is faster.\n", "tools/benchmark.py": "def benchmark_all():\n    pass\n"})
        self.commit()

    def test_the_command_prints_the_result_and_reads_only(self):
        with redirect_stdout(io.StringIO()) as output:
            code = cli.main(["discover-performance-claims", str(self.root), "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue()), discovery.discover_performance_claims(self.root))
        with redirect_stdout(io.StringIO()) as output:
            code = cli.main(["discover-performance-claims", str(self.root / "missing"), "--json"])
        self.assertEqual((code, json.loads(output.getvalue())["error"]), (2, "FileNotFoundError"))

    def test_an_output_file_takes_the_whole_list_and_the_answer_names_it(self):
        whole = discovery.discover_performance_claims(self.root)
        brief = {**{key: value for key, value in whole.items() if key != "candidates"}, "left_out": ["candidates"]}
        self.assertTrue(whole["candidates"])
        notes = self.base / "notes"
        notes.mkdir()
        for number, call in enumerate((
                lambda output: discovery.discover_performance_claims(self.root, output=output),
                lambda output: mcp_server.discover_performance_claims(str(self.root), output=str(output)),
                lambda output: self.command("--output", output))):
            output = notes / f"candidates-{number}.json"
            with self.subTest(call=number):
                self.assertEqual(call(output), {**brief, "output_path": str(output)})
                self.assertEqual(json.loads(output.read_text()), whole)
        self.assertEqual(self.git("status", "--porcelain"), "")
        # Under the repository's own .nanolize directory it may stand too.
        inside = self.root / ".nanolize" / "candidates.json"
        inside.parent.mkdir()
        self.assertEqual(discovery.discover_performance_claims(self.root, output=inside)["output_path"], str(inside))

    def command(self, *arguments):
        with redirect_stdout(io.StringIO()) as output:
            code = cli.main(["discover-performance-claims", str(self.root), *map(str, arguments), "--json"])
        self.assertEqual(code, 0, output.getvalue())
        return json.loads(output.getvalue())

    def test_an_output_that_will_not_do_is_refused_before_anything_is_read(self):
        taken = self.base / "taken.json"
        taken.write_text("{}")
        link = self.base / "link.json"
        os.symlink(self.base / "elsewhere.json", link)
        for output, words in ((self.base / "candidates.txt", "The output must be a new .json file"),
                              (taken, "The output already exists; choose a new path"),
                              (link, "The output already exists; choose a new path"),
                              (self.root / "candidates.json", INSIDE), (self.root / "docs" / "candidates.json", INSIDE),
                              (self.root / ".git" / "candidates.json", INSIDE),
                              (self.root / ".git" / ".nanolize" / "candidates.json", INSIDE),
                              (taken / "below-a-file.json", UNWRITABLE)):
            with self.subTest(output=output.name), patch.object(discovery, "_listed") as listed, \
                    self.assertRaisesRegex(ValueError, "^" + re.escape(words) + "$"):
                discovery.discover_performance_claims(self.root, output=output)
            listed.assert_not_called()
        self.assertEqual((taken.read_text(), (self.base / "elsewhere.json").exists(), self.git("status", "--porcelain")),
                         ("{}", False, ""))
        from mcp.server.mcpserver.exceptions import ToolError
        with self.assertRaisesRegex(ToolError, "ValueError: The output already exists; choose a new path"):
            mcp_server.discover_performance_claims(str(self.root), output=str(taken))
        with redirect_stdout(io.StringIO()) as printed:
            code = cli.main(["discover-performance-claims", str(self.root), "--output", str(taken), "--json"])
        self.assertEqual((code, json.loads(printed.getvalue())["message"]), (2, "The output already exists; choose a new path"))

    def test_the_output_stands_outside_the_whole_repository_also_for_a_directory_below_its_top(self):
        # The reviewed directory is a directory of a larger repository: its top and its Git directory are closed too.
        self.write({"project/README.md": "It is faster.\n", "project/tools/benchmark.py": "def benchmark_all():\n    pass\n"})
        self.commit()
        project = self.root / "project"
        for output in (self.root / "list.json", self.root / "docs" / "list.json", self.root / ".git" / "list.json",
                       project / "list.json"):
            with self.subTest(output=str(output.relative_to(self.root))), patch.object(discovery, "_listed") as listed, \
                    self.assertRaisesRegex(ValueError, "^" + re.escape(INSIDE) + "$"):
                discovery.discover_performance_claims(project, output=output)
            listed.assert_not_called()
        self.assertEqual(self.git("status", "--porcelain"), "")
        for output in (self.root / ".nanolize" / "list.json", project / ".nanolize" / "list.json", self.base / "out" / "list.json"):
            with self.subTest(output=str(output)):
                self.assertEqual(discovery.discover_performance_claims(project, output=output)["output_path"], str(output))
                self.assertTrue(output.is_file())

    def test_the_output_stands_outside_the_git_directory_that_a_linked_working_tree_shares(self):
        # A linked working tree has a Git directory of its own inside that of the repository it was added to,
        # which holds the objects and the references of both: all of it is the repository that is read.
        self.write({"README.md": "It is faster.\n"})
        self.commit()
        linked = self.base / "linked"
        self.git("worktree", "add", "--quiet", "-b", "other", str(linked))
        for output in (self.root / ".git" / "list.json", self.root / ".git" / "worktrees" / "linked" / "list.json",
                       self.root / ".git" / "refs" / "list.json", linked / "list.json"):
            with self.subTest(output=str(output)), patch.object(discovery, "_listed") as listed, \
                    self.assertRaisesRegex(ValueError, "^" + re.escape(INSIDE) + "$"):
                discovery.discover_performance_claims(linked, output=output)
            listed.assert_not_called()
        output = self.base / "out" / "list.json"
        self.assertEqual(discovery.discover_performance_claims(linked, output=output)["output_path"], str(output))

    def test_a_place_that_cannot_be_written_is_found_before_anything_is_read(self):
        if os.geteuid() == 0:
            self.skipTest("no directory is closed to the superuser")
        closed = self.base / "closed"
        closed.mkdir()
        os.chmod(closed, 0o500)
        self.addCleanup(os.chmod, closed, 0o700)
        for output in (closed / "list.json", closed / "deeper" / "list.json"):
            with self.subTest(output=output.name), patch.object(discovery, "_listed") as listed, \
                    self.assertRaisesRegex(ValueError, "^" + re.escape(UNWRITABLE) + "$"):
                discovery.discover_performance_claims(self.root, output=output)
            listed.assert_not_called()

    def test_a_list_that_reached_a_bound_is_no_failed_command(self):
        with patch.dict(discovery.MAX_OF_FILE, {"benchmark": 1}), redirect_stdout(io.StringIO()) as output:
            code = cli.main(["discover-performance-claims", str(self.root), "--json"])
        self.assertEqual((code, json.loads(output.getvalue())["complete"]), (0, False))

    def test_the_tool_answers_the_same_and_says_what_it_may_write(self):
        self.assertEqual(mcp_server.discover_performance_claims(str(self.root)), discovery.discover_performance_claims(self.root))
        policy = operations.OPERATIONS["discover_performance_claims"]
        # It reads the target and, when a file is named for the list, writes that file: as the plan tool is said.
        self.assertEqual(policy["effects"], ["read_target", "write_evidence"])
        self.assertEqual(policy["annotations"], operations.OPERATIONS["plan_capabilities"]["annotations"])
        self.assertEqual(policy["annotations"]["destructiveHint"], False)
        from mcp.server.mcpserver.exceptions import ToolError
        with self.assertRaisesRegex(ToolError, "FileNotFoundError"):
            mcp_server.discover_performance_claims(str(self.root / "missing"))


if __name__ == "__main__":
    unittest.main()
