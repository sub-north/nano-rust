# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize count-tokens``: an author counts its workspace as the job's size measurement will.

The command has to give the number the job gives after it integrated the workspace's files into a
candidate, from the directory alone: no job, no saved state, no network, and nothing of the
directory imported or run.
"""
import contextlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nanolize
from nanolize import cli, code_size, execution, prompt_views, repository, rewrite, token_count

import test_execution as fixture
from test_tokenizer_offline import Offline

SRC = str(Path(nanolize.__file__).resolve().parents[1])
CORE = "def run(value):\n    return value * 2\n"  # 11 tokens
# Files an author may leave in its workspace, by what a measurement makes of them.
DRAFTS = {
    "pkg/__init__.py": "from .core import run\n",
    "pkg/core.py": CORE,
    "pkg/legacy.py": "# -*- coding: latin-1 -*-\nNAME = 'caf\xe9'\n".encode("latin-1"),  # read by its declaration
    "pkg/table.json": json.dumps({"labels": ["left", "right"]}),
    "pkg/labels.txt": b"first\r\nsecond\r\n",
    "README.md": "# What the author wrote about it\n",  # a document the author wrote counts
    "docs/usage.rst": "Usage\n=====\n",
    "Makefile": "all:\n\tpython -m pkg\n",
    ".hidden.cfg": "[section]\nkey = value\n",
}


def write(root, files):
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


def by_hand(files):
    """The sum of each file's own tokens, decoded as the measurement decodes it."""
    encoder = code_size._tokenizer()
    return sum(len(encoder.encode_ordinary(
        data.decode("latin-1" if name == "pkg/legacy.py" else "utf-8") if isinstance(data, bytes) else data))
        for name, data in files.items())


class TokenCountTests(Offline):
    """Every count here is made where no connection is possible and tiktoken's cache is empty."""

    def setUp(self):
        super().setUp()
        self.workspace = self.top / "authoring"
        self.workspace.mkdir()
        write(self.workspace, DRAFTS)

    def command(self, *arguments):
        """The command in this process: (exit status, what it printed)."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = cli.main(["count-tokens", *map(str, arguments)])
        return code, printed.getvalue()

    def test_a_directory_counts_what_the_measurement_counts_for_new_files(self):
        counted = token_count.count(self.workspace)
        # The job's own measurement of the same files, against an original that holds none of them.
        measured = code_size.measure_code_size(self.workspace, original=token_count.NOTHING_FREE)
        self.assertEqual({name: entry["tokens"] for name, entry in counted["files"].items()},
                         {name: entry["tokens"] for name, entry in measured["inventory"].items()})
        self.assertEqual(sorted(counted["files"]), sorted(DRAFTS))
        self.assertEqual((counted["total_tokens"], counted["source_tokens"], counted["configuration_tokens"]),
                         (measured["total_tokens"], measured["source_tokens"], measured["configuration_tokens"]))
        self.assertEqual(counted["total_tokens"], by_hand(DRAFTS))
        self.assertEqual(counted["source_tokens"], by_hand({name: data for name, data in DRAFTS.items() if name.endswith(".py")}))
        self.assertEqual((counted["complete"], counted["unmeasured"], counted["warnings"], counted["tokenizer"]),
                         (True, [], [], code_size.TOKENIZER))
        self.assertEqual(counted["files"]["pkg/core.py"], {"category": "source", "tokens": 11, "lines": 2, "bytes": len(CORE)})
        self.assertEqual({counted["files"][name]["category"] for name in ("README.md", "Makefile", "pkg/table.json")},
                         {"configuration"})

    def test_a_skipped_directory_that_holds_tracked_files_is_named_by_the_snapshot(self):
        root = self.top / "tracked"
        write(root, {"pkg/venv/core.py": CORE, "pkg/vendor/lib.py": CORE,
                     ".nanolize/private.py": CORE, "other/venv/local.py": CORE})
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "add", "-f", "pkg/venv/core.py", "pkg/vendor/lib.py", ".nanolize/private.py"],
                       cwd=root, check=True, capture_output=True)
        snapshot = repository.collect_snapshot(root)
        # pkg/venv/ for its tracked file: not private state, and not other/venv/, whose file is untracked.
        self.assertEqual(snapshot["unmeasured"], ["pkg/vendor/", "pkg/venv/"])
        self.assertEqual(snapshot["files"], {})

    def test_known_output_directories_cannot_fill_the_omission_preview(self):
        root = self.top / "tracked"
        files = {f"app{index:02d}/build/generated.py": CORE for index in range(20)}
        files["z/venv/source.py"] = CORE
        write(root, files)
        subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)
        subprocess.run(["git", "add", "-f", "."], cwd=root, check=True, capture_output=True)
        snapshot = repository.collect_snapshot(root)
        self.assertEqual(len(snapshot["unmeasured"]), 20)
        self.assertIn("z/venv/", snapshot["unmeasured"])

    def test_an_authors_count_is_the_size_the_job_measures_after_integration(self):
        # The original as a job froze it: production code, a test, a document and a launcher file.
        original = self.top / "original"
        write(original, {"pkg/__init__.py": "", "pkg/core.py": "def run(value):\n    doubled = value + value\n    return doubled\n",
                         "pkg/unused.py": "UNUSED = 1\n", "tests/test_core.py": "from pkg import run\nassert run(2) == 4\n",
                         "LICENSE": "The original notice\n", "Makefile": "test:\n\tpython -m pytest\n"})
        frozen = code_size.measure_code_size(original)
        # What a job never takes from a workspace stands beside the drafts.
        write(self.workspace, {".nanolize-rewrite/contract.json": "{}", ".nanolize-rewrite/knowledge/index.json": "{}",
                               "nanolize-report-mapping.json": '{"schema_version":1,"capabilities":{}}',
                               "pkg/__pycache__/core.cpython-312.pyc": b"\x00\x01", ".venv/lib/site.py": "X = 1\n"})
        counted = token_count.count(self.workspace)
        rewrite.integrate(self.workspace, original, ["tests/test_core.py", "LICENSE"])
        candidate = code_size.measure_code_size(original, original=frozen)
        self.assertEqual({name: entry["tokens"] for name, entry in counted["files"].items()},
                         {name: entry["tokens"] for name, entry in candidate["inventory"].items()})
        self.assertEqual((counted["total_tokens"], counted["source_tokens"], counted["configuration_tokens"]),
                         (candidate["total_tokens"], candidate["source_tokens"], candidate["configuration_tokens"]))
        self.assertEqual(sorted(candidate["excluded_files"]), ["LICENSE", "tests/test_core.py"])  # the verifier's, free
        self.assertEqual(counted["left_out"], [".nanolize-rewrite/", ".venv/", "nanolize-report-mapping.json",
                                               "pkg/__pycache__/"])

    def test_what_a_job_never_takes_or_measures_is_left_out_by_name(self):
        write(self.workspace, {".git/config": "[core]\n", ".nanolize-rewrite/feedback.json": "{}",
                               ".nanolize/state.json": "{}", "nanolize-report-mapping.json": "{}",
                               "pkg/nanolize-report-mapping.json": '{"a": 1}',  # only the one at the top is nanolize's
                               "node_modules/dep/index.js": "x", "pkg/vendor/copied.py": "X = 1\n",
                               "build/lib/pkg/core.py": CORE, "pkg/target": "a file named like a skipped directory\n"})
        (self.workspace / "link.py").symlink_to("pkg/core.py")
        (self.workspace / "linked").symlink_to("pkg", target_is_directory=True)
        counted = token_count.count(self.workspace)
        self.assertEqual(sorted(counted["files"]), sorted([*DRAFTS, "pkg/nanolize-report-mapping.json"]))
        self.assertEqual(counted["left_out"], [".git/", ".nanolize-rewrite/", ".nanolize/", "build/", "link.py", "linked/",
                                               "nanolize-report-mapping.json", "node_modules/", "pkg/target", "pkg/vendor/"])
        self.assertTrue(counted["complete"])
        # A repository snapshot, which the job's measurement reads, leaves the same directories and names out.
        snapshot = repository.collect_snapshot(self.workspace, analyze=False)
        self.assertEqual(sorted(set(snapshot["files"]) - {"link.py", "nanolize-report-mapping.json"}), sorted(counted["files"]))

    def test_a_file_that_is_no_text_makes_the_count_a_subtotal(self):
        write(self.workspace, {"logo.png": b"\x89PNG\r\n\x1a\n\x00", "pkg/data.bin": b"\x00\xff\x01"})
        counted = token_count.count(self.workspace)
        self.assertEqual((counted["complete"], counted["unmeasured"]), (False, ["logo.png", "pkg/data.bin"]))
        self.assertEqual(counted["total_tokens"], by_hand(DRAFTS))
        self.assertEqual(len(counted["warnings"]), 2)
        # As a candidate that holds them is measured: incomplete, with the same subtotal.
        measured = code_size.measure_code_size(self.workspace, original=token_count.NOTHING_FREE)
        self.assertEqual((measured["complete"], measured["total_tokens"]), (False, counted["total_tokens"]))
        code, printed = self.command(self.workspace)
        self.assertEqual(code, 1)
        self.assertIn("a subtotal", printed.splitlines()[0])
        self.assertIn("Warning: Token measurement unavailable for logo.png", printed)

    def test_one_file_is_counted_alone(self):
        counted = token_count.count(self.workspace / "pkg/core.py")
        self.assertEqual((counted["total_tokens"], list(counted["files"]), counted["left_out"]), (11, ["core.py"], []))
        self.assertNotIn("target", counted)

    def test_the_target_of_an_authoring_workspace_stands_beside_the_count(self):
        total = by_hand(DRAFTS)
        write(self.workspace, {".nanolize-rewrite/contract.json": json.dumps({"source_budget": {
            "metric": "tokens", "baseline_tokens": 4 * total, "target_tokens": total - 5, "target_percent": 12.5}})})
        counted = token_count.count(self.workspace)
        self.assertEqual(counted["target"], {"tokens": total - 5, "percent": 12.5, "original_tokens": 4 * total})
        code, printed = self.command(self.workspace)
        self.assertEqual(code, 0)
        self.assertIn("Size target (advisory): %d tokens, 12.5%% of the original's %d; this count is 5 above it"
                      % (total - 5, 4 * total), printed)
        for broken in ("not json", "{}", json.dumps({"source_budget": {"target_tokens": "many"}})):
            write(self.workspace, {".nanolize-rewrite/contract.json": broken})
            self.assertNotIn("target", token_count.count(self.workspace))

    def test_the_target_for_a_workspace_is_the_candidates_less_what_the_verifiers_files_count(self):
        # Before: the count of a workspace stood beside the target of the whole candidate, which also holds the
        # verifier's own files. In a measured run an author read "847 below it" where the job, which counts an
        # unchanged .gitignore and a pyproject.toml of the verifier's with the author's files, measured 981 above.
        total = by_hand(DRAFTS)
        write(self.workspace, {".nanolize-rewrite/contract.json": json.dumps({"source_budget": {
            "metric": "tokens", "baseline_tokens": 4 * total, "target_tokens": total + 40, "target_percent": 12.5}}),
            ".nanolize-rewrite/verifier-files.json": json.dumps(rewrite.verifier_notice([".gitignore", "tests/"], counted=65))})
        counted = token_count.count(self.workspace)
        self.assertEqual(counted["target"], {"tokens": total + 40, "percent": 12.5, "original_tokens": 4 * total,
                                             "verifier_tokens": 65, "workspace_tokens": total - 25})
        code, printed = self.command(self.workspace)
        self.assertEqual(code, 0)
        self.assertIn("Size target (advisory): %d tokens for the whole candidate, 12.5%% of the original's %d. The "
                      "verifier's own files, which are no part of this workspace, count 65 of them in every candidate: "
                      "the target for this workspace is %d, and this count is 25 above it"
                      % (total + 40, 4 * total, total - 25), printed)
        self.assertNotIn("40 below it", printed)  # what the whole candidate's target said of the same files
        # A notice that names no such number (the verifier's files count nothing, or a job sealed before there
        # was one) leaves the target the contract's, as it was.
        for notice in (rewrite.verifier_notice([".gitignore"]), {"size": {"tokens": "many"}}, {"size": {"tokens": -3}}, []):
            write(self.workspace, {".nanolize-rewrite/verifier-files.json": json.dumps(notice)})
            self.assertEqual(token_count.count(self.workspace)["target"],
                             {"tokens": total + 40, "percent": 12.5, "original_tokens": 4 * total})
        code, printed = self.command(self.workspace)
        self.assertIn("Size target (advisory): %d tokens, 12.5%% of the original's %d; this count is 40 below it"
                      % (total + 40, 4 * total), printed)
        # The verifier's own files count as much as the whole target, or more: nothing is left for a workspace,
        # and that is what is said (before: "the target for this workspace is 0, and this count is N above it").
        for held in (total + 40, 10 * total):
            write(self.workspace, {".nanolize-rewrite/verifier-files.json": json.dumps(rewrite.verifier_notice([], counted=held))})
            self.assertEqual(token_count.count(self.workspace)["target"],
                             {"tokens": total + 40, "percent": 12.5, "original_tokens": 4 * total, "verifier_tokens": held})
            code, printed = self.command(self.workspace)
            self.assertEqual(code, 0)
            self.assertIn("count %d of them in every candidate, as much as the target or more: no size of this workspace "
                          "meets it" % held, printed)
            self.assertNotIn("the target for this workspace is", printed)

    def test_what_the_verifiers_files_count_is_what_a_candidate_measures_beyond_the_authors_files(self):
        # The original as a job froze it: besides its code, a test, a notice and a launcher file (free in a
        # candidate that holds them unchanged), ignore rules and a data file a check reads (both count), and
        # a pyproject.toml whose pytest settings cannot be told from its other settings (kept whole, counts).
        original = self.top / "original"
        whole = "[tool.pytest]\naddopts = '-q'\n\n[tool.pytest.ini_options]\ntestpaths = ['tests']\n"
        write(original, {"pkg/__init__.py": "", "pkg/core.py": "def run(value):\n    doubled = value + value\n    return doubled\n",
                         "tests/test_core.py": "from pkg import run\nassert run(2) == 4\n", "LICENSE": "The original notice\n",
                         "Makefile": "test:\n\tpython -m pytest\n", ".gitignore": "*.pyc\n__pycache__/\nbuild/\n",
                         "data/expected.json": json.dumps({"doubled": [2, 4, 8]})})
        frozen = code_size.measure_code_size(original)
        protected = ["tests/test_core.py", "LICENSE", ".gitignore", "data/expected.json"]
        held = rewrite.verifier_tokens(original, protected, frozen["inventory"])
        self.assertEqual(held, by_hand({name: (original / name).read_text() for name in (".gitignore", "data/expected.json")}))
        self.assertGreater(held, 0)
        counted = token_count.count(self.workspace)
        rewrite.integrate(self.workspace, original, protected)
        candidate = code_size.measure_code_size(original, original=frozen)
        self.assertEqual(candidate["total_tokens"], counted["total_tokens"] + held)
        # Nothing of the verifier's that is free in a candidate is in the number, nor a path that holds no file.
        self.assertEqual(rewrite.verifier_tokens(original, ["tests/test_core.py", "LICENSE", "Makefile", "absent.cfg"],
                                                 frozen["inventory"]), by_hand({".gitignore": "*.pyc\n__pycache__/\nbuild/\n"}))

    def test_settings_the_verifier_keeps_or_restores_in_shared_files_are_counted_too(self):
        # No check reads these files, so no protected list names them: integration keeps a shared file whole when
        # its pytest settings cannot be separated, and restores the original's pytest sections into the others.
        sections = "[tool:pytest]\naddopts = -q --strict-markers\ntestpaths = tests\n"
        for name, text, exact in (("setup.cfg", "[metadata]\nname = pkg\n\n" + sections, False),
                                  ("pytest.ini", "[pytest]\naddopts = -q\n", True)):
            with self.subTest(name):
                original = self.top / ("original-" + name)
                write(original, {"pkg/core.py": CORE, "tests/test_core.py": "assert True\n", name: text})
                frozen = code_size.measure_code_size(original)
                held = rewrite.verifier_tokens(original, ["tests/test_core.py"], frozen["inventory"])
                self.assertGreater(held, 0)
                counted = token_count.count(self.workspace)
                rewrite.integrate(self.workspace, original, ["tests/test_core.py"])
                candidate = code_size.measure_code_size(original, original=frozen)
                beyond = candidate["total_tokens"] - counted["total_tokens"]
                # A file kept whole counts what the original's measurement counted; a restored section is counted
                # on its own text, which is what it adds to the author's file give or take a token at the seam.
                self.assertEqual(beyond, held) if exact else self.assertLessEqual(abs(beyond - held), 2)

    def test_the_command_prints_the_total_and_every_file_largest_first(self):
        code, printed = self.command(self.workspace)
        lines = printed.splitlines()
        counted = token_count.count(self.workspace)
        self.assertEqual(code, 0)
        self.assertEqual(lines[0], "%d tokens in %d files of %s: source %d, configuration %d" % (
            counted["total_tokens"], len(DRAFTS), self.workspace.resolve(), counted["source_tokens"],
            counted["configuration_tokens"]))
        listed = [(int(line.split()[0]), line.split()[1]) for line in lines[1:1 + len(DRAFTS)]]
        self.assertEqual(sorted(listed, key=lambda item: (-item[0], item[1])), listed)
        self.assertEqual({name: tokens for tokens, name in listed},
                         {name: entry["tokens"] for name, entry in counted["files"].items()})
        self.assertIn("  pkg/table.json  (configuration)", printed)
        self.assertIn("No network is used.", printed)
        code, printed = self.command(self.workspace, "--json")
        self.assertEqual((code, json.loads(printed)), (0, counted))

    def test_a_path_that_is_not_there_and_a_directory_beyond_a_jobs_limits_are_errors(self):
        code, printed = self.command(self.top / "nothing")
        self.assertEqual((code, printed), (2, "nanolize: No file or directory to count: " + str(self.top / "nothing") + "\n"))
        code, printed = self.command(self.top / "nothing", "--json")
        self.assertEqual((code, json.loads(printed)["error"]), (2, "ValueError"))
        with mock.patch.object(token_count, "MAX_FILES", 3):
            with self.assertRaisesRegex(ValueError, "holds more than a job measures"):
                token_count.count(self.workspace)
        with mock.patch.object(token_count, "MAX_TOTAL_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "holds more than a job measures"):
                token_count.count(self.workspace)

    def test_without_the_vocabulary_the_command_says_so_and_counts_nothing(self):
        with mock.patch.object(code_size, "files", lambda name: self.top / "no-package"):
            code, printed = self.command(self.workspace)
        self.assertEqual(code, 2)
        self.assertIn("nanolize: The tokenizer vocabulary that ships with nanolize cannot be read", printed)


class CommandLineTests(unittest.TestCase):
    """The command as an author runs it: this interpreter by its path, -P, in the workspace."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.workspace, self.cache = self.top / "authoring", self.top / "cache"
        self.workspace.mkdir()
        self.cache.mkdir()
        write(self.workspace, DRAFTS)

    def run_command(self, *arguments, flags=("-P",)):
        return subprocess.run([sys.executable, *flags, "-m", "nanolize", "count-tokens", *arguments], cwd=self.workspace,
                              capture_output=True, text=True, timeout=120,
                              env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": SRC, "HOME": str(self.top),
                                   "TIKTOKEN_CACHE_DIR": str(self.cache)})

    def test_the_command_agrees_with_the_measurement_and_leaves_nothing_behind(self):
        before = sorted(path.relative_to(self.top).as_posix() for path in self.top.rglob("*"))
        done = self.run_command(".", "--json")
        self.assertEqual(done.returncode, 0, done.stderr)
        counted = json.loads(done.stdout)
        measured = code_size.measure_code_size(self.workspace, original=token_count.NOTHING_FREE)
        self.assertEqual((counted["total_tokens"], counted["source_tokens"], counted["configuration_tokens"]),
                         (measured["total_tokens"], measured["source_tokens"], measured["configuration_tokens"]))
        self.assertEqual(counted["total_tokens"], by_hand(DRAFTS))
        self.assertEqual(counted["path"], str(self.workspace))
        plain = self.run_command()  # the workspace is the default
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertTrue(plain.stdout.startswith("%d tokens in %d files of " % (measured["total_tokens"], len(DRAFTS))))
        # Read-only: no file was written in the workspace, and nothing was fetched into tiktoken's cache.
        self.assertEqual(sorted(path.relative_to(self.top).as_posix() for path in self.top.rglob("*")), before)

    def test_nothing_of_the_workspace_is_imported_or_run(self):
        # Modules named like ones the command imports, a startup hook and a package named nanolize: each
        # would leave a mark if Python read it. The marks are files of the workspace, so a count sees them too.
        mark = "from pathlib import Path\nPath(__file__).with_suffix('.ran').write_text('ran')\n"
        write(self.workspace, {name: mark for name in ("json.py", "tokenize.py", "tiktoken.py", "regex.py",
                                                       "sitecustomize.py", "nanolize/__init__.py", "nanolize/cli.py")})
        done = self.run_command(".", "--json")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([path.name for path in self.workspace.rglob("*.ran")], [])
        self.assertIn("nanolize/__init__.py", json.loads(done.stdout)["files"])
        # Without -P Python puts the working directory first on its module path: the reason the command is given with it.
        unsafe = self.run_command(".", "--json", flags=())
        self.assertNotEqual([path.name for path in self.workspace.rglob("*.ran")], [], unsafe.stdout + unsafe.stderr)


# How the prompt introduces the command; what follows, up to the parenthesis, is the shell line itself.
NAMED = re.compile(r"run this command in this workspace: (.+?) \(a file or a directory may stand")


class AuthorPromptTests(unittest.TestCase):
    """Every author is told the command, by this interpreter's path, and that it needs no network."""

    def prompt(self, **options):
        with tempfile.TemporaryDirectory() as directory:
            return rewrite.runner_prompt(rewrite.runner_paths(directory), **options)

    def test_the_command_is_this_interpreter_by_its_path_with_no_import_from_the_workspace(self):
        self.assertEqual(shlex.split(rewrite.count_command()), [sys.executable, "-P", "-m", "nanolize", "count-tokens", "."])
        self.assertTrue(os.path.isabs(shlex.split(rewrite.count_command())[0]))
        # A path with a space still is one word of the shell line.
        self.assertEqual(shlex.split(rewrite.count_command("/opt/my tools/bin/python"))[0], "/opt/my tools/bin/python")

    def test_every_authors_prompt_names_the_command_and_says_it_needs_no_network(self):
        for options in ({}, {"controller": True}):
            with self.subTest(options):
                prompt = self.prompt(**options)
                (line,) = [line for line in prompt.split("\n") if "count-tokens" in line]
                self.assertEqual(NAMED.search(line).group(1), rewrite.count_command())
                for said in ("it needs no network: the tokenizer and its vocabulary are part of nanolize",
                             "Install or download no tokenizer", "as the job's size measurement counts them",
                             "go by actual_size in the feedback"):
                    self.assertIn(said, line)

    def test_the_knowledge_query_is_named_with_the_same_interpreter_and_runs_in_a_workspace(self):
        # Before: the prompt named the bare program ("nanolize knowledge-query ... when the tool is
        # installed"), and in one run an author looked for it and did not find it on its PATH.
        prompt = self.prompt()
        self.assertEqual(shlex.split(rewrite.query_command()), [
            sys.executable, "-P", "-m", "nanolize", "knowledge-query", ".nanolize-rewrite/knowledge",
            "--capability", "CAPABILITY_ID", "--json"])
        self.assertIn("You may run " + rewrite.query_command() + " for one capability's records", prompt)
        self.assertNotIn("You may use nanolize knowledge-query", prompt)
        self.assertEqual(shlex.split(rewrite.query_command("/opt/my tools/bin/python"))[0], "/opt/my tools/bin/python")
        # The line as an author runs it, in a workspace that holds a knowledge package and a module
        # named like one the command imports, which -P keeps Python from importing.
        from nanolize.capabilities import plan_capabilities
        from nanolize.knowledge_operations import build_agent_knowledge, export_agent_knowledge
        with tempfile.TemporaryDirectory() as directory:
            root, work = Path(directory) / "original", Path(directory) / "authoring"
            root.mkdir()
            (work / ".nanolize-rewrite").mkdir(parents=True)
            (root / "core.py").write_text("def run(value):\n    return value * 2\n")
            manifest = {"schema_version": 1, "name": "Fixture", "goal": "Query",
                        "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                         {"id": "core", "label": "Core", "parent": "app", "required": True,
                                          "paths": ["core.py"], "description": "Doubles a value."}],
                        "checks": [{"name": "c", "capabilities": ["core"], "argv": [sys.executable, "-c", "import core"]}]}
            for argv in (["init", "-q"], ["add", "."],
                         ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
                subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
            plan = plan_capabilities(root, build_agent_knowledge(root, manifest)["manifest"], excluded=[])
            export_agent_knowledge(plan, work / ".nanolize-rewrite/knowledge")
            (work / "json.py").write_text("raise SystemExit('imported from the workspace')\n")
            line = rewrite.query_command().replace("CAPABILITY_ID", "core")
            done = subprocess.run(line, shell=True, cwd=work, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr[-500:])
            self.assertEqual(json.loads(done.stdout)["operation"], "knowledge_query")

    def test_the_views_of_the_prompt_name_a_sample_interpreter_and_none_of_this_machine(self):
        views = [view for view in prompt_views.views() if view["key"].startswith("author/prompt[")]
        # One for each kind of call, with the two of a job that measures performance (one whose criteria are
        # designed benchmarks, one whose criteria are numbers of the project's own benchmark command) and the two
        # of a job that compares what authors write with the original (one that sends no drafts back, one that does),
        # and the one of a job that builds what its authors hand in.
        self.assertEqual(len(views), 14)
        for view in views:
            with self.subTest(view["key"]):
                self.assertEqual(NAMED.search(view["text"]).group(1), rewrite.count_command(prompt_views.PYTHON))
                self.assertNotIn(sys.executable, view["text"])

    def test_the_named_command_runs_as_it_stands(self):
        with tempfile.TemporaryDirectory() as directory:
            write(Path(directory), {"core.py": CORE, ".nanolize-rewrite/contract.json": "{}"})
            # In the environment a job starts its author's runner in (execution._worker_environment).
            done = subprocess.run(NAMED.search(self.prompt()).group(1) + " --json", shell=True, cwd=directory,
                                  capture_output=True, text=True, timeout=120, env=execution._worker_environment(scheduler=False))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((json.loads(done.stdout)["total_tokens"], json.loads(done.stdout)["left_out"]),
                         (11, [".nanolize-rewrite/"]))


class JobTests(unittest.TestCase):
    """A whole job with an owner's own runner (no adapter of nanolize's): what its author counts with
    the command of its prompt is the size the job then measures."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    control = fixture.ExecutionTests.control
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def test_a_jobs_author_counts_what_the_job_then_measures(self):
        # The author takes the command from its prompt and runs it in its workspace, in the environment
        # the job gave its runner; it writes what came back beside the frozen inputs.
        self.runner.write_text(
            "from pathlib import Path\nimport json, re, shlex, subprocess, sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r}); (root / 'extra.py').unlink(missing_ok=True)\n"
            "(root / 'settings.json').write_text(json.dumps({'default': 9}))\n"
            f"command = re.search({NAMED.pattern!r}, prompt).group(1)\n"
            "done = subprocess.run(shlex.split(command) + ['--json'], cwd=root, capture_output=True, text=True)\n"
            "(control / 'count-seen.json').write_text(json.dumps({'command': command, 'code': done.returncode,\n"
            "                                                     'out': done.stdout, 'err': done.stderr}))\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        seen = json.loads(self.control(job, "count-seen.json").read_text())
        self.assertEqual((seen["command"], seen["code"]), (rewrite.count_command(), 0), seen["err"])
        counted, measured = json.loads(seen["out"]), result["result"]["size"]
        self.assertEqual((counted["total_tokens"], counted["source_tokens"], counted["configuration_tokens"], counted["complete"]),
                         (measured["total_tokens"], measured["source_tokens"], measured["configuration_tokens"], measured["complete"]))
        self.assertEqual(sorted(counted["files"]), ["core.py", "settings.json"])
        self.assertGreater(counted["configuration_tokens"], 0)
        self.assertEqual(counted["left_out"], [".git/", ".nanolize-rewrite/"])
        self.assertEqual(counted["target"], {"tokens": measured["target_tokens"], "percent": measured["target_percent"],
                                             "original_tokens": measured["baseline_tokens"]})

    def test_the_target_an_author_counts_against_allows_for_the_files_the_verifier_keeps_in_every_candidate(self):
        # The original has ignore rules, which every candidate holds unchanged and the job's measurement counts.
        # Before: the author's count stood beside the whole candidate's target, so the two numbers it compared
        # were on different bases by exactly these files.
        (self.root / ".gitignore").write_text("*.pyc\n__pycache__/\n.venv/\nbuild/\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "Ignore rules")
        self.runner.write_text(
            "from pathlib import Path\nimport json, re, shlex, subprocess, sys\n"
            "root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()\n"
            f"(root / 'core.py').write_text({fixture.GOOD!r}); (root / 'extra.py').unlink(missing_ok=True)\n"
            f"command = re.search({NAMED.pattern!r}, prompt).group(1)\n"
            "done = subprocess.run(shlex.split(command) + ['--json'], cwd=root, capture_output=True, text=True)\n"
            "plain = subprocess.run(shlex.split(command), cwd=root, capture_output=True, text=True)\n"
            "(control / 'count-seen.json').write_text(json.dumps({'code': done.returncode, 'out': done.stdout,\n"
            "                                                     'err': done.stderr, 'plain': plain.stdout,\n"
            "                                                     'told': 'prints what is left of the target for this workspace' in prompt}))\n")
        controller = self.controller()
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        seen = json.loads(self.control(job, "count-seen.json").read_text())
        self.assertEqual(seen["code"], 0, seen["err"])
        counted, measured = json.loads(seen["out"]), result["result"]["size"]
        held = by_hand({".gitignore": "*.pyc\n__pycache__/\n.venv/\nbuild/\n"})
        # The job measures the author's files and the verifier's: the author is told how much the second are.
        self.assertEqual(measured["total_tokens"], counted["total_tokens"] + held)
        self.assertEqual(counted["target"], {"tokens": measured["target_tokens"], "percent": measured["target_percent"],
                                             "original_tokens": measured["baseline_tokens"], "verifier_tokens": held,
                                             "workspace_tokens": measured["target_tokens"] - held})
        # One basis: the author's count is as far from its workspace's target as the job's total from the job's.
        self.assertEqual(counted["total_tokens"] - counted["target"]["workspace_tokens"],
                         measured["total_tokens"] - measured["target_tokens"])
        self.assertIn("the target for this workspace is %d" % (measured["target_tokens"] - held), seen["plain"])
        self.assertTrue(seen["told"])
        # The job's own record and every other reader of the target keep the whole candidate's.
        self.assertEqual(json.loads(self.private(job, "rewrite-state.json").read_text())["verifier_tokens"], held)
        self.assertEqual(json.loads(self.control(job, "contract.json").read_text())["source_budget"]["target_tokens"],
                         measured["target_tokens"])


if __name__ == "__main__":
    unittest.main()
