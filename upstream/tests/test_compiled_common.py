# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The common layer of the compiled toolkit: what every language's toolkit plugs into."""
import contextlib
import io
import json
import shutil
import os
import stat
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from nanolize import compiled, languages, scenario_runner, scenarios
from nanolize.compiled import common

SOURCES = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}


def _script(path, text):
    path.write_text("#!/bin/sh\n" + text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class _Kit(types.SimpleNamespace):
    """A toolkit that builds nothing: ``build`` gives what the test names."""
    NAME = "fake"

    def check_shell(self, spec):
        if not isinstance(spec, dict):
            raise ValueError("a shell is an object")
        return dict(spec)

    def default_shell(self, tree):
        return {"read": "from the tree"}

    def available(self, env=None):
        self.environment = env
        return getattr(self, "found", {"ok": True, "programs": {}, "missing": []})

    def build(self, tree, spec, kind, files, out, **options):
        self.asked = {"tree": tree, "kind": kind, "files": files, "out": out, **options}
        return dict(self.built)


class ToolkitTests(unittest.TestCase):
    def test_a_toolkit_is_found_by_the_language_and_another_language_has_none(self):
        self.assertEqual(compiled.toolkit("cpp").NAME, "cpp")
        for language in ("python", "node", "cobol", None, 3):
            with self.subTest(language=language), self.assertRaisesRegex(ValueError, "no language with a compiled toolkit"):
                compiled.toolkit(language)
        self.assertEqual(compiled.names(), sorted(name for name in languages.LANGUAGES if languages.get(name).toolkit))

    def test_a_language_whose_toolkit_is_not_installed_is_said_so_and_a_broken_toolkit_is_not_hidden(self):
        entry = types.SimpleNamespace(toolkit="no_such_toolkit")
        with mock.patch.object(compiled.languages, "LANGUAGES", {"odd": entry}):
            with self.assertRaisesRegex(ValueError, "the toolkit of odd is not part of this installation"):
                compiled.toolkit("odd")
        # A toolkit that is there and cannot import something of its own is an error of the code, not a missing toolkit.
        with mock.patch.object(compiled.importlib, "import_module", side_effect=ModuleNotFoundError("x", name="other")):
            with self.assertRaises(ModuleNotFoundError):
                compiled.toolkit("cpp")


class RuntimeDirectoryTests(unittest.TestCase):
    def test_the_build_directory_of_a_tree_is_the_verifiers_and_never_a_file_of_a_candidate(self):
        # Every reader of a tree that leaves nanolize's own state out leaves this directory out by its name:
        # what an author's workspace gives a candidate, what a commit of a candidate takes, what is counted.
        from nanolize import repository, rewrite
        self.assertEqual(compiled.RUNTIME, ".nanolize-compiled")
        self.assertTrue(repository.is_private_state(compiled.RUNTIME) and repository.is_skipped_dir(compiled.RUNTIME))
        self.assertNotEqual(compiled.RUNTIME, rewrite.CONTROL)
        # One directory for the three kinds of a tree: what its tests compiled of it serves its benchmarks.
        self.assertEqual({compiled.build_directory("/tree", "cpp", kind) for kind in (*compiled.KINDS, None)},
                         {Path("/tree/.nanolize-compiled/cpp")})
        self.assertEqual(compiled.build_directory("/tree", "cpp"), Path("/tree/.nanolize-compiled/cpp"))
        self.assertEqual(compiled.KINDS, ("test", "scenario", "benchmark"))


class ShellTests(unittest.TestCase):
    def test_the_manifests_shells_are_normalized_and_what_is_wrong_names_the_language(self):
        self.assertEqual(compiled.shells(None), {})
        found = compiled.shells({"cpp": SOURCES})
        self.assertEqual(found["cpp"], compiled.toolkit("cpp").check_shell(SOURCES))
        self.assertEqual(found["cpp"]["flags"], ["-O2"])
        for value, said in (([], "build_shells must be an object"),
                            ({"python": {}}, r"build_shells\.python: 'python' is no language with a compiled toolkit"),
                            ({"cpp": {"kind": "make"}}, r"build_shells\.cpp: .*kind is one of cmake, sources"),
                            ({"cpp": {**SOURCES, "sources": []}}, r"build_shells\.cpp: sources must be a list of words, one at least")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, said):
                compiled.shells(value)

    def test_with_the_tree_a_shell_is_also_held_against_what_the_tree_has(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "lib").mkdir()
            (tree / "lib" / "a.c").write_text("int a(void) { return 1; }\n")
            self.assertEqual(compiled.shells({"cpp": SOURCES}, tree), compiled.shells({"cpp": SOURCES}))
            compiled.shells({"cpp": {**SOURCES, "sources": ["src/*.c"]}})  # without the tree nothing says it
            with self.assertRaisesRegex(ValueError, r"build_shells\.cpp: the pattern 'src/\*\.c' names no C or C\+\+ source"):
                compiled.shells({"cpp": {**SOURCES, "sources": ["src/*.c"]}}, tree)
            with self.assertRaisesRegex(ValueError, r"build_shells\.cpp: the include directory 'inc' is not in the tree"):
                compiled.shells({"cpp": {**SOURCES, "include": ["inc"]}}, tree)

    def test_the_shell_of_a_language_is_the_manifests_else_what_the_toolkit_reads_from_the_tree(self):
        self.assertEqual(compiled.shell_of({"build_shells": {"cpp": SOURCES}}, "cpp", "."),
                         compiled.toolkit("cpp").check_shell(SOURCES))
        for manifest in ({}, {"build_shells": {}}, {"build_shells": None}, None):
            with self.subTest(manifest=manifest):
                self.assertIsNone(compiled.shell_of(manifest, "cpp", "."))  # a C/C++ tree names no shell itself
        kit = _Kit()
        with mock.patch.object(compiled, "toolkit", return_value=kit):
            self.assertEqual(compiled.shell_of({}, "fake", "."), {"read": "from the tree"})
            self.assertEqual(compiled.shell_of({"build_shells": {"fake": {"own": 1}}}, "fake", "."), {"own": 1})


class CommandTests(unittest.TestCase):
    def test_a_check_is_stored_as_words_that_belong_to_no_machine(self):
        normalized = json.dumps(compiled.toolkit("cpp").check_shell(SOURCES), sort_keys=True)
        argv = compiled.command("cpp", "benchmark", SOURCES, ["tests/designed/bench_a.cpp"], "{report}",
                                calls={"bench_a": 30}, only=["bench_a"], jobs=4, sample_seconds=0.2, max_call_seconds=5)
        self.assertEqual(argv, [compiled.MARKER, "run", "--language", "cpp", "--kind", "benchmark", "--shell", normalized,
                                "--report", "{report}", "--calls", '{"bench_a": 30}', "--only", "bench_a", "--sample-seconds", "0.2",
                                "--max-call-seconds", "5", "--jobs", "4", "--", "tests/designed/bench_a.cpp"])
        self.assertEqual(compiled.MARKER, "nanolize-compiled")
        self.assertEqual(compiled.command("cpp", "test", SOURCES, ["t.cpp"], "{junit_path}"),
                         [compiled.MARKER, "run", "--language", "cpp", "--kind", "test", "--shell", normalized,
                          "--report", "{junit_path}", "--", "t.cpp"])
        self.assertFalse(any(os.path.isabs(word) or sys.executable in word for word in argv))
        for kind, shell, files, said in (("lint", SOURCES, ["a.cpp"], "no kind of designed file"),
                                         ("test", SOURCES, ["/etc/a.cpp"], "inside the tree"),
                                         ("test", SOURCES, ["../a.cpp"], "inside the tree"), ("test", SOURCES, [""], "a path from the tree"),
                                         ("test", {"kind": "make"}, ["a.cpp"], "kind is one of cmake, sources")):
            with self.subTest(kind=kind, files=files), self.assertRaisesRegex(ValueError, said):
                compiled.command("cpp", kind, shell, files, "r")
        with self.assertRaisesRegex(ValueError, "no language with a compiled toolkit"):
            compiled.command("python", "test", SOURCES, ["a.py"], "r")

    def test_a_command_is_read_back_and_what_is_no_command_is_said(self):
        argv = compiled.command("cpp", "benchmark", SOURCES, ["d/bench_a.cpp", "d/bench_b.cpp"], "{report}", calls={"bench_a": 30},
                                only=["bench_a", "bench_b"], case="bench_a", sample_seconds=0.2, max_call_seconds=5,
                                case_seconds=9, jobs=4, timeout=600)
        self.assertTrue(compiled.is_command(argv) and compiled.is_command(tuple(argv)))
        self.assertEqual(compiled.parse_command(argv), {
            "language": "cpp", "kind": "benchmark", "shell": compiled.toolkit("cpp").check_shell(SOURCES),
            "files": ["d/bench_a.cpp", "d/bench_b.cpp"], "report": "{report}",
            "options": {"calls": {"bench_a": 30}, "only": ["bench_a", "bench_b"], "case": "bench_a", "sample_seconds": 0.2,
                        "max_call_seconds": 5.0, "case_seconds": 9.0, "jobs": 4, "timeout": 600.0, "build_dir": None, "built": False}})
        plain = compiled.parse_command(compiled.command("cpp", "test", SOURCES, ["t.cpp"], "r.xml"))
        self.assertEqual(plain["options"], {"calls": None, "only": None, "case": None, "sample_seconds": None, "max_call_seconds": None,
                                            "case_seconds": None, "jobs": None, "timeout": None, "build_dir": None, "built": False})
        head = [compiled.MARKER, "run", "--language", "cpp", "--kind", "test", "--shell", json.dumps(SOURCES), "--report", "r"]
        # The reader takes what the writer writes and nothing else: what follows is a person's, or no word of the command.
        for more, said in ((["--build-dir", "/tmp/elsewhere"], "unrecognized arguments"), (["--build-dir", "../elsewhere"], "unrecognized arguments"),
                           (["--built"], "unrecognized arguments"), (["--timeout", "nan"], "invalid _number value"),
                           (["--timeout", "inf"], "invalid _number value"), (["--timeout", "-1"], "invalid _number value"),
                           (["--case-seconds", "0"], "invalid _number value"), (["--jobs", "0"], "invalid _count value"),
                           (["--only", "-x"], "expected one argument"), (["--only", "a b"], "a case is named by letters"),
                           (["--case", "a;b"], "a case is named by letters")):
            with self.subTest(more=more):
                self.assertFalse(compiled.is_command([*head, *more, "--", "t.cpp"]))
                with self.assertRaisesRegex(ValueError, said):
                    compiled.parse_command([*head, *more, "--", "t.cpp"])
        for words, said in (([*head[:8], "--report", "/etc/report.xml", "--", "t.cpp"], "a check's report is a word of the job's"),
                            ([*head[:8], "--report", "../r.xml", "--", "t.cpp"], "a check's report is a word of the job's"),
                            ([compiled.MARKER, "run", "--lang", "cpp", "--ki", "test", "--sh", json.dumps(SOURCES), "--rep", "r", "--", "t.cpp"], "required"),
                            ([*head, "--"], "one designed file at least"), (head, "one designed file at least")):
            with self.subTest(words=words[8:]):
                self.assertFalse(compiled.is_command(words))
                with self.assertRaisesRegex(ValueError, said):
                    compiled.parse_command(words)
        # No case named is no case run, and every word the writer writes the reader takes.
        nothing = compiled.command("cpp", "benchmark", SOURCES, ["b.cpp"], "{report}", only=[])
        self.assertEqual((nothing[nothing.index("--only") + 1], compiled.parse_command(nothing)["options"]["only"]), ("", []))
        for words, said in (
                (["python", "-m", "pytest", "tests"], "starts with nanolize-compiled"), ([], "starts with nanolize-compiled"),
                ("nanolize-compiled run", "a list of words"), ([compiled.MARKER, 3], "a list of words"),
                ([compiled.MARKER], "required"), ([compiled.MARKER, "available", "--language", "cpp"], "a check's command is `run`"),
                ([compiled.MARKER, "build", *head[2:8], "--", "t.cpp"], "a check's command is `run`"),
                ([*head[:8], "--", "t.cpp"], "--report"), ([*head, "--frobnicate", "--", "t.cpp"], "unrecognized arguments"),
                ([*head[:4], "--kind", "lint", *head[6:], "--", "t.cpp"], "invalid choice"),
                ([*head[:6], "--shell", "{", *head[8:], "--", "t.cpp"], "JSON"),
                ([*head[:6], "--shell", '{"kind": "make"}', *head[8:], "--", "t.cpp"], "kind is one of cmake, sources"),
                ([*head[:2], "--language", "python", *head[4:], "--", "t.py"], "no language with a compiled toolkit"),
                ([*head, "--calls", '{"bench_a": 0}', "--", "t.cpp"], "--calls must be an object of numbers by function"),
                ([*head, "--calls", "[3]", "--", "t.cpp"], "--calls must be an object of numbers by function"),
                ([*head, "--", "/abs/t.cpp"], "inside the tree"), ([*head, "--", "../t.cpp"], "inside the tree")):
            with self.subTest(words=words):
                self.assertFalse(compiled.is_command(words))
                with self.assertRaisesRegex(ValueError, said):
                    compiled.parse_command(words)

    def test_the_command_is_this_package_also_in_a_tree_that_holds_a_package_of_its_name(self):
        # Who starts the command in a tree, starts it in a directory a candidate wrote. ``python -m`` looks there first.
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory)
            (tree / "nanolize" / "compiled").mkdir(parents=True)
            (tree / "nanolize" / "__init__.py").write_text("")
            (tree / "nanolize" / "compiled" / "__init__.py").write_text("")
            (tree / "nanolize" / "compiled" / "__main__.py").write_text("print('the tree was run'); raise SystemExit(0)\n")
            words = [compiled.MARKER, "run", "--language", "cpp", "--kind", "test", "--shell", '{"kind": "nothing"}',
                     "--report", "r.xml", "--", "t.cpp"]
            argv = compiled.runnable(words)
            self.assertEqual(argv, [sys.executable, "-I", str(Path(compiled.__file__).with_name("__main__.py")), *words[1:]])
            self.assertEqual(compiled.runnable(words, python="/usr/bin/python3")[0], "/usr/bin/python3")
            with self.assertRaisesRegex(ValueError, "starts with nanolize-compiled"):
                compiled.runnable(words[1:])
            environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            ran = subprocess.run(argv, cwd=tree, env=environment, capture_output=True, text=True, timeout=120)
            self.assertEqual((ran.returncode, ran.stdout), (compiled.BUILD_FAILED, ""), ran.stderr)
            self.assertIn("kind is one of cmake, sources", ran.stderr)
            # What the rule is for: the same words asked of the module by its name run the tree's.
            planted = subprocess.run([sys.executable, "-m", "nanolize.compiled", *words[1:]], cwd=tree, env=environment,
                                     capture_output=True, text=True, timeout=120)
            self.assertEqual((planted.returncode, planted.stdout), (0, "the tree was run\n"))


class BuiltTests(unittest.TestCase):
    """The one call of a job for a check of designed files, with a toolkit that builds nothing."""

    def test_the_job_gets_the_programs_argv_from_the_tree_with_the_report_word_as_it_stands(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            program = tree / ".nanolize-compiled" / "cpp" / "bin" / "program"
            words = compiled.command("cpp", "benchmark", SOURCES, ["d/bench_a.cpp"], "{report}", calls={"bench_a": 30},
                                     only=["bench_a"], sample_seconds=0.2, max_call_seconds=5, timeout=300, jobs=2)
            result = {"status": "built", "program": str(program), "seconds": 1.5, "log_tail": "", "places": [],
                      "slowed": ["lib/a.c"], "knocked": [], "env": {"LD_LIBRARY_PATH": "x"}}
            kit, execute = _Kit(built=result, check_shell=compiled.toolkit("cpp").check_shell), object()
            with mock.patch.object(compiled, "toolkit", return_value=kit):
                compiled.mark(tree, "cpp", slow=["lib/a.c"])
                done = compiled.built(tree, words, execute=execute)
                self.assertEqual(done, {
                    "status": "built", "argv": [".nanolize-compiled/cpp/bin/program", "--report", "{report}", "--calls",
                                                '{"bench_a": 30}', "--only", "bench_a", "--sample-seconds", "0.2",
                                                "--max-call-seconds", "5.0"],
                    "env": {"LD_LIBRARY_PATH": "x"}, "seconds": 1.5, "places": [], "log_tail": "", "slowed": ["lib/a.c"], "knocked": []})
                self.assertFalse(any(str(tree) in word for word in done["argv"]))
                self.assertEqual((kit.asked["tree"], kit.asked["kind"], kit.asked["files"], kit.asked["slow"], kit.asked["knock"]),
                                 (tree, "benchmark", ["d/bench_a.cpp"], ["lib/a.c"], []))
                self.assertIs(kit.asked["execute"], execute)
                self.assertEqual((kit.asked["out"], kit.asked["jobs"]), (tree / ".nanolize-compiled" / "cpp", 2))
                self.assertTrue(0 < kit.asked["timeout"] <= 300)
                # The caller's directory, time and number of compiler calls stand before the command's.
                kit.built = {**result, "program": str(Path(directory).resolve() / "elsewhere" / "program")}
                done = compiled.built(tree, words, out=Path(directory) / "elsewhere", timeout=20, jobs=7)
                self.assertEqual(done["argv"][0], str(Path(directory).resolve() / "elsewhere" / "program"))
                self.assertEqual((kit.asked["out"], kit.asked["jobs"]), (Path(directory).absolute() / "elsewhere", 7))
                self.assertTrue(0 < kit.asked["timeout"] <= 20)
                # The check's environment is the build's: the toolkit finds its programs there and starts them with it.
                self.assertEqual((kit.environment, kit.asked["env"]), (None, None))
                given = {"PATH": "/opt/toolchain/bin:/usr/bin"}
                compiled.built(tree, words, env=given)
                self.assertEqual((kit.environment, kit.asked["env"]), (given, given))

    def test_a_build_that_fails_gives_places_and_no_argv_and_a_missing_toolchain_is_not_asked_to_build(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            words = compiled.command("cpp", "test", SOURCES, ["d/test_a.cpp"], "{junit_path}")
            places = [{"file": "d/test_a.cpp", "line": 3, "word": "no"}]
            check = compiled.toolkit("cpp").check_shell
            for result, status in (({"status": "failed", "program": None, "places": places, "log_tail": "the log"}, "failed"),
                                   ({"status": "timed_out", "program": None}, "timed_out"),
                                   ({"status": "built", "program": None}, "failed")):
                with self.subTest(result=result), mock.patch.object(compiled, "toolkit", return_value=_Kit(built=result, check_shell=check)):
                    done = compiled.built(tree, words)
                    self.assertEqual((done["status"], done["argv"], done["env"]), (status, None, {}))
                    self.assertEqual((done["places"], done["log_tail"]), (result.get("places", []), result.get("log_tail", "")))
            kit = _Kit(built=None, check_shell=check, found={"ok": False, "programs": {}, "missing": ["cc"]})
            with mock.patch.object(compiled, "toolkit", return_value=kit):
                done = compiled.built(tree, words)
            self.assertEqual((done["status"], done["argv"], done["missing"], hasattr(kit, "asked")), ("unavailable", None, ["cc"], False))
            with self.assertRaisesRegex(ValueError, "starts with nanolize-compiled"):
                compiled.built(tree, ["pytest", "tests"])


class MarkTests(unittest.TestCase):
    def test_a_tree_says_what_is_built_changed_for_each_language_and_stops_saying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            tree.mkdir()
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": []})
            path = compiled.mark(tree, "cpp", slow=["lib/b.c", "lib/a.c", "lib/a.c"])
            self.assertEqual(path, tree.parent / (".nanolize-marks-%d" % os.getuid()) / "tree.json")
            self.assertEqual(path, compiled.marks_path(tree))
            self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)  # the account's alone
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": ["lib/a.c", "lib/b.c"], "knock": []})
            other = next(name for name in compiled.names() if name != "cpp")
            compiled.mark(tree, other, knock=["x"])
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": ["lib/a.c", "lib/b.c"], "knock": []})
            self.assertEqual(compiled.marked(tree, other), {"slow": [], "knock": ["x"]})
            compiled.mark(tree, "cpp")
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": []})
            self.assertEqual(compiled.marked(tree, other), {"slow": [], "knock": ["x"]})
            with self.assertRaisesRegex(ValueError, "no language with a compiled toolkit"):
                compiled.mark(tree, "python", slow=["a.py"])
            # With the last mark the file beside the tree goes, and its directory where it holds no other tree's.
            compiled.mark(tree, other)
            self.assertEqual(sorted(item.name for item in tree.parent.iterdir()), ["tree"])

    def test_the_marks_are_no_file_of_the_tree_and_are_not_those_of_a_tree_that_stood_there_before(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            (tree / "lib").mkdir(parents=True)
            compiled.mark(tree, "cpp", slow=["lib/a.c"], knock=["lib/secret_leaf.c"])
            # What a case of the tree can open as a file of its tree: one word of the tree's own, which names no
            # file and is there for a tree that is marked and for one that is not (every build makes it).
            below = sorted(path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file())
            self.assertEqual(below, [".nanolize-compiled/units.json"])
            held = json.loads((tree / below[0]).read_text())
            self.assertEqual((sorted(held), held["schema_version"], len(held["tree"])), (["schema_version", "tree"], 2, 32))
            unmarked = Path(directory).resolve() / "unmarked"
            kit = _Kit(built={"status": "built", "program": "/bin/true"})
            with mock.patch.object(compiled, "toolkit", return_value=kit):
                compiled.run_designed(unmarked, "fake", "test", {}, ["t.x"], unmarked / "r.xml")
            self.assertEqual(sorted(json.loads((unmarked / ".nanolize-compiled" / "units.json").read_text())), ["schema_version", "tree"])
            # A copy of the tree at another place is not marked; nor is a tree that is made again where this one stood.
            copy = Path(directory).resolve() / "copy"
            shutil.copytree(tree, copy)
            self.assertEqual(compiled.marked(copy, "cpp"), {"slow": [], "knock": []})
            shutil.rmtree(tree)
            tree.mkdir()
            self.assertTrue(compiled.marks_path(tree).is_file())
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": []})
            compiled.mark(tree, "cpp", knock=["lib/b.c"])  # and its own marks take the place of the other tree's
            self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": ["lib/b.c"]})
            # A file of that name in the tree which holds no word (what a copy of another tree left) is made anew.
            (tree / ".nanolize-compiled" / "units.json").write_text("these are no marks {\n")
            compiled.mark(tree, "cpp", knock=["lib/c.c"])
            self.assertEqual(compiled.marked(tree, "cpp")["knock"], ["lib/c.c"])
            with self.assertRaisesRegex(ValueError, "no place beside it"):
                compiled.marks_path("/")

    def test_the_directory_of_a_trees_marks_is_open_to_its_account_alone(self):
        # Whatever the process lets others do with what it makes (its mask): nobody else reads which files of
        # a tree are built changed, or writes it.
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            tree.mkdir()
            mask = os.umask(0)
            try:
                kept = compiled.mark(tree, "cpp", slow=["lib/a.c"])
            finally:
                os.umask(mask)
            self.assertEqual(stat.S_IMODE(os.stat(Path(kept).parent).st_mode), 0o700)

    def test_a_directory_of_marks_that_is_not_this_accounts_is_neither_read_nor_written(self):
        # Several accounts may have trees in one directory (the temporary directory). What another account keeps
        # there, closed to this one, are no marks of this account's trees: a tree nobody marked is unmarked and is
        # built, and what the machine refuses is the machine's (an OSError), never a fault of the tree.
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            tree.mkdir()
            kit = _Kit(built={"status": "built", "program": "/bin/true"})
            # A directory without the account's number, closed: it is none this package reads at all.
            closed = tree.parent / ".nanolize-marks"
            closed.mkdir(mode=0o000)
            try:
                self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": []})
                compiled.mark(tree, "cpp", knock=["lib/a.c"])
                self.assertEqual(compiled.marked(tree, "cpp")["knock"], ["lib/a.c"])
                compiled.mark(tree, "cpp")
            finally:
                closed.chmod(0o700)
            # A directory with the name this account's would have, of another account: here its number is another's.
            other = os.getuid() + 1
            (tree.parent / (".nanolize-marks-%d" % other)).mkdir()
            (tree.parent / (".nanolize-marks-%d" % other) / "tree.json").write_text("these are another account's {")
            with mock.patch.object(compiled.os, "getuid", return_value=other):
                self.assertEqual(compiled.marked(tree, "cpp"), {"slow": [], "knock": []})
                with mock.patch.object(compiled, "toolkit", return_value=kit):
                    result = compiled.run_designed(tree, "fake", "test", {}, ["t.x"], tree / "r.xml")
                self.assertEqual((result["status"], kit.asked["knock"]), ("passed", []))
                with self.assertRaisesRegex(PermissionError, "is not this account's own"):
                    compiled.mark(tree, "cpp", knock=["lib/a.c"])
                compiled.mark(tree, "cpp")  # nothing to say and nothing to remove: no error
            self.assertEqual((tree.parent / (".nanolize-marks-%d" % other) / "tree.json").read_text(), "these are another account's {")

    def test_marks_that_cannot_be_read_stop_the_build_instead_of_passing_for_none(self):
        for text in ("{", "[]", '{"schema_version": 2, "languages": {}}', '{"schema_version": 1, "languages": {"cpp": {"slow": "a"}}}',
                     '{"schema_version": 2, "tree": "x", "languages": {"cpp": {"slow": "a"}}}',
                     '{"schema_version": 2, "tree": "x", "languages": {"cpp": {"slow": [1], "knock": []}}}'):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                tree = Path(directory).resolve() / "tree"
                tree.mkdir()
                compiled.marks_path(tree).parent.mkdir()
                compiled.marks_path(tree).write_text(text)
                with self.assertRaisesRegex(ValueError, "the marks of the tree"):
                    compiled.marked(tree, "cpp")
                kit = _Kit(built={"status": "built", "program": "/bin/true"})
                with mock.patch.object(compiled, "toolkit", return_value=kit), self.assertRaisesRegex(ValueError, "the marks of the tree"):
                    compiled.run_designed(tree, "cpp", "test", {}, [], tree / "r.xml")
                self.assertFalse(hasattr(kit, "asked"))


class RunTests(unittest.TestCase):
    """What the command does, with a toolkit whose program is a shell script."""

    def run_main(self, tree, kit, kind="benchmark", more=(), command="run"):
        argv = [command, "--language", "fake", "--kind", kind, "--shell", "{}",
                *(("--report", str(tree / "report")) if command == "run" else ()), *more, "--", "designed.x"]
        out, error, cwd = io.StringIO(), io.StringIO(), os.getcwd()
        os.chdir(tree)
        try:
            with mock.patch.object(compiled, "toolkit", return_value=kit), contextlib.redirect_stderr(error), \
                    contextlib.redirect_stdout(out):
                return compiled.main(argv), out.getvalue(), error.getvalue()
        finally:
            os.chdir(cwd)

    def test_the_exit_status_says_passed_failed_not_built_or_no_toolchain(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            passing = _script(tree / "passing", 'echo "$@" > "$2.argv"; echo printed; echo complained >&2; exit 0\n')
            failing = _script(tree / "failing", "exit 1\n")
            kit = _Kit(built={"status": "built", "program": str(passing)})
            self.assertEqual(self.run_main(tree, kit, more=("--calls", '{"bench_a": 3}', "--only", "bench_a,bench_b", "--case", "bench_a",
                                                           "--sample-seconds", "0.5", "--max-call-seconds", "2", "--jobs", "3")),
                             (compiled.PASSED, "printed\n", "complained\n"))
            self.assertEqual((tree / "report.argv").read_text().split(),
                             ["--report", str(tree / "report"), "--calls", '{"bench_a":', "3}", "--only", "bench_a,bench_b",
                              "--case", "bench_a", "--sample-seconds", "0.5", "--max-call-seconds", "2.0"])
            self.assertEqual((kit.asked["tree"], kit.asked["kind"], kit.asked["files"], kit.asked["jobs"]),
                             (tree, "benchmark", ["designed.x"], 3))
            self.assertEqual(kit.asked["out"], tree / ".nanolize-compiled" / "fake")
            self.assertEqual((kit.asked["slow"], kit.asked["knock"], kit.asked["execute"]), ([], [], None))
            self.assertEqual(self.run_main(tree, _Kit(built={"status": "built", "program": str(failing)})), (compiled.FAILED, "", ""))
            places = [{"file": "lib/a.c", "line": 3, "word": "expected ';' before 'return'"}, {"file": "a.o", "line": None, "word": "undefined reference to `f'"}]
            code, _, said = self.run_main(tree, _Kit(built={"status": "failed", "program": None, "places": places}))
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "lib/a.c:3: expected ';' before 'return'\na.o: undefined reference to `f'\n"))
            code, _, said = self.run_main(tree, _Kit(built={"status": "failed", "program": None, "places": []}))
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "nanolize.compiled: the build failed and the compiler named no place\n"))
            code, _, said = self.run_main(tree, _Kit(built={"status": "timed_out", "program": None, "places": []}))
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "nanolize.compiled: the build took longer than its time\n"))
            code, _, said = self.run_main(tree, _Kit(built={"status": "unavailable", "program": None, "missing": ["cmake"]}))
            self.assertEqual((code, said), (compiled.UNAVAILABLE, "nanolize.compiled: the toolchain of fake is not there: cmake\n"))
            missing = _Kit(built=None, found={"ok": False, "programs": {}, "missing": ["cc", "c++"]})
            code, _, said = self.run_main(tree, missing)
            self.assertEqual((code, said, hasattr(missing, "asked")),
                             (compiled.UNAVAILABLE, "nanolize.compiled: the toolchain of fake is not there: cc, c++\n", False))
            code, _, said = self.run_main(tree, kit, more=("--calls", '{"bench_a": "many"}'))
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "nanolize.compiled: --calls must be an object of numbers by function\n"))

    def test_build_alone_prints_the_toolkits_result_and_run_built_runs_what_was_built_and_builds_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            tree.mkdir()
            out = tree / ".nanolize-compiled" / "fake"
            program = _script(out / "bin" / "program", 'echo ran > "$2"\n') if (out / "bin").mkdir(parents=True) is None else None
            unasked = _Kit(built=None)
            code, _, said = self.run_main(tree, unasked, more=("--built",))
            self.assertEqual((code, said, hasattr(unasked, "asked")),
                             (compiled.BUILD_FAILED, "nanolize.compiled: nothing is built for these files: run without --built first\n", False))
            kit = _Kit(built={"status": "built", "program": str(program), "env": {}})
            code, printed, said = self.run_main(tree, kit, command="build", more=("--jobs", "2"))
            self.assertEqual((code, json.loads(printed), said), (compiled.PASSED, kit.built, ""))
            self.assertEqual((kit.asked["jobs"], kit.asked["out"]), (2, out))
            self.assertFalse((tree / "report").exists())
            # What was built is run without a build, also where the tree went to another place with it.
            self.assertEqual(self.run_main(tree, unasked, more=("--built",))[0], compiled.PASSED)
            self.assertEqual(((tree / "report").read_text(), hasattr(unasked, "asked")), ("ran\n", False))
            moved = Path(directory).resolve() / (tree.name + "-moved")
            try:
                os.rename(tree, moved)
                self.assertEqual(self.run_main(moved, unasked, more=("--built",))[0], compiled.PASSED)
                self.assertFalse(hasattr(unasked, "asked"))
            finally:
                os.rename(moved, tree)
            # The marks of another language change nothing. A tree whose own language is marked is run by the call
            # that builds it: nothing is written down of such a build (the build directory of a marked tree
            # says nothing of its marks), so run --built finds nothing built for it.
            compiled.mark(tree, "cpp", slow=["x"])
            self.assertEqual(self.run_main(tree, unasked, more=("--built",))[0], compiled.PASSED)
            records = sorted(path.name for path in (out / "programs").iterdir())
            with mock.patch.object(compiled, "marked", return_value={"slow": [], "knock": ["lib/a.c"]}):
                self.assertEqual(self.run_main(tree, unasked, more=("--built",))[0], compiled.BUILD_FAILED)
                # A marked build puts its program where the plain one stood.
                program.write_text(program.read_text() + "# the program of a marked build\n")
                self.assertEqual(self.run_main(tree, kit)[0], compiled.PASSED)  # built and run by one call
                self.assertEqual(self.run_main(tree, unasked, more=("--built",))[0], compiled.BUILD_FAILED)
            self.assertEqual(sorted(path.name for path in (out / "programs").iterdir()), records)
            # The marks are gone again and nothing was built since: the file there is the marked build's, not the one
            # that was built for the tree as it is, and is not run for it.
            code, _, said = self.run_main(tree, unasked, more=("--built",))
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "nanolize.compiled: nothing is built for these files: run without --built first\n"))
            code, _, said = self.run_main(tree, _Kit(built={"status": "failed", "program": None, "places": [
                {"file": "d.x", "line": 2, "word": "no"}]}), command="build")
            self.assertEqual((code, said), (compiled.BUILD_FAILED, "d.x:2: no\n"))

    def test_a_tree_that_is_marked_is_built_as_its_marks_say_and_the_build_directory_can_be_named(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            tree.mkdir()
            kit = _Kit(built={"status": "built", "program": str(_script(tree / "passing", "exit 0\n"))})
            with mock.patch.object(compiled, "toolkit", return_value=kit):
                compiled.mark(tree, "cpp", slow=["unit"], knock=["lib/a.c"])
                result = compiled.run_designed(tree, "cpp", "test", {}, ["t.x"], tree / "r.xml", build_dir=tree / "elsewhere", timeout=60)
            self.assertEqual((result["status"], result["exit_code"]), ("passed", compiled.PASSED))
            self.assertEqual((kit.asked["slow"], kit.asked["knock"], kit.asked["out"]), (["unit"], ["lib/a.c"], tree / "elsewhere"))
            self.assertTrue(0 < kit.asked["timeout"] <= 60)

    def test_a_build_that_fails_writes_no_report_and_runs_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            for status, said, code in (("failed", "build_failed", compiled.BUILD_FAILED), ("timed_out", "build_timed_out", compiled.BUILD_FAILED),
                                       ("unavailable", "unavailable", compiled.UNAVAILABLE)):
                for kind in compiled.KINDS:
                    with self.subTest(status=status, kind=kind), mock.patch.object(
                            compiled, "toolkit", return_value=_Kit(built={"status": status, "program": None})):
                        result = compiled.run_designed(tree, "fake", kind, {}, ["d.x"], tree / "report")
                        self.assertEqual((result["status"], result["exit_code"], result["run"]), (said, code, None))
                        self.assertFalse((tree / "report").exists())

    def test_every_program_goes_through_the_callers_execute_and_runs_with_what_the_build_named(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            program = _script(tree / "program", 'echo "$NEEDED $KEPT" > "$2"\n')
            kit = _Kit(built={"status": "built", "program": str(program), "env": {"NEEDED": "from the build"}})
            started = []

            def execute(argv, *, cwd, env, timeout):
                started.append((argv, cwd, timeout))
                return common.execute(argv, cwd=cwd, env=env, timeout=timeout)

            with mock.patch.object(compiled, "toolkit", return_value=kit):
                result = compiled.run_designed(tree, "fake", "test", {}, ["t.x"], tree / "said", execute=execute,
                                               env={"PATH": os.environ["PATH"], "KEPT": "the caller's"}, case_seconds=5)
            self.assertIs(kit.asked["execute"], execute)
            self.assertEqual(started, [([str(program), "--report", str(tree / "said"), "--case-seconds", "5"], str(tree), None)])
            self.assertEqual(((tree / "said").read_text(), result["status"]), ("from the build the caller's\n", "passed"))
            self.assertEqual(compiled.program_argv("p", "r", calls={"bench_b": 2, "bench_a": 1}, only=["bench_a", "bench_b"],
                                                   sample_seconds=0.2, max_call_seconds=5.0),
                             ["p", "--report", "r", "--calls", '{"bench_a": 1, "bench_b": 2}', "--only", "bench_a,bench_b",
                              "--sample-seconds", "0.2", "--max-call-seconds", "5.0"])
            self.assertEqual(compiled.program_argv("p", "r"), ["p", "--report", "r"])
            self.assertEqual(compiled.program_argv("p", "r", only=[]), ["p", "--report", "r", "--only", ""])

    @unittest.skipUnless(os.name == "posix", "a limit of processes is the shell's")
    def test_a_program_runs_in_the_tree_under_a_limit_of_processes_and_is_ended_with_what_it_started(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            limit = _script(tree / "limit", '{ ulimit -u 2>/dev/null || ulimit -p; pwd; } > "$2"\n')
            with mock.patch.object(compiled, "toolkit", return_value=_Kit(built={"status": "built", "program": str(limit)})):
                result = compiled.run_designed(tree, "fake", "test", {}, [], tree / "said")
            said = (tree / "said").read_text().split()
            self.assertEqual((result["status"], said[1]), ("passed", str(tree)))
            self.assertTrue(said[0].isdigit() and int(said[0]) <= common.PROCESS_LIMIT, said)
            # A program whose time is over is ended, and so is what it left running.
            slow = _script(tree / "slow", 'sleep 60 &\necho $! > "$2"\nsleep 60\n')
            started = time.monotonic()
            with mock.patch.object(compiled, "toolkit", return_value=_Kit(built={"status": "built", "program": str(slow)})):
                result = compiled.run_designed(tree, "fake", "test", {}, [], tree / "pid", timeout=1.5)
            self.assertEqual((result["status"], result["exit_code"]), ("timed_out", compiled.FAILED))
            self.assertLess(time.monotonic() - started, 30)
            left = int((tree / "pid").read_text())
            for _ in range(50):
                try:
                    os.kill(left, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail("what the program started is still running")


class FinishTests(unittest.TestCase):
    def test_a_scenarios_texts_are_recorded_as_the_python_runner_records_them(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            now = time.time()
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
            long_text = "x" * (scenario_runner.MAX_TEXT + 50)
            kept = {"start": "abc", "length": 99999, "sha256": "0" * 64}
            report = {"schema_version": 1, "loaded": True, "cases": [
                {"name": "scenario_a", "importing": False, "observed": {
                    "returned": "made " + str(tree) + "/out.bin at " + stamp, "stdout": "object at 0x7f3a5c0012b0 and at 0x10\n",
                    "stderr": long_text, "warnings": []}},
                {"name": "scenario_b", "importing": False, "observed": {
                    "raised": {"type": "exit", "message": "status 3 in " + str(tree)}, "stdout": kept, "stderr": "", "warnings": []}}]}
            path = tree / "report.json"
            path.write_text(json.dumps(report))
            self.assertTrue(compiled.finish(path, tree, (now - 1, now + 1)))
            first, second = (item["observed"] for item in json.loads(path.read_text())["cases"])
            self.assertEqual(first["returned"], "made <root>/out.bin at <now>")
            self.assertEqual(first["stdout"], "object at 0x... and at 0x10\n")
            self.assertEqual(first["stderr"], scenario_runner.bounded(long_text))
            self.assertEqual(second, {"raised": {"type": "exit", "message": "status 3 in <root>"}, "stdout": kept, "stderr": "", "warnings": []})
            # What it wrote is what the reader of a Python scenario's report takes.
            read = scenarios.read(path, "designed/scenario_x.cpp")
            self.assertEqual(read["case_status"], {"designed/scenario_x.cpp::scenario_a": "passed", "designed/scenario_x.cpp::scenario_b": "passed"})
            # A caller that ran the program itself reads the report through read, which finishes it first.
            path.write_text(json.dumps(report))
            again = compiled.read("scenario", path, file="designed/scenario_x.cpp", root=tree, window=(now - 1, now + 1))
            self.assertEqual(again["scenario"], read["scenario"])
            path.write_text(json.dumps(report))
            self.assertNotEqual(compiled.read("scenario", path, file="designed/scenario_x.cpp")["scenario"], read["scenario"])
            for text in ("{", "[]", '{"cases": 3}', '{"cases": [3]}'):
                with self.subTest(text=text):
                    path.write_text(text)
                    self.assertFalse(compiled.finish(path, tree, (now, now)))
                    self.assertEqual(path.read_text(), text)
            # What the program under test left in the report's place is not read as a report: a pipe nobody
            # writes, a link, a file beyond what a report may hold. Each is said at once.
            started = time.monotonic()
            path.unlink()
            os.mkfifo(path)
            self.assertFalse(compiled.finish(path, tree, (now, now)))
            path.unlink()
            (tree / "real.json").write_text(json.dumps(report))
            os.symlink(tree / "real.json", path)
            self.assertFalse(compiled.finish(path, tree, (now, now)))
            path.unlink()
            path.write_text(json.dumps({"cases": [], "more": "x" * compiled.MAX_REPORT_BYTES}))
            self.assertFalse(compiled.finish(path, tree, (now, now)))
            self.assertLess(time.monotonic() - started, 10)
            self.assertEqual(compiled.MAX_REPORT_BYTES, scenarios.MAX_REPORT_BYTES)

    def test_the_command_finishes_a_scenarios_report_and_leaves_a_benchmarks_as_the_program_wrote_it(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            text = json.dumps({"schema_version": 1, "loaded": True, "cases": [{"name": "scenario_a", "importing": False, "observed": {
                "returned": "ROOT/x", "stdout": "", "stderr": "", "warnings": []}}]})
            program = _script(tree / "program", "sed \"s|ROOT|$PWD|\" > \"$2\" <<'EOF'\n" + text + "\nEOF\n")
            with mock.patch.object(compiled, "toolkit", return_value=_Kit(built={"status": "built", "program": str(program)})):
                compiled.run_designed(tree, "fake", "scenario", {}, [], tree / "s.json")
                compiled.run_designed(tree, "fake", "benchmark", {}, [], tree / "b.json")
            self.assertEqual(json.loads((tree / "s.json").read_text())["cases"][0]["observed"]["returned"], "<root>/x")
            self.assertEqual(json.loads((tree / "b.json").read_text())["cases"][0]["observed"]["returned"], str(tree) + "/x")


class CommonTests(unittest.TestCase):
    def test_the_places_of_a_log_are_file_line_and_the_compilers_word_and_hold_no_path_of_the_machine(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve()
            (tree / "lib").mkdir()
            (tree / "lib" / "a.c").write_text("")
            runner = "/opt/verifier/assets/nanolize_runner.cpp"
            log = "\n".join((
                "In file included from lib/a.c:1:",
                "lib/a.c: In function 'a':",
                "lib/a.c:3:12: error: expected ';' before 'return'",
                "    3 |   int b = 2",
                "lib/a.c:3:12: error: expected ';' before 'return'",
                str(tree) + "/lib/a.c:9:1: fatal error: " + str(tree) + "/lib/missing.h: No such file or directory",
                "lib/a.c:4:3: warning: unused variable 'b' [-Wunused-variable]",
                "/usr/include/stdio.h:27:10: error: #include nested depth 200 exceeds maximum",
                runner + ":40:5: error: 'x' was not declared in this scope",
                "/usr/bin/ld: /tmp/ccAbCd.o: in function `main':",
                "bench.cpp:(.text+0x1f): undefined reference to `kernel(int)'",
                "/usr/bin/ld: lib/a.c:12: undefined reference to `helper'",
                "collect2: error: ld returned 1 exit status"))
            self.assertEqual(common.places(log, tree, {runner: "nanolize_runner.cpp"}), [
                {"file": "lib/a.c", "line": 3, "word": "expected ';' before 'return'"},
                {"file": "lib/a.c", "line": 9, "word": "lib/missing.h: No such file or directory"},
                {"file": "stdio.h", "line": 27, "word": "#include nested depth 200 exceeds maximum"},
                {"file": "nanolize_runner.cpp", "line": 40, "word": "'x' was not declared in this scope"},
                {"file": "bench.cpp", "line": None, "word": "undefined reference to `kernel(int)'"},
                {"file": "lib/a.c", "line": 12, "word": "undefined reference to `helper'"}])
            self.assertEqual([common.place_line(place) for place in common.places(log, tree)[:1]], ["lib/a.c:3: expected ';' before 'return'"])
            many = "\n".join("lib/a.c:%d:1: error: e%d" % (line, line) for line in range(1, 60))
            self.assertEqual(len(common.places(many, tree)), common.MAX_PLACES)
            long = common.places("lib/a.c:1:1: error: " + "w" * 900, tree)
            self.assertEqual(len(long[0]["word"]), common.MAX_WORD)
            self.assertEqual(common.places("all is well\n", tree), [])

    @unittest.skipUnless(os.name == "posix", "locks and limits are the system's")
    def test_one_build_of_a_directory_at_a_time_and_a_lower_limit_of_processes_stays(self):
        import threading
        with tempfile.TemporaryDirectory() as directory:
            order, inside, asked = [], threading.Event(), threading.Event()

            def hold(name, seconds):
                asked.set() if name == "second" else None
                with common.locked(Path(directory) / "out"):
                    order.append(name + " in")
                    inside.set()
                    time.sleep(seconds)
                    order.append(name + " out")

            first = threading.Thread(target=hold, args=("first", 0.5))
            first.start()
            self.assertTrue(inside.wait(60))  # the first holds the directory before the second asks for it
            second = threading.Thread(target=hold, args=("second", 0))
            second.start()
            self.assertTrue(asked.wait(60))
            first.join()
            second.join()
            self.assertEqual(order, ["first in", "first out", "second in", "second out"])
            # The limit is set where the caller's is higher or none: one that is lower stays what it was.
            script = ("import json, resource, sys\nfrom nanolize.compiled import common\n"
                      "soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)\n"
                      "resource.setrlimit(resource.RLIMIT_NPROC, (1000, hard))\n"
                      "ran = common.execute([sys.executable, '-c', 'import resource; print(resource.getrlimit(resource.RLIMIT_NPROC)[0])'])\n"
                      "print(ran['stdout'].strip())\n")
            ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                                 env={**os.environ, "PYTHONPATH": str(Path(compiled.__file__).resolve().parents[2])})
            self.assertEqual(ran.stdout.strip(), "1000", ran.stderr)

    @unittest.skipUnless(os.path.isdir("/proc/self"), "needs the system's table of processes")
    def test_what_a_program_started_in_a_group_of_its_own_ends_with_the_program(self):
        with tempfile.TemporaryDirectory() as directory:
            left = Path(directory) / "left"
            # A program that starts a process in a process group of its own, as a build tool starts a compiler.
            program = ("import os, subprocess, sys, time\n"
                       "child = subprocess.Popen(['sleep', '120'], preexec_fn=os.setpgrp)\n"
                       "open(sys.argv[1], 'w').write(str(child.pid))\ntime.sleep(120)\n")
            ran = common.execute([sys.executable, "-c", program, str(left)], timeout=2)
            self.assertEqual(ran["status"], "timed_out")
            with self.assertRaises(ProcessLookupError):
                for _ in range(50):
                    os.kill(int(left.read_text()), 0)
                    time.sleep(0.1)
            # And where the program ended by itself and left it running.
            program = program.replace("time.sleep(120)\n", "")
            ran = common.execute([sys.executable, "-c", program, str(left)], timeout=60)
            self.assertEqual(ran["status"], "passed")
            with self.assertRaises(ProcessLookupError):
                for _ in range(50):
                    os.kill(int(left.read_text()), 0)
                    time.sleep(0.1)

    def test_a_path_from_the_tree_stays_inside_it(self):
        self.assertEqual([common.relative(path) for path in ("lib/a.c", "./lib//a.c", "lib\\a.c", ".")], ["lib/a.c", "lib/a.c", "lib/a.c", "."])
        for path in ("/lib/a.c", "../a.c", "lib/../../a.c", "", None, "C:\\a.c", "a\x00b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                common.relative(path)

    def test_a_program_that_cannot_be_started_and_one_that_writes_much_are_both_a_result(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(common, "limited", side_effect=lambda argv: list(argv)):
                missing = common.execute([str(Path(directory) / "none")])
            self.assertEqual((missing["status"], missing["exit_code"], missing["stdout"]), ("execution_failed", None, ""))
            self.assertIn("No such file", missing["stderr"])
            if os.name == "posix":
                loud = _script(Path(directory) / "loud", "head -c 1000000 /dev/zero | tr '\\0' 'a'; echo; echo the end; echo aside >&2; exit 7\n")
                ran = common.execute([str(loud)], cwd=directory)
                self.assertEqual((ran["status"], ran["exit_code"], ran["stderr"]), ("failed", 7, "aside\n"))
                self.assertLessEqual(len(ran["stdout"]), 2 * common.MAX_OUTPUT + 16)
                self.assertTrue(ran["stdout"].startswith("aaaa") and ran["stdout"].endswith("the end\n"))
                self.assertEqual(common.said(ran)[:6], "aside\n")
                self.assertEqual(set(ran), {"status", "exit_code", "stdout", "stderr", "seconds"})
                quick = common.execute(["/bin/sh", "-c", "exit 0"], env={"PATH": "/usr/bin:/bin"}, timeout=30)
                self.assertEqual((quick["status"], quick["exit_code"]), ("passed", 0))
                slow = common.execute(["/bin/sh", "-c", "sleep 30"], timeout=0.5)
                self.assertEqual((slow["status"], slow["exit_code"]), ("timed_out", None))
        self.assertEqual(common.tellable("  no such thing below /work/tree/lib\x1b[0m and /work/tree \n", "/work/tree"),
                         "no such thing below lib [0m and .")
        self.assertEqual(len(common.tellable("w" * 900)), common.MAX_WORD)
        self.assertEqual(common.tail("x" * 100 + "\nsecond\nthe last line", 24), "second\nthe last line")
        self.assertEqual(common.tail("short", 24), "short")
        self.assertEqual(common.digest("a", ["b"]), common.digest("a", ["b"]))
        self.assertNotEqual(common.digest("a", ["b"]), common.digest("a", ["c"]))


if __name__ == "__main__":
    unittest.main()
