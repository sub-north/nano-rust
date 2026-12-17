# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of a leaf of a compiled language (leaf_test_validity): which files it reaches, the checks it
is applied to and the ones that keep the pair they had, the one export that is kept for a language, and what a
build that gives no program says.

No compiler is needed: the toolkit's build is a stand-in that reads the tree's marks (nanolize.compiled.mark,
the real one) and gives a small Python program for the designed file, which fails the cases that use a file
the marks name. A "designed file" here is a list of lines the stand-in reads:

    case <name> <the source file it enters, or ->      a case; it fails when that file is knocked out
    once <name> <file>                                  the same, but only the first time it runs knocked
    vanishes <name> <file>                              a case that is not in the report when that file is knocked out
    unbuildable <file> [failed|timed_out|unavailable]   with that file knocked out the build gives no program
    needs <path>                                        the build fails where the tree does not hold the path
    ignores <file>                                      the build does not compile that file: it is never knocked out
    spurious <name>                                     a case that fails in every run of a marked tree, whatever was knocked out
    free <name> <path>                                  a case that enters no leaf: it fails where the path is there
    holds <name> <path> <word>                          a case that enters no leaf: it fails unless the file holds the word
    leaves <path>                                       a knocked run leaves that file (and the directory it lies in)
    rewrites <path> <word>                              a knocked run writes the word in the place of what the file held
    touches <path>                                      a knocked run writes the file again with what it holds
    removes <path>                                      a knocked run removes the file
    writes <path>                                       a knocked run writes that file into the tree

The real toolkits on real toy projects are in test_compiled_knockout_real.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import compiled, languages
from nanolize import leaf_test_validity as validity
from nanolize import verification as core
from nanolize.capabilities import plan_capabilities

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 300, "strict": False, "max_workers": 2}
SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}
ADD, MUL = "tests/nanolize_contracts/add/test_add.cpp", "tests/nanolize_contracts/mul/test_mul.cpp"
# The pair of a compiled leaf that has files to knock out with a check the verifier does not build (the project's
# own): no knockout reaches it. MAINS: the same pair in a job without a build shell, in main's word.
NO_KNOCKOUT = {"outcome": "not_assessable", "reason": "check_not_built_by_verifier"}
MAINS = {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}
API = "tests/nanolize_contracts/api/test_api.cpp"
BOUNDED = "Valid checks are bounded evidence, never proof of semantic equivalence."
PYTHONS = "Knockouts replace function bodies of Python files owned by one selected leaf; shared files and other languages are not assessed."

PROGRAM = r'''import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

words = sys.argv[1:]
report, knocked, state = words[words.index("--report") + 1], words[words.index("--knocked") + 1], words[words.index("--state") + 1]
knocked = [name for name in knocked.split(",") if name]
marked = bool(words[words.index("--marked") + 1])
failed, cases = False, []
for file in words[words.index("--") + 1:]:
    for line in Path(file).read_text().splitlines():
        parts = line.split()
        if parts[:1] == ["writes"] and knocked:
            Path(parts[1]).write_text("int left;\n")
        if parts[:1] == ["leaves"] and knocked:
            Path(parts[1]).parent.mkdir(parents=True, exist_ok=True)
            Path(parts[1]).write_text("left\n")
        if parts[:1] == ["rewrites"] and knocked:
            Path(parts[1]).write_text(parts[2] + "\n")
        if parts[:1] == ["touches"] and knocked:
            Path(parts[1]).write_bytes(Path(parts[1]).read_bytes())
        if parts[:1] == ["removes"] and knocked:
            Path(parts[1]).unlink()
        if parts[:1] not in (["case"], ["once"], ["vanishes"], ["spurious"], ["free"], ["holds"]):
            continue
        dead = (marked if parts[0] == "spurious" else Path(parts[2]).exists() if parts[0] == "free"
                else not (Path(parts[2]).is_file() and parts[3] in Path(parts[2]).read_text()) if parts[0] == "holds"
                else parts[2] in knocked)
        if dead and parts[0] == "vanishes":
            failed = True  # the program ended before it reached the case
            continue
        if dead and parts[0] == "once":
            seen = Path(state, parts[1] + ".seen")
            dead = not seen.exists()
            seen.parent.mkdir(exist_ok=True)
            seen.write_text("")
        failed = failed or dead
        cases.append("<testcase classname=%s name=%s>%s</testcase>" % (
            quoteattr(file), quoteattr(parts[1]), '<failure type="exit" message="entered knocked-out code"/>' if dead else ""))
Path(report).write_text("<testsuite>" + "".join(cases) + "</testsuite>")
sys.exit(1 if failed else 0)
'''


RUNNER = "tests/program.py"  # the program, a file of the commit: a check sees its tree and nothing beside it


class Toolkit:
    """What stands in for the build of a compiled check, and the record of every build that was asked."""

    def __init__(self):
        self.builds = []

    def built(self, tree, argv, **options):
        parsed = compiled.parse_command(argv)
        marks = named = compiled.marked(tree, parsed["language"])["knock"]
        self.builds.append((Path(tree).name, parsed["files"][0], tuple(marks)))
        lines = [line.split() for file in parsed["files"] for line in (Path(tree) / file).read_text().splitlines()]
        ignored = {parts[1] for parts in lines if parts[:1] == ["ignores"]}
        marks = [name for name in marks if name not in ignored]  # what the build really compiles knocked out
        gave = {"env": {}, "seconds": 0.01, "places": [], "log_tail": "", "slowed": [], "knocked": list(marks)}
        for file in parsed["files"]:
            for line in (Path(tree) / file).read_text().splitlines():
                parts = line.split()
                if parts[:1] == ["unbuildable"] and parts[1] in marks:
                    how = parts[2] if len(parts) > 2 else "failed"
                    return {**gave, "status": how, "argv": None,
                            "places": [{"file": parts[1], "line": 3, "word": "expected a function body"}] if how == "failed" else [],
                            **({"missing": ["cc"]} if how == "unavailable" else {})}
                if parts[:1] == ["needs"] and not (Path(tree) / parts[1]).exists():
                    return {**gave, "status": "failed", "argv": None,
                            "places": [{"file": file, "line": 1, "word": parts[1] + ": No such file or directory"}]}
        return {**gave, "status": "built",
                # (What a case has to remember from one run to the next is kept in the verifier's directory of the tree.)
                "argv": [sys.executable, "-B", RUNNER, "--report", parsed["report"], "--knocked", ",".join(marks),
                         "--marked", "yes" if named else "", "--state", compiled.RUNTIME, "--", *parsed["files"]]}

    def exports(self, root):
        """The builds that were asked in an export (not in the checkout ``root``), in their order."""
        return [item for item in self.builds if item[0] != Path(root).name]


class Project(unittest.TestCase):
    """A project of two capabilities in C, each a source file of its own, and a designed test file for each.
    Nothing of it is compiled."""

    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = base / "project"
        self.files = {
            "lib/add.c": "int add(int a, int b) { return a + b; }\n",
            "lib/mul.c": "int mul(int a, int b) { return a * b; }\n",
            ADD: "case test_adds lib/add.c\ncase test_adds_again lib/add.c\ncase test_only_reads -\n",
            MUL: "case test_multiplies lib/mul.c\n",
            RUNNER: PROGRAM,
        }
        self.capabilities = [
            {"id": "app", "label": "App", "parent": None, "required": True},
            {"id": "add", "label": "Add", "parent": "app", "required": True, "paths": ["lib/add.c"]},
            {"id": "mul", "label": "Mul", "parent": "app", "paths": ["lib/mul.c"]},
        ]
        self.checks = [self.designed("contract-add", "add", ADD), self.designed("contract-mul", "mul", MUL)]
        self.shells = {"cpp": SHELL}
        self.toolkit = Toolkit()
        self.enterContext(patch.object(compiled, "built", self.toolkit.built))

    @staticmethod
    def designed(name, leaf, file, **more):
        return {"name": name, "capabilities": [leaf], "inputs": [file],
                "argv": compiled.command("cpp", "test", SHELL, [file], "{junit_path}"), **more}

    @staticmethod
    def reads(name, leaf, file, **more):
        """A check of the project's own: a Python command that reads a file of the tree and says how long it is."""
        return {"name": name, "capabilities": [leaf], "argv": [
            sys.executable, "-B", "-c", "import pathlib; print(len(pathlib.Path(%r).read_text()))" % file], **more}

    def with_python(self):
        """A capability in Python beside the two, with a check that shows what it gives."""
        self.files["tool.py"] = "def run():\n    return 1\n"
        self.capabilities.append({"id": "tool", "label": "Tool", "parent": "app", "paths": ["tool.py"]})
        self.checks.append({"name": "tool-runs", "capabilities": ["tool"], "env": {"PYTHONPATH": "."}, "compare": "output",
                            "argv": [sys.executable, "-B", "-c", "import tool; print(tool.run())"]})

    def commit(self):
        for name, text in self.files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def plan(self):
        manifest = {"schema_version": 1, "name": "Fixture", "goal": "Knock compiled leaves out",
                    "capabilities": self.capabilities, "checks": self.checks}
        return plan_capabilities(self.root, {**manifest, **({"build_shells": self.shells} if self.shells else {})}, excluded=[])

    def baseline(self, _prepared=None, **policy):
        if not (self.root / ".git").exists():
            self.commit()
        return scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True, _prepared=_prepared,
                                                  check_validation={**POLICY, "knockout_scope": "declared", **policy})

    @staticmethod
    def pairs(baseline):
        """{designed check: its pair with the leaf it is named after}."""
        return {name: row[name.split("-")[1]] for name, row in baseline["validity"]["matrix"].items()}

    def kept(self):
        """Every kept export a capture makes from here on, in the order they are made (a list that fills)."""
        made, kept = [], validity._Kept

        class Counted(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

        self.enterContext(patch.object(validity, "_Kept", Counted))
        return made


class SourcesTests(Project):
    def test_a_compiled_leaf_is_knocked_out_in_the_files_its_toolkit_can_build_changed(self):
        self.files.update({"lib/gen.py": "print('table')\n", "include/api.h": "int api(void);\n", "web/app.ts": "export const a = 1;\n",
                           # (so much C that the script beside it is less than a tenth of the leaf)
                           "lib/add.c": "".join("int add%d(int a, int b) { return a + b + %d; }\n" % (n, n) for n in range(40))})
        self.files["lib/toy.h"] = "int add0(int a, int b);\n"
        self.capabilities[1]["paths"] = ["lib/add.c", "lib/gen.py", "lib/toy.h"]
        self.capabilities += [{"id": "api", "label": "Api", "parent": "app", "paths": ["include/api.h"]},
                              {"id": "web", "label": "Web", "parent": "app", "paths": ["web/app.ts"]}]
        self.commit()
        plan = self.plan()  # the manifest names the shell: the leaf with the script is C's
        shell = compiled.shells(self.shells)["cpp"]
        served = validity.compiled_sources(plan, self.root)
        # A header is no file a build compiles alone: the leaf of headers has no knockout, and a header is none of
        # the files of a leaf that has one. The Python script of the C leaf is not the toolkit's, and since the
        # leaf is C's, not the Python knockout's either.
        self.assertEqual(served, {"add": {"language": "cpp", "shell": shell, "files": ["lib/add.c"]},
                                  "mul": {"language": "cpp", "shell": shell, "files": ["lib/mul.c"]}})
        sources = validity.knockout_sources(plan, self.root, node=True, compiled=True)
        self.assertEqual({leaf: list(files) for leaf, files in sources.items()},
                         {"add": ["lib/add.c"], "api": [], "mul": ["lib/mul.c"], "web": ["web/app.ts"]})
        self.assertEqual({leaf: files.compiled for leaf, files in sources.items()},
                         {"add": served["add"], "api": None, "mul": served["mul"], "web": None})
        # Whoever does not ask for them gets the lists without them: what slows a leaf, what designs its tests.
        for asked, modules in ((validity.knockout_sources(plan, self.root), []),
                               (validity.knockout_sources(plan, self.root, node=True), ["web/app.ts"])):
            self.assertEqual({leaf: (list(files), files.compiled) for leaf, files in asked.items()},
                             {"add": ([], None), "api": ([], None), "mul": ([], None), "web": (modules, None)})
        # And the list every other check is knocked out with is that one.
        plain = validity._without_compiled(sources["add"])
        self.assertEqual((list(plain), plain.compiled), ([], None))
        self.assertIs(validity._without_compiled(sources["api"]), sources["api"])

    def test_without_a_build_shell_or_a_file_the_shell_compiles_nothing_is_knocked_out_that_way(self):
        self.commit()
        self.shells = {}
        self.assertEqual(validity.compiled_sources(self.plan(), self.root), {})
        self.shells = {"cpp": {**SHELL, "sources": ["lib/mul.c"]}}  # the shell does not compile add.c
        served = validity.compiled_sources(self.plan(), self.root)
        self.assertEqual({leaf: entry["files"] for leaf, entry in served.items()}, {"add": [], "mul": ["lib/mul.c"]})

    def test_a_leaf_whose_source_files_the_toolkit_names_no_unit_of_is_said_with_those_files(self):
        # Source the leaf owns and no knockout reaches is not "nothing to knock out": the leaf is there with the
        # files a build compiles by themselves (no header, no file of another language). A leaf of headers alone
        # has no such file and is not there at all.
        self.files.update({"lib/toy.h": "int add(int a, int b);\n", "lib/notes.rb": "def note = 1\n", "tools/far.c": "int far(void) { return 2; }\n",
                           "include/api.h": "static inline int api(void) { return 1; }\n"})
        self.capabilities[1]["paths"] = ["lib/add.c", "lib/toy.h", "lib/notes.rb", "tools/far.c"]
        self.capabilities.append({"id": "api", "label": "Api", "parent": "app", "paths": ["include/api.h"]})
        self.commit()
        self.shells = {"cpp": {**SHELL, "sources": ["lib/mul.c"]}}  # the shell compiles neither add.c nor far.c
        shell = compiled.shells(self.shells)["cpp"]
        plan = self.plan()
        self.assertEqual(validity.compiled_sources(plan, self.root), {
            "add": {"language": "cpp", "shell": shell, "files": [], "missing": ["lib/add.c", "tools/far.c"]},
            "mul": {"language": "cpp", "shell": shell, "files": ["lib/mul.c"]}})
        sources = validity.knockout_sources(plan, self.root, node=True, compiled=True)
        self.assertEqual((list(sources["add"]), sources["add"].compiled["missing"], sources["api"].compiled),
                         ([], ["lib/add.c", "tools/far.c"], None))
        # Where the toolkit names one of them, the leaf is knocked out in that one and nothing is said to be missing.
        self.shells = {"cpp": {**SHELL, "sources": ["lib/*.c"]}}
        self.assertEqual(validity.compiled_sources(self.plan(), self.root)["add"],
                         {"language": "cpp", "shell": compiled.shells(self.shells)["cpp"], "files": ["lib/add.c"]})

    def test_a_tree_the_toolkit_cannot_say_a_leaf_s_units_of_is_said_for_that_leaf_and_stops_nothing(self):
        self.commit()
        from nanolize.compiled import cpp
        real = cpp.units

        def units(tree, shell, files, **more):
            if "lib/add.c" in files:
                raise ValueError("a path the toolkit does not take")
            return real(tree, shell, files, **more)

        with patch.object(cpp, "units", units):
            served = validity.compiled_sources(self.plan(), self.root)
            sources = validity.knockout_sources(self.plan(), self.root, node=True, compiled=True)
        shell = compiled.shells(self.shells)["cpp"]
        self.assertEqual(served, {"add": {"language": "cpp", "shell": shell, "files": [],
                                          "error": "ValueError: a path the toolkit does not take"},
                                  "mul": {"language": "cpp", "shell": shell, "files": ["lib/mul.c"]}})
        # The leaf's list holds no file for it, and says that this is no leaf without one.
        self.assertEqual((list(sources["add"]), sources["add"].compiled, list(validity._without_compiled(sources["add"]))),
                         ([], served["add"], []))

    def test_a_toolkit_is_asked_of_the_leaf_s_files_of_its_own_language_alone(self):
        self.files.update({"lib/helper.js": "export function help() { return 1; }\n", "lib/notes.rb": "def note = 1\n"})
        self.capabilities[1]["paths"] = ["lib/add.c", "lib/helper.js", "lib/notes.rb"]
        self.commit()
        from nanolize.compiled import cpp
        asked, real = [], cpp.units

        def units(tree, shell, files, **more):
            asked.append(list(files))
            return {**real(tree, shell, files, **more), "knock": list(files)}  # a toolkit that takes what it is given

        with patch.object(cpp, "units", units):
            served = validity.compiled_sources(self.plan(), self.root)
        self.assertEqual((asked, served["add"]["files"]), ([["lib/add.c"], ["lib/mul.c"]], ["lib/add.c"]))

    def test_a_plan_without_compiled_leaves_asks_nothing_of_the_toolkit(self):
        nodes = [{"id": "tool", "parent": None, "files": ["tool.py"]}, {"id": "web", "parent": None, "files": ["web/app.ts"]}]
        plan = {"capabilities": nodes, "selection": {"kept": ["tool", "web"]}, "manifest": {"build_shells": self.shells}}
        with patch.object(compiled, "toolkit", side_effect=AssertionError("asked")), \
                patch.object(compiled, "shell_of", side_effect=AssertionError("asked")):
            self.assertEqual(validity.compiled_sources(plan, self.root), {})
            self.assertEqual({leaf: files.compiled for leaf, files in
                              validity.knockout_sources(plan, self.root, node=True, compiled=True).items()},
                             {"tool": None, "web": None})

    def test_a_check_is_the_toolkit_s_where_the_toolkit_takes_its_command(self):
        # One reader: what builds and runs a command is what says whose check it is. A command the toolkit
        # refuses is no check of it (it cannot pass on the original either), whatever language its words name.
        test = compiled.command("cpp", "test", SHELL, [ADD], "{junit_path}")
        scenario = compiled.command("cpp", "scenario", SHELL, ["s/scenario_a.cpp"], "{scenario_report}")
        self.assertEqual((validity.compiled_language(test), validity.compiled_language(scenario)), ("cpp", "cpp"))
        self.assertEqual(validity.compiled_language(tuple(test)), "cpp")
        short = [word if word != "--language" else "--lang" for word in test]          # an option cut short
        twice = [*test[:2], "--language", "go", *test[2:]]                             # an option given twice
        moved = [compiled.MARKER, "run", "--", "--language", "cpp"]                    # the words after the files
        for other in (short, twice, moved, test[1:], [sys.executable, "-m", "pytest", "--language", "cpp"],
                      ["go", "test", "-json", "./..."], [compiled.MARKER, "run", "--language"], [], None):
            said = validity.compiled_language(other)
            try:
                taken = compiled.parse_command(list(other))["language"] if other and other[0] == compiled.MARKER else None
            except ValueError:
                taken = None
            self.assertEqual(said, taken, other)   # never another answer than the toolkit's own
        self.assertIsNone(validity.compiled_language(moved))
        with patch.object(compiled, "parse_command", return_value={"language": "rust"}) as asked:
            self.assertEqual(validity.compiled_language(test), "rust")
        asked.assert_called_once_with(test)

    def test_every_compiled_language_says_what_its_knockout_leaves(self):
        self.assertEqual(sorted(validity.COMPILED_UNITS), sorted(
            name for name in languages.LANGUAGES if languages.generator(name, "test") == "compiled"))


class ExportTests(Project):
    def test_an_export_parses_only_python_files_as_python(self):
        self.files.update({"tool.py": "def run():\n    return 1\n", "web/app.ts": "export const a: number = 1;\n",
                           "pkg/x.go": "package pkg\n\nfunc X() int { return 1 }\n", "src/lib.rs": "pub fn x() -> i32 { 1 }\n"})
        self.commit()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        given = []

        def rewrite(tree, modules):
            given.append(sorted(modules))

        files = ["lib/add.c", "pkg/x.go", "src/lib.rs", "tool.py", "web/app.ts"]
        tree = self.root.parent / "export"
        self.assertIsNone(validity.export(self.root, commit, None, tree, time.monotonic() + 60, rewrite=rewrite, files=files))
        # Before, every file that is no ES module was parsed as Python, and a C, Go or Rust file among them was a
        # syntax error that left no export at all.
        self.assertEqual(given, [["tool.py"]])
        self.assertEqual((tree / "lib/add.c").read_text(), self.files["lib/add.c"])

    def test_a_file_of_a_compiled_language_is_never_read_as_an_es_module(self):
        # What rewrites a knocked export is given the Python files parsed and reads the ES modules' text: a C
        # file in the list is neither, and nothing is replaced in it.
        self.commit()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        read = []

        def knock_out(tree, names, *rest):
            read.append(list(names))
            return 0

        with patch.object(validity.es_knockout, "knock_out", knock_out):
            found = validity._tree_runs(self.root, commit, None, self.root.parent / "knocked", validity._Knocked(["lib/add.c"]),
                                        ["c"], {"c": {"timeout": 5}}, {"c": {}}, {"c": {}}, time.monotonic() + 60)
        self.assertEqual((read, found), ([[]], {"c": {"outcome": "not_assessable", "reason": "no_function_bodies"}}))


class KnockoutTests(Project):
    def test_a_designed_check_is_killed_by_its_own_leaf_and_survives_another_one_s(self):
        self.with_python()
        baseline = self.baseline(knockout_scope="all")
        matrix = baseline["validity"]["matrix"]
        cases = [ADD + "::test_adds", ADD + "::test_adds_again"]  # the case that enters nothing of the leaf still passes
        self.assertEqual(matrix["contract-add"]["add"], {"outcome": "killed", "kill_kind": "behavior", "failed_cases": cases})
        self.assertEqual(matrix["contract-add"]["mul"], {"outcome": "survived"})
        self.assertEqual(matrix["contract-mul"], {
            "add": {"outcome": "survived"}, "tool": {"outcome": "survived"},
            "mul": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [MUL + "::test_multiplies"]}})
        # The Python leaf beside them is knocked out as it always was, and its check is a valid test of it.
        self.assertEqual(matrix["tool-runs"]["tool"]["kill_kind"], "behavior")
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"],
                         {"add": ["contract-add"], "mul": ["contract-mul"], "tool": ["tool-runs"]})
        self.assertEqual(baseline["leaf_coverage"]["missing"], [])
        self.assertNotIn("selected_leaf_knockout_not_assessable", {item["code"] for item in baseline["leaf_coverage"]["warnings"]})

    def test_the_pairs_of_a_language_run_one_after_another_in_one_export_that_is_kept(self):
        self.baseline(knockout_scope="all")
        ran = self.toolkit.exports(self.root)
        # One export for the language: its control, then leaf after leaf the declared pairs, each kill once more
        # with the same marks, then the pairs nobody declared. No export of its own for any of them.
        self.assertEqual(ran, [
            ("kept-cpp", ADD, ()), ("kept-cpp", MUL, ()),
            ("kept-cpp", ADD, ("lib/add.c",)), ("kept-cpp", ADD, ("lib/add.c",)),
            ("kept-cpp", MUL, ("lib/mul.c",)), ("kept-cpp", MUL, ("lib/mul.c",)),
            ("kept-cpp", MUL, ("lib/add.c",)), ("kept-cpp", ADD, ("lib/mul.c",))])

    def test_a_kept_export_never_starts_with_marks_or_builds_it_did_not_make(self):
        # What an export is lent may carry a verifier's directory of another tree (a tree that was copied whole
        # does): marks that name files to knock out, a marks file that cannot be read, a build directory. The
        # kept export is built by its own marks alone: its control runs unmarked, and nothing of the other
        # tree's directory is left in it.
        made, seen = validity.export, []

        def lent(root, commit, snapshot, tree, *rest, **options):
            reason = made(root, commit, snapshot, tree, *rest, **options)
            runtime = Path(tree) / compiled.RUNTIME
            (runtime / "cpp").mkdir(parents=True)
            (runtime / "cpp/program-of-another-tree").write_text("stale\n")
            (runtime / compiled.UNITS).write_text("these are no marks {\n")
            return reason

        real = self.toolkit.built

        def built(tree, argv, **options):
            seen.append(sorted(item.name for item in (Path(tree) / compiled.RUNTIME).iterdir())
                        if Path(tree).name == "kept-cpp" else None)
            return real(tree, argv, **options)

        with patch.object(validity, "export", lent), patch.object(compiled, "built", built):
            baseline = self.baseline()
        self.assertEqual(self.toolkit.exports(self.root), [
            ("kept-cpp", ADD, ()), ("kept-cpp", MUL, ()),
            ("kept-cpp", ADD, ("lib/add.c",)), ("kept-cpp", ADD, ("lib/add.c",)),
            ("kept-cpp", MUL, ("lib/mul.c",)), ("kept-cpp", MUL, ("lib/mul.c",))])
        self.assertEqual({name: row[name.split("-")[1]]["kill_kind"] for name, row in baseline["validity"]["matrix"].items()},
                         {"contract-add": "behavior", "contract-mul": "behavior"})
        self.assertEqual([found for found in seen if found is not None], [[compiled.UNITS]] * 6)  # its own marks, nothing else

    def test_a_job_s_scope_knocks_each_designed_check_out_against_its_own_leaf_alone(self):
        made, kept = [], validity._Kept

        class Counted(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

        with patch.object(validity, "_Kept", Counted):
            baseline = self.baseline()
        self.assertEqual({name: sorted(row) for name, row in baseline["validity"]["matrix"].items()},
                         {"contract-add": ["add"], "contract-mul": ["mul"]})
        self.assertEqual(self.toolkit.exports(self.root), [
            ("kept-cpp", ADD, ()), ("kept-cpp", MUL, ()),
            ("kept-cpp", ADD, ("lib/add.c",)), ("kept-cpp", ADD, ("lib/add.c",)),
            ("kept-cpp", MUL, ("lib/mul.c",)), ("kept-cpp", MUL, ("lib/mul.c",))])
        self.assertEqual([(item.language, item.names, item.exports) for item in made],
                         [("cpp", ["contract-add", "contract-mul"], 1)])
        self.assertFalse(made[0].tree.exists())  # and it goes with the matrix

    def test_a_check_of_the_project_s_own_keeps_the_pair_it_has_without_the_toolkit(self):
        # No Python in the selection: the leaf has nothing every other knockout could rewrite, so its own check
        # counts as it passed, with no export, exactly as before but for the word that says why (the knockout
        # of compiled code does not reach a check the verifier does not build). The designed check beside it is
        # knocked out.
        self.checks += [self.reads("add-own", "add", "lib/add.c"), self.reads("mul-own", "mul", "lib/mul.c")]
        exports, tree_runs = [], validity._tree_runs

        def recording(root, commit, snapshot, tree, knocked, names, *rest, **options):
            exports.append((tree.name, sorted(names)))
            return tree_runs(root, commit, snapshot, tree, knocked, names, *rest, **options)

        with patch.object(validity, "_tree_runs", recording):
            baseline = self.baseline()
        matrix = baseline["validity"]["matrix"]
        counts = {**NO_KNOCKOUT, "nothing_to_knock_out": True}
        self.assertEqual((matrix["add-own"], matrix["mul-own"]), ({"add": counts}, {"mul": counts}))
        self.assertFalse([names for _, names in exports if names], exports)  # no fresh export ran anything
        self.assertEqual(matrix["contract-add"]["add"]["kill_kind"], "behavior")
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"add": ["add-own", "contract-add"], "mul": ["contract-mul", "mul-own"]})
        self.assertEqual({(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"]
                          if issue["code"] != "mapping_without_static_evidence"},
                         {("leaf_knockout_not_assessable", "add-own"), ("leaf_knockout_not_assessable", "mul-own")})
        # And the record's issue says what is true of such a leaf: not that no knockout of it is possible.
        said = {issue["detail"] for issue in baseline["validity"]["issues"] if issue["code"] == "leaf_knockout_not_assessable"}
        self.assertEqual(said, {validity._NOT_ASSESSABLE["check_not_built_by_verifier"]})
        self.assertIn("does not reach this check", said.pop())

    def test_without_a_build_shell_a_leaf_of_c_is_recorded_in_the_words_it_always_had(self):
        # A job with nothing of the compiled toolkit in it: the pair, the issue and the record's sentences are main's.
        self.shells = {}
        self.checks = [self.reads("add-own", "add", "lib/add.c", compare="output"), self.reads("mul-own", "mul", "lib/mul.c")]
        baseline = self.baseline()
        counts = {**MAINS, "nothing_to_knock_out": True}
        self.assertEqual(baseline["validity"]["matrix"], {"add-own": {"add": counts}, "mul-own": {"mul": counts}})
        self.assertEqual({issue["detail"] for issue in baseline["validity"]["issues"] if issue["code"] == "leaf_knockout_not_assessable"},
                         {"No knockout of this leaf's own source is possible; the check counts for it without dynamic evidence."})
        self.assertEqual(baseline["validity"]["limitations"], [PYTHONS, BOUNDED])

    def test_the_checks_of_a_leaf_of_headers_alone_count_without_dynamic_evidence_and_the_record_says_so(self):
        # A leaf whose code is all in headers has nothing a build compiles by itself, so no knockout of it exists.
        # Its designed check counts as a check of the project's own counts for such a leaf: valid without dynamic
        # evidence, said on the pair, by an issue for the pair and by the coverage's warning for the leaf. Nothing
        # says that a knockout validated it: no kind of kill, no run in the kept export.
        self.files.update({"include/api.h": "static inline int api(void) { return 1; }\n", API: "case test_api -\n"})
        self.capabilities.append({"id": "api", "label": "Api", "parent": "app", "paths": ["include/api.h"]})
        self.checks += [self.designed("contract-api", "api", API), self.reads("api-own", "api", "include/api.h")]
        baseline = self.baseline()
        counts = {"outcome": "not_assessable", "reason": "no_own_compile_unit", "nothing_to_knock_out": True}
        matrix = baseline["validity"]["matrix"]
        self.assertEqual((matrix["contract-api"], matrix["api-own"]), ({"api": counts}, {"api": counts}))
        self.assertEqual([(issue["check"], issue["detail"]) for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_not_assessable"],
                         [(name, validity._NOT_ASSESSABLE["no_own_compile_unit"]) for name in ("contract-api", "api-own")])
        self.assertIn("counts for it without dynamic evidence", validity._NOT_ASSESSABLE["no_own_compile_unit"])
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["valid_tests"]["api"], coverage["missing"]), (["api-own", "contract-api"], []))
        self.assertEqual([(item["capabilities"], item["detail"]) for item in coverage["warnings"]
                          if item["code"] == "selected_leaf_knockout_not_assessable"],
                         [(["api"], "Valid without dynamic evidence: no knockout of these leaves' own source is possible.")])
        self.assertNotIn("validated_by_withheld_product", coverage)
        # The other leaves are knocked out as ever, and the leaf of headers is no part of that: its designed
        # file is never built in the kept export, and the record's sentence says that such a leaf has no knockout.
        self.assertEqual({matrix[name][name.split("-")[1]]["kill_kind"] for name in ("contract-add", "contract-mul")}, {"behavior"})
        self.assertFalse([item for item in self.toolkit.exports(self.root) if item[1] == API])
        self.assertIn("a leaf whose code is all in headers has no knockout", baseline["validity"]["limitations"][0])

    def test_a_leaf_with_source_that_no_knockout_reaches_is_not_a_leaf_with_nothing_to_knock_out(self):
        # The build shell compiles none of the leaf's source files, so the toolkit names no file of it that a
        # knockout builds changed. Its code is there: the designed check is not said to count without evidence. It
        # has an error pair with a reason of its own, the record names the files, and the leaf has no valid test
        # by it. The check of the project's own counts as it always did, and the other leaf is knocked out.
        self.shells = {"cpp": {**SHELL, "sources": ["lib/mul.c"]}}
        self.checks = [self.designed("contract-add", "add", ADD, argv=compiled.command("cpp", "test", self.shells["cpp"], [ADD], "{junit_path}")),
                       self.designed("contract-mul", "mul", MUL, argv=compiled.command("cpp", "test", self.shells["cpp"], [MUL], "{junit_path}")),
                       self.reads("add-own", "add", "lib/add.c")]
        made = self.kept()
        baseline = self.baseline(knockout_scope="all")
        matrix, missing = baseline["validity"]["matrix"], {"outcome": "error", "reason": "knockout_units_missing"}
        self.assertEqual(matrix["contract-add"], {"add": missing, "mul": {"outcome": "survived"}})
        self.assertEqual((matrix["contract-mul"]["add"], matrix["contract-mul"]["mul"]["kill_kind"]), (missing, "behavior"))
        self.assertEqual(matrix["add-own"]["add"], {**NO_KNOCKOUT, "nothing_to_knock_out": True})
        self.assertEqual([(issue["capabilities"], issue["evidence"]) for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_units_missing"], [(["add"], "lib/add.c")])
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"add": ["add-own"], "mul": ["contract-mul"]})
        # No run of the kept export had the leaf's file among its marks, and none ran "against" it without marks.
        ran = self.toolkit.exports(self.root)
        self.assertEqual(([item.names for item in made], [marks for _, _, marks in ran].count(()), {marks for _, _, marks in ran[2:]}),
                         ([["contract-add", "contract-mul"]], 2, {("lib/mul.c",)}))
        # Without a check of the project's own the leaf has no valid test, and says why.
        self.root, self.toolkit.builds = self.root.with_name("project-bare"), []
        self.checks = self.checks[:2]
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["matrix"]["contract-add"], {"add": missing})
        self.assertEqual((baseline["leaf_coverage"]["missing"], baseline["leaf_coverage"]["why_missing"]),
                         (["add"], {"add": ["knockout_not_run"]}))

    def test_where_no_leaf_s_source_is_reached_the_record_says_nothing_of_a_compiled_knockout(self):
        # The shell compiles no source file of either leaf: no export is kept, every designed check says why it
        # was not knocked out, and the record's sentences do not speak of a knockout that never ran.
        self.files["core/other.c"] = "int other(void) { return 3; }\n"
        self.capabilities[0]["paths"] = ["core/other.c"]
        self.shells = {"cpp": {**SHELL, "sources": ["core/other.c"]}}
        self.checks = [self.designed("contract-" + leaf, leaf, file, argv=compiled.command("cpp", "test", self.shells["cpp"], [file], "{junit_path}"))
                       for leaf, file in (("add", ADD), ("mul", MUL))]
        made = self.kept()
        baseline = self.baseline()
        missing = {"outcome": "error", "reason": "knockout_units_missing"}
        self.assertEqual(baseline["validity"]["matrix"], {"contract-add": {"add": missing}, "contract-mul": {"mul": missing}})
        self.assertEqual((made, self.toolkit.exports(self.root)), ([], []))
        self.assertEqual(baseline["validity"]["limitations"], [PYTHONS, BOUNDED])
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["knockout_not_run"], "mul": ["knockout_not_run"]})

    def test_a_compiled_leaf_s_own_check_is_still_run_without_what_a_preparation_built_from_the_leaf_s_files(self):
        # As it always was for a leaf with no Python function: where the baseline's record says that a preparation
        # built something from the leaf's own files, the project's own check of the leaf runs once more in an
        # export that is not lent it, and one that fails there is a valid test by that (the weaker knockout). The
        # new word of its pair does not take that away.
        from nanolize import baseline_guard
        self.files[".gitignore"] = "build\n"
        self.checks.append(self.reads("mul-needs-build", "mul", "build/mul.o"))
        self.commit()
        (self.root / "build").mkdir()
        (self.root / "build/mul.o").write_text("built here, in no commit\n")
        recorded, _ = baseline_guard._prepared(self.root, ["build/mul.o"], ["lib/mul.c"])
        baseline = self.baseline(_prepared=recorded)
        pair = baseline["validity"]["matrix"]["mul-needs-build"]["mul"]
        self.assertEqual((pair["outcome"], pair["kill_kind"]), ("killed", "built_product_withheld"))
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["mul"], ["contract-mul", "mul-needs-build"])

    def test_every_other_check_s_pairs_are_what_they_are_without_compiled_knockouts(self):
        # A selection with Python source beside the C leaves, a check that fails in every export (it needs what
        # the commit lacks), one that reads a leaf's file, one of two leaves: with and without the toolkit's
        # knockouts (without: no leaf is the toolkit's, as in a job without a build shell) the pairs of the checks
        # it does not build are the same, pair for pair, in both scopes. One word differs: why no knockout ran for
        # a compiled leaf, which names Python without the toolkit and says what holds for such a leaf with it.
        self.with_python()
        self.files[".gitignore"] = "build\n"
        self.checks += [
            self.reads("add-own", "add", "lib/add.c"), self.reads("mul-needs-build", "mul", "build/mul.o"),
            {"name": "add-and-tool", "capabilities": ["add", "tool"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "-c", "import tool, pathlib; assert tool.run() == 1 and pathlib.Path('lib/add.c').exists()"]}]
        self.commit()
        (self.root / "build").mkdir()
        (self.root / "build/mul.o").write_text("built here, in no commit\n")
        own = ("add-own", "mul-needs-build", "tool-runs", "add-and-tool")
        for scope in ("declared", "all"):
            with self.subTest(scope=scope):
                with patch.object(validity, "compiled_leaves", lambda plan, root=None: {}):
                    before = self.baseline(knockout_scope=scope)["validity"]
                after = self.baseline(knockout_scope=scope)["validity"]

                def mains(row):
                    return {leaf: {**pair, "reason": MAINS["reason"]} if pair.get("reason") == NO_KNOCKOUT["reason"] else pair
                            for leaf, pair in row.items()}

                self.assertEqual({name: mains(after["matrix"][name]) for name in own}, {name: before["matrix"][name] for name in own})
                self.assertEqual({name: after["checks"][name] for name in own}, {name: before["checks"][name] for name in own})
                # What they are: no knockout of a C leaf for the checks of the project, which count for it as they
                # passed on the original, also beside Python leaves and also where a check needs what no export holds.
                counts, before_counts = {**NO_KNOCKOUT, "nothing_to_knock_out": True}, {**MAINS, "nothing_to_knock_out": True}
                self.assertEqual(after["matrix"]["add-own"]["add"], counts)
                self.assertEqual(after["matrix"]["mul-needs-build"]["mul"], counts)
                self.assertEqual(after["matrix"]["add-and-tool"]["add"], counts)
                self.assertEqual(after["matrix"]["add-and-tool"]["tool"]["kill_kind"], "behavior")
                # And the toolkit's checks are what differs: knocked out with it, counted without evidence without it.
                self.assertEqual(before["matrix"]["contract-add"]["add"], before_counts)
                self.assertEqual(after["matrix"]["contract-add"]["add"]["kill_kind"], "behavior")
                self.assertEqual(after["limitations"][:len(before["limitations"])], before["limitations"])

    def test_a_check_of_another_language_s_toolkit_is_not_run_against_the_leaf(self):
        # A Go check and a C leaf: the leaf's marks change nothing a Go build reads, so the pair is the one a
        # check of the project's own has.
        self.files.update({"go.mod": "module example.com/toy\n", "pkg/x.go": "package pkg\n\nfunc X() int { return 1 }\n",
                           "tests/nanolize_contracts/x/x_test.go": "case TestX pkg/x.go\n"})
        self.capabilities.append({"id": "x", "label": "X", "parent": "app", "paths": ["pkg/x.go"]})
        go = {"module": "example.com/toy", "path": "."}
        self.checks.append({"name": "contract-x", "capabilities": ["x"], "inputs": ["tests/nanolize_contracts/x/x_test.go"],
                            "argv": compiled.command("go", "test", go, ["tests/nanolize_contracts/x/x_test.go"], "{junit_path}")})
        matrix = self.baseline(knockout_scope="all")["validity"]["matrix"]
        counts = {**NO_KNOCKOUT, "nothing_to_knock_out": True}
        self.assertEqual((matrix["contract-x"]["add"], matrix["contract-add"]["x"]), (counts, counts))
        self.assertEqual(matrix["contract-x"]["x"]["kill_kind"], "behavior")
        # Each language has its own kept export, and a build of one never ran with the other's marks.
        self.assertEqual({(tree, file.rsplit(".", 1)[1]) for tree, file, _ in self.toolkit.exports(self.root)},
                         {("kept-cpp", "cpp"), ("kept-go", "go")})

    def test_a_leaf_that_also_owns_a_module_of_javascript_is_knocked_out_in_each_against_its_own_checks(self):
        # No Python in the selection: the leaf's ES module is knocked out against the checks of the project, as it
        # always was, and its C file against the designed checks. Neither knockout runs the other's checks: a
        # designed check is never built in the export that knocks the leaf's module out.
        self.files.update({"lib/helper.js": "export function help() { return 1; }\n", "web/app.js": "export function page() { return 2; }\n",
                           "lib/add.c": "".join("int add%d(int a, int b) { return a + b + %d; }\n" % (n, n) for n in range(40))})
        self.capabilities[1]["paths"] = ["lib/add.c", "lib/helper.js"]
        self.capabilities.append({"id": "web", "label": "Web", "parent": "app", "paths": ["web/app.js"]})
        self.checks += [self.reads("add-own", "add", "lib/add.c"), self.reads("web-own", "web", "web/app.js")]
        self.commit()
        sources = validity.knockout_sources(self.plan(), self.root, node=True, compiled=True)
        self.assertEqual((list(sources["add"]), sources["add"].compiled["files"], list(validity._without_compiled(sources["add"]))),
                         (["lib/add.c", "lib/helper.js"], ["lib/add.c"], ["lib/helper.js"]))
        # The list without the compiled file carries what the list carried for its modules.
        sources["add"].only, sources["add"].exports = {"x.py": ["main"]}, {"lib/helper.js": ["help"]}
        plain = validity._without_compiled(sources["add"])
        self.assertEqual((plain.compiled, plain.beside, plain.only, plain.exports, plain.placed),
                         (None, ["web/app.js"], {"x.py": ["main"]}, {"lib/helper.js": ["help"]}, None))
        found = self.baseline(knockout_scope="all", max_workers=1)["validity"]
        matrix = found["matrix"]
        self.assertEqual((matrix["add-own"]["add"]["outcome"], matrix["contract-add"]["add"]["kill_kind"]), ("survived", "behavior"))
        self.assertEqual(matrix["contract-mul"]["web"]["outcome"], "survived")  # in a fresh export, as every pair of a leaf of modules
        # The record starts with what was knocked out for every check, the modules, and says the compiled knockout after it.
        self.assertEqual(found["limitations"], [validity.ES_MODULES, BOUNDED, validity.COMPILED + " " + validity.COMPILED_UNITS["cpp"]])
        trees = {tree for tree, _, _ in self.toolkit.exports(self.root)}
        self.assertIn("kept-cpp", trees)
        self.assertTrue({"control", "undeclared-2"} <= trees, trees)                 # the leaf of modules alone (the third leaf)
        self.assertFalse({tree for tree in trees if tree.startswith(("declared-0", "undeclared-0"))}, trees)  # never the C leaf's

    def test_the_kept_export_s_control_is_the_original_s_side_and_each_knocked_run_has_one_of_its_own(self):
        from nanolize import check_sandbox
        seen, sided, kept = [], check_sandbox.sided, validity._Kept

        def recording(name, manifest=None, key=None):
            seen.append((name, key))
            return sided(name, manifest, key)

        class Sided(kept):
            def runs(self, knocked, names):
                if names:
                    seen.append(("run", tuple(knocked)))
                return super().runs(knocked, names)

        with patch.object(check_sandbox, "sided", recording), patch.object(validity, "_Kept", Sided):
            self.baseline()
        # The side each run of the kept export was started under: the one named last before it. Where the
        # manifest declares a cache directory, the control has the original's, and each knocked run (a leaf's
        # first and the second run of its kill) a directory of its own that goes with the run, as every knocked
        # export has: what one leaf's run left there is not found by the next, nor by a later matrix of the job.
        position = {index: item for index, item in enumerate(seen)}
        under = [(item[1], position[index - 1]) for index, item in position.items() if item[0] == "run"]
        own = ("knockout", None)
        self.assertEqual(under, [((), ("original", None)), (("lib/add.c",), own), (("lib/add.c",), own),
                                 (("lib/mul.c",), own), (("lib/mul.c",), own)])
        self.assertEqual(seen.count(own), 4)

    def test_a_toolkit_s_check_has_its_control_in_the_kept_export_alone_also_where_its_leaf_is_knocked_out_otherwise_too(self):
        # A leaf with a module of JavaScript beside its C file is no leaf with nothing to knock out, so its other
        # checks have a control in a fresh export. The toolkit's check of it has none there: a fresh export would
        # build the whole project for a control nothing is measured against.
        self.files.update({"lib/helper.js": "export function help() { return 1; }\n",
                           "lib/add.c": "".join("int add%d(int a, int b) { return a + b + %d; }\n" % (n, n) for n in range(40))})
        self.capabilities[1]["paths"] = ["lib/add.c", "lib/helper.js"]
        self.checks.append(self.reads("add-own", "add", "lib/add.c"))
        matrix = self.baseline(max_workers=1)["validity"]["matrix"]
        self.assertEqual((matrix["add-own"]["add"]["outcome"], matrix["contract-add"]["add"]["kill_kind"]), ("survived", "behavior"))
        self.assertEqual({tree for tree, _, _ in self.toolkit.exports(self.root)}, {"kept-cpp"})

    def test_a_pair_that_was_not_tried_says_what_its_own_control_showed(self):
        # A designed check paired with its C leaf (through the toolkit, in the kept export) and with a Python leaf
        # (in fresh exports). The kept export cannot be used, the fresh ones can: the pair of the C leaf says
        # why its control did not run there, and the pair of the Python leaf is knocked out as ever.
        self.with_python()
        escapes = validity._escapes
        with patch.object(validity, "_escapes", lambda tree: Path(tree).name.startswith("kept-") or escapes(tree)):
            matrix = self.baseline(knockout_scope="all")["validity"]["matrix"]
        unusable = {"outcome": "not_assessed", "reason": "symlink_escapes_export"}
        self.assertEqual(matrix["contract-add"], {"add": unusable, "mul": unusable, "tool": {"outcome": "survived"}})

    def test_a_check_that_survives_its_own_leaf_is_no_valid_test_of_it(self):
        self.files[ADD] = "case test_only_reads -\n"
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["matrix"]["contract-add"], {"add": {"outcome": "survived"}})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["no_behavioral_knockout_failure"]})
        self.assertIn(("check_not_discriminative", "contract-add"),
                      {(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"]})


class NoVerdictTests(Project):
    def test_a_knocked_build_that_gives_no_program_is_no_kill(self):
        for how, reason in (("failed", "knocked_build_failed"), ("timed_out", "knocked_build_timed_out"),
                            ("unavailable", "knocked_build_unavailable")):
            with self.subTest(how=how):
                self.root = self.root.with_name("project-" + how)
                self.files[ADD] = "case test_adds lib/add.c\nunbuildable lib/add.c " + how + "\n"
                baseline = self.baseline()
                self.assertEqual(self.pairs(baseline), {
                    "contract-add": {"outcome": "error", "reason": reason},
                    "contract-mul": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [MUL + "::test_multiplies"]}})
                # Nothing is known of the test's strength: it is not said to be weak, and not to break importing.
                self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["knockout_not_run"]})
                self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["mul"], ["contract-mul"])

    def test_a_build_the_budget_ended_is_a_pair_the_budget_never_reached(self):
        # A build has a limit of its own, longer than its check's: one that the matrix's time ended says nothing
        # of the check, as a check's run that the budget cut short says nothing.
        check, passed = {"name": "c", "argv": ["x"], "timeout": 0.05, "compare": "exit"}, {"name": "c", "status": "passed", "exit_code": 0}

        def ran(result, seconds):
            def run(tree, asked):
                time.sleep(seconds)
                return result
            with patch.object(core, "_run_check", run), patch.object(core, "compare_result", lambda *given, **more: ("regressed", None)):
                return validity._ran(self.root, self.root, "c", {"c": check}, {"c": passed}, {}, time.monotonic() + 0.2)

        unbuilt = {"name": "c", "status": "timed_out", "exit_code": None, "build": {"status": "timed_out", "seconds": 0.3}}
        slow = {"name": "c", "status": "timed_out", "exit_code": None, "duration_seconds": 0.03}  # no check of the toolkit's
        self.assertIsNone(ran(unbuilt, 0.3))
        self.assertEqual(ran(unbuilt, 0.0), (unbuilt, "regressed"))  # within the budget: the build's own limit
        self.assertEqual(ran(slow, 0.3), (slow, "regressed"))        # a check that took longer than it may, as before
        # A build that took most of what was left, and a program the deadline then ended before its own limit
        # (0.05 s): the budget's doing, not the check's. A program that ran its whole limit timed out by itself,
        # and so did one the deadline did not reach.
        built = {"status": "built", "seconds": 0.17}
        cut = {"name": "c", "status": "timed_out", "exit_code": None, "build": built, "duration_seconds": 0.03}
        whole = {"name": "c", "status": "timed_out", "exit_code": None, "build": built, "duration_seconds": 0.05}
        self.assertIsNone(ran(cut, 0.3))
        self.assertEqual(ran(whole, 0.3), (whole, "regressed"))
        self.assertEqual(ran(cut, 0.0), (cut, "regressed"))
        self.assertIsNone(ran(None, 0.3) if False else validity._ran(self.root, self.root, "c", {"c": check}, {"c": passed}, {},
                                                                     time.monotonic() - 1))

    def test_a_check_that_does_not_build_in_a_pristine_export_did_not_reproduce(self):
        self.files.update({ADD: "case test_adds lib/add.c\nneeds generated/table.h\n", ".gitignore": "generated\n"})
        self.commit()
        (self.root / "generated").mkdir()
        (self.root / "generated/table.h").write_text("int table[1];\n")
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["matrix"]["contract-add"],
                         {"add": {"outcome": "not_assessed", "reason": "export_control_not_passed"}})
        said = [issue for issue in baseline["validity"]["issues"] if issue["code"] == "check_not_reproduced_in_export"]
        self.assertEqual([(issue["check"], issue["evidence"]) for issue in said],
                         [("contract-add", ADD + ":1: generated/table.h: No such file or directory")])
        # The other check of the language is knocked out in the same export all the same.
        self.assertEqual(baseline["validity"]["matrix"]["contract-mul"]["mul"]["kill_kind"], "behavior")
        self.assertNotIn(("kept-cpp", ADD, ("lib/add.c",)), self.toolkit.exports(self.root))

    def test_a_leaf_whose_units_the_toolkit_cannot_say_has_no_knockout_and_its_designed_check_is_not_said_to_count(self):
        # The toolkit raises when it is asked which files of the leaf a knockout builds changed. Its own check of
        # that leaf is not run against it and is no valid test for that reason: never one that counts without
        # evidence, as a check of a leaf with nothing to knock out does. The check of the project's own keeps the
        # pair it had, and the other leaf is knocked out as ever.
        from nanolize.compiled import cpp
        real, made, kept = cpp.units, [], validity._Kept
        self.checks.append(self.reads("add-own", "add", "lib/add.c"))

        def units(tree, shell, files, **more):
            if "lib/add.c" in files:
                raise OSError("the directory cannot be read")
            return real(tree, shell, files, **more)

        class Counted(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

        with patch.object(cpp, "units", units), patch.object(validity, "_Kept", Counted):
            baseline = self.baseline(knockout_scope="all")
        matrix, unread = baseline["validity"]["matrix"], {"outcome": "error", "reason": "knockout_units_unavailable"}
        # Every check of the toolkit's against the unread leaf, the one that declares it and the one that does not;
        # against the other leaf they are knocked out as ever.
        self.assertEqual(matrix["contract-add"], {"add": unread, "mul": {"outcome": "survived"}})
        self.assertEqual((matrix["contract-mul"]["add"], matrix["contract-mul"]["mul"]["kill_kind"]), (unread, "behavior"))
        self.assertEqual(matrix["add-own"]["add"], {**NO_KNOCKOUT, "nothing_to_knock_out": True})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"add": ["add-own"], "mul": ["contract-mul"]})
        self.assertEqual([(issue["capabilities"], issue["evidence"]) for issue in baseline["validity"]["issues"]
                          if issue["code"] == "leaf_knockout_units_unavailable"], [(["add"], "OSError: the directory cannot be read")])
        # In the kept export the checks run for the other leaf alone: after the two controls no run is one
        # without marks, which a run "against" the unread leaf would be.
        ran = self.toolkit.exports(self.root)
        self.assertEqual(([item.names for item in made], [marks for _, _, marks in ran].count(()), ran[2:]),
                         ([["contract-add", "contract-mul"]], 2,
                          [("kept-cpp", MUL, ("lib/mul.c",)), ("kept-cpp", MUL, ("lib/mul.c",)), ("kept-cpp", ADD, ("lib/mul.c",))]))
        self.assertEqual(baseline["validity"]["limitations"],
                         [" ".join([validity.COMPILED_FIRST, validity.COMPILED_UNITS["cpp"], validity.COMPILED_REST]), BOUNDED])
        # Where the toolkit can say the units of no leaf, no export is kept at all, and the record says nothing of
        # a compiled knockout.
        self.root, self.toolkit.builds, made[:] = self.root.with_name("project-none"), [], []
        with patch.object(cpp, "units", side_effect=RuntimeError("no units")), patch.object(validity, "_Kept", Counted):
            baseline = self.baseline()
        self.assertEqual((baseline["validity"]["matrix"], made, self.toolkit.exports(self.root)),
                         ({"contract-add": {"add": unread}, "contract-mul": {"mul": unread},
                           "add-own": {"add": {**NO_KNOCKOUT, "nothing_to_knock_out": True}}}, [], []))
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"mul": ["knockout_not_run"]})
        self.assertEqual(baseline["validity"]["limitations"], [PYTHONS, BOUNDED])

    def test_a_run_whose_build_knocked_none_of_the_leaf_s_files_out_is_no_verdict(self):
        # The shell's build does not compile the leaf's file into the program (a file of another target): the
        # marks name it, the build says that it knocked nothing out, and the check passes. It did not survive
        # a knockout. Where one of two files is compiled so, the verdict stands.
        self.files.update({ADD: "case test_only_reads -\nignores lib/add.c\n", "lib/more.c": "int more(void) { return 1; }\n",
                           MUL: "case test_multiplies lib/mul.c\nignores lib/more.c\n"})
        self.capabilities[2]["paths"] = ["lib/mul.c", "lib/more.c"]
        baseline = self.baseline()
        self.assertEqual(self.pairs(baseline), {
            "contract-add": {"outcome": "error", "reason": "knockout_not_applied"},
            "contract-mul": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [MUL + "::test_multiplies"]}})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["knockout_not_run"]})
        self.assertIn(("kept-cpp", MUL, ("lib/more.c", "lib/mul.c")), self.toolkit.exports(self.root))  # the marks name both

    def test_a_knocked_program_that_never_reaches_its_cases_shows_nothing_and_is_judged_apart_from_the_other_checks(self):
        # With the leaf knocked out the designed check's program ends before its case: the case is gone, none
        # failed. Every pair of the toolkit's for the leaf is so: the knockout breaks loading. The check of the
        # project's own keeps its pair, and is not what keeps this from being said.
        self.files[ADD] = "vanishes test_adds lib/add.c\n"
        self.checks.append(self.reads("add-own", "add", "lib/add.c"))
        baseline = self.baseline()
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["contract-add"], {"add": {"outcome": "not_assessable", "reason": "knockout_breaks_import"}})
        self.assertEqual(matrix["add-own"], {"add": {**NO_KNOCKOUT, "nothing_to_knock_out": True}})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["add"], ["add-own"])

    def test_a_check_that_fails_in_a_run_whose_build_knocked_nothing_of_the_leaf_out_is_no_kill(self):
        # The side that would make an invalid test count: the check fails in the marked tree, and the build says
        # that it compiled none of the leaf's files knocked out. It did not fail by the leaf's knockout.
        self.files[ADD] = "spurious test_adds\nignores lib/add.c\n"
        baseline = self.baseline()
        self.assertEqual(self.pairs(baseline)["contract-add"], {"outcome": "error", "reason": "knockout_not_applied"})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["knockout_not_run"]})

    def test_a_build_without_a_program_is_no_kill_in_an_export_without_the_built_product_either(self):
        unbuilt = {"name": "c", "status": "failed", "exit_code": 2, "build": {"status": "failed", "seconds": 0.1, "places": []}}
        passed = {"name": "c", "status": "passed", "exit_code": 0}
        for knocked, withheld in ((["lib/add.c"], False), ([], True), (["lib/add.c"], True)):
            self.assertEqual(validity._outcome("regressed", unbuilt, passed, knocked, (), withheld),
                             {"outcome": "error", "reason": "knocked_build_failed"}, (knocked, withheld))
        # In a control it did not reproduce, as any check that fails there.
        self.assertEqual(validity._outcome("regressed", unbuilt, passed, [], (), False)["reason"], "export_control_not_passed")

    def test_the_kept_export_is_lent_what_a_preparation_left_and_held_to_the_frozen_inputs_and_the_frozen_tree(self):
        # As every export is. A designed check that needs a header a preparation generated (Git ignores it): with
        # the baseline's record of it the kept export is lent it and the check is knocked out; without, it does
        # not reproduce.
        from nanolize import baseline_guard
        self.files.update({ADD: "case test_adds lib/add.c\nneeds generated/table.h\n", ".gitignore": "generated\n"})
        self.commit()
        (self.root / "generated").mkdir()
        (self.root / "generated/table.h").write_text("int table[1];\n")
        recorded, _ = baseline_guard._prepared(self.root, ["generated/table.h"])
        self.assertEqual(self.pairs(self.baseline())["contract-add"], {"outcome": "not_assessed", "reason": "export_control_not_passed"})
        self.assertEqual(self.pairs(self.baseline(_prepared=recorded))["contract-add"]["kill_kind"], "behavior")
        # A check whose frozen input the commit lacks: no export holds what the check was frozen with.
        self.checks[0]["inputs"] = [ADD, "generated/table.h"]
        unfrozen = {"outcome": "not_assessed", "reason": "frozen_inputs_unavailable"}
        self.assertEqual(self.pairs(self.baseline()), {"contract-add": unfrozen, "contract-mul": unfrozen})
        # A checkout that differs from its commit: the export is not the tree that was frozen.
        self.checks[0]["inputs"] = [ADD]
        (self.root / "lib/mul.c").write_text("int mul(int a, int b) { return b * a; }\n")
        other = {"outcome": "not_assessed", "reason": "frozen_tree_mismatch"}
        self.assertEqual(self.pairs(self.baseline(_prepared=recorded)), {"contract-add": other, "contract-mul": other})

    def test_a_kill_that_is_not_found_again_is_unconfirmed(self):
        self.files[ADD] = "once test_adds lib/add.c\n"
        baseline = self.baseline()
        self.assertEqual(baseline["validity"]["matrix"]["contract-add"],
                         {"add": {"outcome": "unconfirmed_kill", "reason": "kill_not_reproduced"}})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"add": ["no_behavioral_knockout_failure"]})

    def test_a_run_that_changed_a_source_file_voids_its_own_pair_and_the_next_run_is_clean(self):
        # The knocked run of the first leaf writes a source file into a directory of the export: its own pair is
        # void, as in a fresh export. The export is put back and stays: the other leaf's check, which needs that
        # name free, is knocked out in the same export and killed by its own leaf alone.
        self.files.update({ADD: "case test_adds lib/add.c\nwrites lib/left.c\n",
                           MUL: "case test_multiplies lib/mul.c\nfree test_left lib/left.c\n"})
        made = self.kept()
        baseline = self.baseline()
        self.assertEqual(self.pairs(baseline), {
            "contract-add": {"outcome": "error", "reason": "checks_modified_inputs"},
            "contract-mul": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [MUL + "::test_multiplies"]}})
        self.assertEqual((made[0].exports, {tree for tree, _, _ in self.toolkit.exports(self.root)}), (1, {"kept-cpp"}))

    def test_an_export_that_cannot_be_used_is_said_for_every_pair_of_the_language_and_made_once(self):
        made, kept = [], validity._Kept

        class Counted(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

        with patch.object(validity, "_Kept", Counted), patch.object(validity, "_escapes", lambda tree: True):
            baseline = self.baseline()
        unusable = {"outcome": "not_assessed", "reason": "symlink_escapes_export"}
        self.assertEqual(self.pairs(baseline), {"contract-add": unusable, "contract-mul": unusable})
        self.assertEqual((made[0].exports, self.toolkit.exports(self.root)), (1, []))

        def broken(*arguments, **options):
            raise OSError("no space left on device")

        self.root = self.root.with_name("project-again")
        with patch.object(validity, "export", broken):
            baseline = self.baseline()
        gone = {"outcome": "not_assessed", "reason": "export_unavailable"}
        self.assertEqual(self.pairs(baseline), {"contract-add": gone, "contract-mul": gone})
        self.assertEqual([issue["evidence"] for issue in baseline["validity"]["issues"]
                          if issue["code"] == "check_not_reproduced_in_export"], ["OSError: no space left on device"] * 2)

    def test_what_makes_an_export_unusable_is_asked_once_however_often_the_export_is_asked_for(self):
        # An export that stood and was dropped (its runs changed it) is made again by the next run; where that
        # one cannot be used, every later run says so without another export of the whole commit.
        self.commit()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        export = validity._Kept(self.root, commit, None, self.root.parent / "kept", "cpp", ["c"], {"c": {"timeout": 5}}, {"c": {}},
                                {"c": {}}, time.monotonic() + 60)
        unusable = {"c": {"outcome": "error", "reason": "symlink_escapes_export"}}
        with patch.object(validity, "_escapes", lambda tree: True):
            self.assertEqual([export.runs(["lib/add.c"], ["c"]), export.runs(["lib/mul.c"], ["c"]), export.runs([], ["c"])], [unusable] * 3)
        self.assertEqual((export.exports, export.tree.exists(), export.runs([], [])), (1, False, {}))

    def test_a_budget_that_is_over_runs_nothing_in_the_kept_export(self):
        self.commit()
        kept = validity._Kept

        class Late(kept):
            def runs(self, knocked, names):
                if knocked:
                    self.deadline = time.monotonic() - 1
                return super().runs(knocked, names)

        with patch.object(validity, "_Kept", Late):
            baseline = self.baseline()
        waits = {"outcome": "not_assessed", "reason": "knockout_budget_exhausted"}
        self.assertEqual(self.pairs(baseline), {"contract-add": waits, "contract-mul": waits})
        self.assertEqual([marks for _, _, marks in self.toolkit.exports(self.root)], [(), ()])  # the controls alone
        # Over before the control: no export is made at all.
        made = []

        class Over(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                self.deadline = time.monotonic() - 1
                made.append(self)

        self.root, self.toolkit.builds = self.root.with_name("project-over"), []
        with patch.object(validity, "_Kept", Over):
            baseline = self.baseline()
        self.assertEqual(self.pairs(baseline), {"contract-add": waits, "contract-mul": waits})
        self.assertEqual((made[0].exports, self.toolkit.exports(self.root)), (0, []))


class PutBackTests(Project):
    """A kept export is put back after every run to what the export wrote: what a run left in it, of whatever
    kind, is there for no later run, and what a run changed is what it was, with its time."""

    def watched(self):
        """Every kept export of a capture, with what each of its runs found put back: [(whether anything had to
        be put back, whether the export is then what it was when it was made)]."""
        made, kept, seen = [], validity._Kept, []

        class Watched(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

            def _put_back(self):
                found = super()._put_back()
                seen.append((found, validity._state(self.tree, self.skip) == self.state))
                return found

        self.enterContext(patch.object(validity, "_Kept", Watched))
        return made, seen

    def test_what_a_knocked_run_leaves_is_there_for_no_later_run(self):
        # The designed test of one leaf leaves things behind when its leaf is knocked out (a knocked case ends
        # its process where it enters the leaf): a scratch file, a file in a directory it made, a lock, a log.
        # None of them is a file a fresh export asks about. The designed test of the OTHER leaf enters nothing of
        # its leaf and needs those names free. In an export of its own for every run it survives its leaf's
        # knockout, and so it does here; it was killed, twice, by what the first leaf's run had left.
        self.files.update({
            ADD: "free test_starts_clean scratch.dat\ncase test_adds lib/add.c\nleaves scratch.dat\nleaves out/model.c\n"
                 "leaves run.lock\nleaves logs/run.log\n",
            MUL: "free test_scratch scratch.dat\nfree test_directory out\nfree test_lock run.lock\nfree test_log logs/run.log\n"})
        made, seen = self.watched()
        baseline = self.baseline()
        self.assertEqual(self.pairs(baseline), {
            # (its second run started clean too: the case that needs the scratch file's name free passed again;
            # and the pair says that the export had to be put back after the check)
            "contract-add": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [ADD + "::test_adds"], "put_back": True},
            "contract-mul": {"outcome": "survived"}})
        self.assertEqual(baseline["leaf_coverage"]["why_missing"], {"mul": ["no_behavioral_knockout_failure"]})
        # The two knocked runs of the first leaf were put back, every other run left nothing; one export for all.
        self.assertEqual((made[0].exports, [found for found, _ in seen], {same for _, same in seen}),
                         (1, [False, False, True, True, False], {True}))

    def test_what_a_run_changed_or_removed_is_written_back_as_it_was_with_its_time(self):
        # A data file with another content, a file that is gone, and a source file written again with what it
        # held (so only its time differs): after the run each is what the export wrote, time included, so that a
        # build after it sees no change. None of it is a changed input by its content: the run's verdict stands.
        self.files.update({
            "data/table.json": '{"rows": 3}\n', "data/notes.txt": "keep\n",
            ADD: "case test_adds lib/add.c\nrewrites data/table.json other\nremoves data/notes.txt\ntouches lib/mul.c\n",
            MUL: "holds test_table data/table.json rows\nholds test_notes data/notes.txt keep\n"})
        made, seen = self.watched()
        baseline = self.baseline()
        self.assertEqual(self.pairs(baseline), {
            "contract-add": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [ADD + "::test_adds"], "put_back": True},
            "contract-mul": {"outcome": "survived"}})
        self.assertEqual((made[0].exports, [found for found, _ in seen], {same for _, same in seen}),
                         (1, [False, False, True, True, False], {True}))

    def test_putting_back_gives_each_path_what_it_was(self):
        # The export by itself: every kind of path, changed in every way a run can, is what it was afterwards:
        # kind, content, mode and time, also of the directories; and a build's own directory is left alone.
        self.files.update({"data/table.json": '{"rows": 3}\n', "bin/tool.sh": "#!/bin/sh\n", "docs/deep/a.txt": "a\n"})
        self.commit()
        os.chmod(self.root / "bin/tool.sh", 0o755)  # a file that may be run: its mode is the commit's
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "a program"],
                       cwd=self.root, check=True, capture_output=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        export = validity._Kept(self.root, commit, None, self.root.parent / "kept", "cpp", ["c"], {"c": {"timeout": 5}}, {"c": {}},
                                {"c": {}}, time.monotonic() + 120)
        self.assertIsNone(export._stand([]))
        tree, was = export.tree, dict(export.state)
        times = {name: os.lstat(tree / name).st_mtime_ns for name in was}
        self.assertFalse(export._put_back())
        (tree / "scratch.dat").write_text("x")                      # new, at the top
        (tree / "made/by/a/check").mkdir(parents=True)              # a directory a check made
        (tree / "made/by/a/check/out.c").write_text("int x;\n")
        (tree / "lib/extra.h").write_text("int y;\n")               # new, in a directory of the export
        (tree / "data/table.json").write_text("other\n")            # changed
        (tree / "lib/mul.c").write_bytes((tree / "lib/mul.c").read_bytes())  # only its time
        os.chmod(tree / "bin/tool.sh", 0o600)                        # only its mode
        (tree / "lib/add.c").unlink()                                # gone
        shutil.rmtree(tree / "docs")                                 # a directory gone, with what it held
        (tree / "bin/tool.sh").rename(tree / "bin/moved.sh")         # moved
        (tree / ADD).unlink()
        (tree / ADD).mkdir()                                         # a file that is a directory now
        os.symlink("lib/add.c", tree / "link")                       # a new link
        (tree / compiled.RUNTIME / "cpp").mkdir(parents=True, exist_ok=True)
        (tree / compiled.RUNTIME / "cpp/object.o").write_text("built\n")
        self.assertTrue(export._put_back())
        self.assertEqual(validity._state(tree, export.skip), was)
        self.assertEqual(was["bin/tool.sh"][:2], ("file", 0o755))
        self.assertEqual({name: os.lstat(tree / name).st_mtime_ns for name in was}, times)
        self.assertEqual(((tree / "data/table.json").read_text(), (tree / "lib/add.c").read_text(), (tree / ADD).read_text()),
                         ('{"rows": 3}\n', self.files["lib/add.c"], self.files[ADD]))
        self.assertEqual((tree / compiled.RUNTIME / "cpp/object.o").read_text(), "built\n")
        self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=tree, text=True).splitlines(),
                         ["?? " + compiled.RUNTIME + "/"])
        self.assertFalse(export._put_back())
        # Where the export's own repository no longer gives a file back as the export wrote it (a check committed
        # another content there), the export cannot be put back, and says so.
        (tree / "data/table.json").write_text("committed by a check\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qam", "by a check"],
                       cwd=tree, check=True, capture_output=True)
        (tree / "data/table.json").write_text("and changed again\n")
        with self.assertRaisesRegex(RuntimeError, "data/table.json back as it was"):
            export._put_back()

    def test_an_export_that_cannot_be_put_back_is_dropped_and_the_next_run_has_a_new_one(self):
        # What the export was lent after its commit (a library a build left in the checkout) is in no repository
        # of the export's. A run that changes it leaves an export that is no longer what it was: it goes, and the
        # next run has a new one, in a directory of a new name.
        self.files.update({".gitignore": "*.so\n", ADD: "case test_adds lib/add.c\nrewrites native/libtoy.so other\n"})
        self.commit()
        (self.root / "native").mkdir()
        (self.root / "native/libtoy.so").write_bytes(b"\x7fELF toy")
        made = self.kept()
        baseline = self.baseline()
        self.assertEqual({name: pair["kill_kind"] for name, pair in self.pairs(baseline).items()},
                         {"contract-add": "behavior", "contract-mul": "behavior"})
        self.assertEqual((made[0].exports, [tree for tree, _, _ in self.toolkit.exports(self.root)]),
                         (3, ["kept-cpp", "kept-cpp", "kept-cpp", "kept-cpp-2", "kept-cpp-3", "kept-cpp-3"]))
        self.assertEqual((self.root / "native/libtoy.so").read_bytes(), b"\x7fELF toy")  # the checkout's own is untouched

    def test_an_export_that_broke_while_it_was_made_leaves_nothing_in_the_way(self):
        self.commit()
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        real, broken = validity.export, []

        def half(root, commit, snapshot, tree, *rest, **options):
            if not broken:
                tree.mkdir()
                (tree / "half").write_text("written before it broke\n")
                broken.append(tree)
                raise OSError("no space left on device")
            return real(root, commit, snapshot, tree, *rest, **options)

        export = validity._Kept(self.root, commit, None, self.root.parent / "kept", "cpp", ["c", "d"], {"c": {"timeout": 5}},
                                {"c": {}}, {"c": {}, "d": {}}, time.monotonic() + 120)
        said = {"outcome": "error", "reason": "export_unavailable", "detail": "OSError: no space left on device"}
        with patch.object(validity, "export", half):
            self.assertEqual(export.runs([], ["c", "d"]), {"c": said, "d": said})   # said once, for all that was to run
            self.assertEqual((export.exports, broken[0].exists()), (1, False))       # and what was half written is gone
            self.assertIsNone(export._stand([]))                                     # the next one stands, beside it
        self.assertEqual((export.exports, export.tree.name, export.tree.is_dir()), (2, "kept-2", True))


class RecordTests(Project):
    def test_the_record_says_what_a_compiled_knockout_shows_only_where_one_ran(self):
        # A selection without Python source in which nothing but compiled code was knocked out: the record's
        # first sentence says that, and not what is done to Python files.
        baseline = self.baseline()
        limitations = baseline["validity"]["limitations"]
        self.assertEqual(limitations, [" ".join([validity.COMPILED_FIRST, validity.COMPILED_UNITS["cpp"], validity.COMPILED_REST]), BOUNDED])
        self.assertTrue(limitations[0].startswith("Knockouts are of the compiled languages the job has a build shell for: the source files"))
        self.assertIn("against no other check", limitations[0])
        self.assertNotIn("Python", limitations[0])
        self.assertEqual(validity.COMPILED_FIRST.split(": ", 1)[1], validity.COMPILED.split(": ", 1)[1])  # one text for what is done
        # A project whose compiled leaf has no check of the toolkit's, and one without compiled leaves: the
        # record's sentences are the ones it always had.
        self.root, self.toolkit.builds = self.root.with_name("project-own"), []
        designed, self.checks = self.checks, [self.reads("add-own", "add", "lib/add.c", compare="output"),
                                              self.reads("mul-own", "mul", "lib/mul.c")]
        plain = self.baseline()["validity"]["limitations"]
        self.assertEqual(plain, [PYTHONS, BOUNDED])
        self.assertEqual(self.toolkit.exports(self.root), [])
        # Beside Python source the record starts with Python's sentence, as it always did, and says the compiled
        # knockout after it, as the exception to "other languages are not assessed" that it is.
        self.root, self.checks = self.root.with_name("project-mixed"), designed
        self.with_python()
        mixed = self.baseline()["validity"]["limitations"]
        self.assertEqual(mixed, [PYTHONS, BOUNDED, validity.COMPILED + " " + validity.COMPILED_UNITS["cpp"]])
        self.assertTrue(mixed[2].startswith("Except for the compiled languages the job has a build shell for: the source files"))

    def test_whoever_follows_the_matrix_is_told_each_leaf_once_and_no_kill_is_left_to_confirm(self):
        self.with_python()
        told = []
        token = validity.PROGRESS.set(lambda **counts: told.append(dict(counts)))
        try:
            self.baseline(max_workers=1)
        finally:
            validity.PROGRESS.reset(token)
        staged = [item for item in told if item.get("pairs") == "declared"]
        self.assertEqual((staged[0]["leaves"], staged[0]["leaves_done"]), (3, 0))
        self.assertEqual([item["leaves_done"] for item in staged][-1], 3)
        self.assertEqual(sorted({item["leaves_done"] for item in staged}), [0, 1, 2, 3])  # none told twice
        self.assertEqual(staged[-1]["kills_to_confirm"], 0)
        self.assertEqual(max(item["kills_to_confirm"] for item in staged), 1)


if __name__ == "__main__":
    unittest.main()
