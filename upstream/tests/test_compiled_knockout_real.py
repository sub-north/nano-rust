# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout of a compiled leaf with the real toolkits (leaf_test_validity, nanolize.compiled): a toy C
project built by its ``sources`` shell and a toy Go module, each through a whole capture. A designed test
passes on the original, is killed with its own leaf knocked out and survives another leaf's knockout, and
the project's own check of the leaf keeps the pair it has without the toolkit.

Each class needs its toolchain on PATH and skips itself without it (a C and a C++ compiler; go; cargo)."""

from __future__ import annotations

import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import compiled, scenarios
from nanolize import leaf_test_validity as validity
from nanolize.capabilities import plan_capabilities
from nanolize.compiled import common, cpp, go, rust

from test_compiled_knockout import NO_KNOCKOUT

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 600, "strict": False, "max_workers": 2}


def rust_homes():
    """What a check of a Rust project names so that rustup's cargo can choose a toolchain, as the check's ``env``:
    the two homes the environment names, else the ones rustup has below the user's home directory where they are
    there (a stock machine names neither variable), and the toolchain where the environment names one. Where a
    sandbox program works, a check is confined and has a home directory of its own: one that names neither home
    finds no toolchain, and its build fails on the original before anything of the project is compiled. (The
    rule of the Rust fixture in test_compiled_design_job, and what a host writes for a Rust project.)"""
    homes = {}
    for name, default in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        found = os.environ.get(name) or (str(Path.home() / default) if (Path.home() / default).is_dir() else None)
        if found:
            homes[name] = found
    if os.environ.get("RUSTUP_TOOLCHAIN"):
        homes["RUSTUP_TOOLCHAIN"] = os.environ["RUSTUP_TOOLCHAIN"]
    return homes


class RealProject(unittest.TestCase):
    """A repository of ``FILES`` with the capabilities ``add`` and ``mul``, a designed test file for each and a
    check of the project's own that reads a file of ``add``."""

    LANGUAGE, SHELL, SHELLS, FILES, PATHS, TESTS, SCENARIOS, ENV = None, None, None, {}, {}, {}, {}, {}
    LEAVES_THINGS = ()  # the leaves whose designed test leaves something in the tree it runs in

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "project"
        for name, text in self.FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Knock compiled leaves out",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True, "paths": self.PATHS.get("app", [])},
                {"id": "add", "label": "Add", "parent": "app", "required": True, "paths": self.PATHS["add"]},
                {"id": "mul", "label": "Mul", "parent": "app", "paths": self.PATHS["mul"]}],
            "checks": [
                *({"name": "contract-" + leaf, "capabilities": [leaf], "inputs": [file],
                   "argv": compiled.command(self.LANGUAGE, "test", self.SHELL, [file], "{junit_path}"),
                   **({"env": self.ENV} if self.ENV else {})}
                  for leaf, file in self.TESTS.items()),
                *({"name": "scenario-" + leaf, "capabilities": [leaf], "inputs": [file], "scenario": True, "compare": "output",
                   "argv": compiled.command(self.LANGUAGE, "scenario", self.SHELL, [file], scenarios.REPORT),
                   **({"env": self.ENV} if self.ENV else {})}
                  for leaf, file in self.SCENARIOS.items()),
                {"name": "add-own", "capabilities": ["add"], "argv": [
                    sys.executable, "-B", "-c", "import pathlib; assert pathlib.Path(%r).read_text()" % self.PATHS["add"][0]]}]}

    def baseline(self, **policy):
        plan = plan_capabilities(self.root, {**self.manifest, **({"build_shells": self.SHELLS} if self.SHELLS else {})},
                                 excluded=[])
        return scoped.capture_capability_baseline(self.root, plan, allow_execution=True,
                                                  check_validation={**POLICY, "knockout_scope": "all", **policy})

    def judged(self, cases):
        """One capture under the scope "all": the designed tests against both leaves, the project's own check
        against its leaf. ``cases``: the cases each leaf's knockout fails, by leaf."""
        made, kept, built = [], validity._Kept, compiled.built
        self.builds = []  # (the tree's name, the designed file, the tree's marks, how many programs the build started)

        class Counted(kept):
            def __init__(self, *arguments, **options):
                super().__init__(*arguments, **options)
                made.append(self)

        def counting(tree, argv, **options):
            begun, inner = [], options.get("execute") or common.execute

            def execute(words, **more):
                begun.append(words[0])
                return inner(words, **more)

            found = built(tree, argv, **{**options, "execute": execute})
            self.builds.append((Path(tree).name, compiled.parse_command(argv)["files"][0],
                                tuple(compiled.marked(tree, self.LANGUAGE)["knock"]), len(begun)))
            return found

        with patch.object(validity, "_Kept", Counted), patch.object(compiled, "built", counting):
            baseline = self.baseline()
        found = baseline["validity"]
        self.assertEqual({name: item["baseline_passed"] for name, item in found["checks"].items()},
                         {"contract-add": True, "contract-mul": True, "add-own": True,
                          **{"scenario-" + leaf: True for leaf in self.SCENARIOS}}, baseline["issues"])
        matrix = found["matrix"]
        for leaf, other in (("add", "mul"), ("mul", "add")):
            # (A check that leaves something in the tree says so on each of its pairs: the export was put back.)
            said = {"put_back": True} if leaf in self.LEAVES_THINGS else {}
            self.assertEqual(matrix["contract-" + leaf][leaf],
                             {"outcome": "killed", "kill_kind": "behavior",
                              "failed_cases": [self.TESTS[leaf] + "::" + case for case in cases[leaf]], **said}, leaf)
            self.assertEqual(matrix["contract-" + leaf][other], {"outcome": "survived", **said}, leaf)
        # The project's own check is not reached by the toolkit's knockout: the pair it always had, and no export.
        self.assertEqual(matrix["add-own"]["add"], {**NO_KNOCKOUT, "nothing_to_knock_out": True})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {
            leaf: sorted([*(["add-own"] if leaf == "add" else []), "contract-" + leaf,
                          *(["scenario-" + leaf] if leaf in self.SCENARIOS else [])]) for leaf in ("add", "mul")})
        self.assertEqual(baseline["leaf_coverage"]["missing"], [])
        # One export for the language, made once, for the control, four knocked runs and two second runs.
        self.assertEqual([(item.language, item.exports) for item in made], [(self.LANGUAGE, 1)])
        self.assertEqual(found["limitations"][0], " ".join(
            [validity.COMPILED_FIRST, validity.COMPILED_UNITS[self.LANGUAGE], validity.COMPILED_REST]))
        self.assertEqual(len(found["limitations"]), 2)
        return baseline


@unittest.skipUnless(cpp.available()["ok"], "needs a C and a C++ compiler")
class CTests(RealProject):
    LANGUAGE = "cpp"
    SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "std": "c11"}
    SHELLS = {"cpp": SHELL}
    PATHS = {"app": ["lib/toy.h"], "add": ["lib/add.c"], "mul": ["lib/mul.c"]}
    TESTS = {"add": "tests/nanolize_contracts/add/test_add.cpp", "mul": "tests/nanolize_contracts/mul/test_mul.cpp"}
    SCENARIOS = {"add": "tests/nanolize_contracts/add/scenario_add.cpp"}
    LEAVES_THINGS = ("add",)
    FILES = {
        SCENARIOS["add"]: "#include \"nanolize.h\"\n#include \"toy.h\"\n#include <string>\n\n"
                          "// What the sum of two numbers shows.\nNANOLIZE_SCENARIO(sums) { return std::to_string(add(2, 3)); }\n\n"
                          "// It enters nothing of the leaf.\nNANOLIZE_SCENARIO(constant) { return std::string(\"fixed\"); }\n",
        "lib/toy.h": "#ifdef __cplusplus\nextern \"C\" {\n#endif\nint add(int a, int b);\nint mul(int a, int b);\n"
                     "#ifdef __cplusplus\n}\n#endif\n",
        "lib/add.c": "#include \"toy.h\"\nint add(int a, int b) { return a + b; }\n",
        "lib/mul.c": "#include \"toy.h\"\nint mul(int a, int b) { return a * b; }\n",
        # (The first case leaves a scratch file behind in every run, as a test does that ends where it enters its leaf.)
        TESTS["add"]: "#include \"nanolize.h\"\n#include \"toy.h\"\n#include <cstdio>\n\n"
                      "// Two numbers are added.\nNANOLIZE_TEST(adds) {\n"
                      "    FILE *left = fopen(\"scratch.dat\", \"w\");\n    if (left) { fputs(\"x\", left); fclose(left); }\n"
                      "    NANOLIZE_CHECK(add(2, 3) == 5);\n}\n\n"
                      "// It enters nothing of the leaf.\nNANOLIZE_TEST(constant) { NANOLIZE_CHECK(1 + 1 == 2); }\n",
        TESTS["mul"]: "#include \"nanolize.h\"\n#include \"toy.h\"\n\n"
                      "// Two numbers are multiplied.\nNANOLIZE_TEST(multiplies) { NANOLIZE_CHECK(mul(2, 3) == 6); }\n",
    }

    def test_a_designed_c_test_is_killed_by_its_own_leaf_alone_and_the_project_s_check_keeps_its_pair(self):
        baseline = self.judged({"add": ["test_adds"], "mul": ["test_multiplies"]})
        self.assertEqual((self.root / "lib/add.c").read_text(), self.FILES["lib/add.c"])  # no source was rewritten
        # A scenario file of the leaf in the same matrix: the case that enters the leaf ends otherwise than the
        # original's recording says, which is a kill by behavior; the other case shows what it showed. Against the
        # other leaf's knockout the scenarios show what they showed.
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["scenario-add"], {
            "add": {"outcome": "killed", "kill_kind": "behavior", "failed_cases": [self.SCENARIOS["add"] + "::scenario_sums"]},
            "mul": {"outcome": "survived"}})
        # The export is put back after every run (the scratch file the first case left is removed each time), and
        # the build stays incremental over it: the second run of a kill, with the same marks, compiles nothing, and
        # no knocked build compiles as much as the first build of the export did.
        kept = [item for item in self.builds if item[0].startswith("kept-")]
        again = [count for position, (_, file, marks, count) in enumerate(kept)
                 if marks and (file, marks) in {item[1:3] for item in kept[:position]}]
        self.assertEqual((again, len(again)), ([0, 0, 0], 3), kept)  # the two kills of the first leaf, the kill of the second
        self.assertLess(max(count for _, _, marks, count in kept if marks), kept[0][3], kept)


@unittest.skipUnless(cpp.available({"kind": "cmake"})["ok"] and (shutil.which("ninja") or shutil.which("make")),
                     "needs a C and a C++ compiler, cmake and ninja or make")
class CMakeTests(RealProject):
    """The same toy project as a CMake project: the shell names the library's target, and CMake compiles the leaf's
    file changed through the verifier's launcher."""
    LANGUAGE = "cpp"
    SHELL = {"kind": "cmake", "targets": ["toy"]}
    SHELLS = {"cpp": SHELL}
    PATHS, TESTS, LEAVES_THINGS = CTests.PATHS, CTests.TESTS, CTests.LEAVES_THINGS
    FILES = {**{name: text for name, text in CTests.FILES.items() if "scenario_" not in name},
             "CMakeLists.txt": "cmake_minimum_required(VERSION 3.14)\nproject(toy C)\n"
                               "add_library(toy lib/add.c lib/mul.c)\ntarget_include_directories(toy PUBLIC lib)\n"}

    def test_a_designed_test_of_a_cmake_project_is_killed_by_its_own_leaf_alone(self):
        self.judged({"add": ["test_adds"], "mul": ["test_multiplies"]})
        self.assertEqual((self.root / "lib/add.c").read_text(), self.FILES["lib/add.c"])


@unittest.skipUnless(shutil.which("go") and "execute" in inspect.signature(go.build).parameters, "needs go")
class GoTests(RealProject):
    LANGUAGE = "go"
    SHELL = {"module": "example.com/toy", "path": "."}
    SHELLS = None  # the toolkit reads the shell from go.mod
    PATHS = {"add": ["calc/add.go"], "mul": ["calc/mul.go"]}
    TESTS = {"add": "tests/nanolize_contracts/add/add_test.go", "mul": "tests/nanolize_contracts/mul/mul_test.go"}
    FILES = {
        "go.mod": "module example.com/toy\n\ngo 1.21\n",
        "calc/add.go": "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
        "calc/mul.go": "package calc\n\nfunc Mul(a, b int) int { return a * b }\n",
        TESTS["add"]: "//go:build nanolize\n\npackage add_test\n\nimport (\n\t\"testing\"\n\n\t\"example.com/toy/calc\"\n)\n\n"
                      "func TestAdds(t *testing.T) {\n\tif calc.Add(2, 3) != 5 {\n\t\tt.Fatal(\"wrong sum\")\n\t}\n}\n\n"
                      "func TestConstant(t *testing.T) {\n\tif 1+1 != 2 {\n\t\tt.Fatal(\"wrong\")\n\t}\n}\n",
        TESTS["mul"]: "//go:build nanolize\n\npackage mul_test\n\nimport (\n\t\"testing\"\n\n\t\"example.com/toy/calc\"\n)\n\n"
                      "func TestMultiplies(t *testing.T) {\n\tif calc.Mul(2, 3) != 6 {\n\t\tt.Fatal(\"wrong product\")\n\t}\n}\n",
    }

    def test_a_designed_go_test_is_killed_by_its_own_file_alone_and_the_project_s_check_keeps_its_pair(self):
        # Two leaves in one package, a file each: the knockout is by file, finer than the package.
        self.judged({"add": ["TestAdds"], "mul": ["TestMultiplies"]})
        self.assertEqual((self.root / "calc/add.go").read_text(), self.FILES["calc/add.go"])


@unittest.skipUnless(rust.available()["ok"], "needs cargo and rustc")
class RustTests(RealProject):
    LANGUAGE = "rust"
    SHELL = {"crate": "toy", "path": ".", "features": []}
    SHELLS = None  # the toolkit reads the shell from Cargo.toml
    # Where the toolchain is one of rustup's, a check names where it lies, as a host's check of a Rust project does:
    # also on a machine whose environment names neither home, where a confined check would not find them.
    ENV = rust_homes()
    PATHS = {"app": ["src/lib.rs"], "add": ["src/add.rs"], "mul": ["src/mul.rs"]}
    TESTS = {"add": "tests/nanolize_contracts/add/test_add.rs", "mul": "tests/nanolize_contracts/mul/test_mul.rs"}
    FILES = {
        "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": "pub mod add;\npub mod mul;\n",
        "src/add.rs": "pub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n",
        "src/mul.rs": "pub fn mul(a: i64, b: i64) -> i64 {\n    a * b\n}\n",
        TESTS["add"]: "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n"
                      "        // Two numbers are added.\n        (\"adds\", || assert_eq!(toy::add::add(2, 3), 5)),\n"
                      "        // It enters nothing of the leaf.\n        (\"constant\", || assert_eq!(1 + 1, 2)),\n    ]\n}\n",
        TESTS["mul"]: "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n"
                      "        // Two numbers are multiplied.\n        (\"multiplies\", || assert_eq!(toy::mul::mul(2, 3), 6)),\n    ]\n}\n",
    }

    def test_a_designed_rust_test_is_killed_by_its_own_file_alone_and_the_project_s_check_keeps_its_pair(self):
        # Two leaves in one crate, a file each: the knockout is by file, finer than the crate.
        self.judged({"add": ["test_adds"], "mul": ["test_multiplies"]})
        self.assertEqual((self.root / "src/add.rs").read_text(), self.FILES["src/add.rs"])


if __name__ == "__main__":
    unittest.main()
