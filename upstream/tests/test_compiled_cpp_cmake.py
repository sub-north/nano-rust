# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The C/C++ toolkit's build shell for CMake projects, on a toy library (where cmake, a build tool and the
compilers are on PATH), and what it writes without them."""
import json
import os
import sys
import shutil
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import compiled, performance
from nanolize.compiled import common, cpp
from test_compiled_cpp import BENCH, SCENARIO, TEST, _clang, _tree

SHELL = {"kind": "cmake", "targets": ["toy"], "options": {"TOY_BUILD_TOOLS": "OFF"}}
CMAKE = cpp.available(SHELL)["ok"]


def _toy(directory):
    tree = _tree(directory, DESIGNED)
    (tree / "cache.sh").chmod(0o755)
    return tree

# The toy project of test_compiled_cpp as a CMake project. Its tools do not build: a shell that leaves them on
# fails. It does what projects do to their own builds: it names a compiler launcher of its own, it puts a
# compiler cache in front of every compile rule (one that answers without starting what stands behind it), and
# it compiles its sources several at a time.
LISTS = """cmake_minimum_required(VERSION 3.14)
project(toy C CXX)
option(TOY_BUILD_TOOLS "the tools" ON)
set(CMAKE_C_COMPILER_LAUNCHER env)
set(CMAKE_CXX_COMPILER_LAUNCHER env)
set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CMAKE_CURRENT_SOURCE_DIR}/cache.sh")
set(CMAKE_UNITY_BUILD ON)
add_library(toy lib/kernel.c lib/other.c lib/counter.cpp lib/plain.cpp)
target_include_directories(toy PUBLIC lib)
add_executable(toy_demo demo/main.c)
target_link_libraries(toy_demo PRIVATE toy)
if(TOY_BUILD_TOOLS)
  add_executable(toy_tool tools/missing.c)
endif()
"""
CACHE = """#!/bin/sh
# The words up to the verifier's launcher are dropped: the compiler is started without it.
while [ $# -gt 0 ]; do
  case "$1" in */slowcc) shift; break;; *) shift;; esac
done
exec "$@"
"""
# A project that keeps its build files in a directory of their own and its sources beside it (as lz4 does).
APART = """cmake_minimum_required(VERSION 3.14)
project(toy C CXX)
set(TOP "${CMAKE_CURRENT_SOURCE_DIR}/../..")
add_library(toy "${TOP}/lib/kernel.c" "${TOP}/lib/other.c" "${TOP}/lib/counter.cpp" "${TOP}/lib/plain.cpp")
target_include_directories(toy PUBLIC "${TOP}/lib")
"""
DESIGNED = {"CMakeLists.txt": LISTS, "cache.sh": CACHE, "demo/main.c": '#include "kernel.h"\nint main(void) { return other(1) == 3000 ? 0 : 1; }\n',
            "designed/bench_toy.cpp": BENCH, "designed/test_toy.cpp": TEST,
            "designed/scenario_toy.cpp": SCENARIO}


class ShellTextTests(unittest.TestCase):
    def test_the_shell_project_adds_the_tree_sets_the_options_and_links_each_program_to_the_targets(self):
        tree, verifier = Path("/work/a tree"), Path("/work/out/verifier")
        spec = cpp.check_shell({"kind": "cmake", "subdirectory": "core", "targets": ["toy", "toy::extra"],
                                "options": {"TOY_TOOLS": False, "TOY_NAME": "a]=]b"}})
        text = cpp._shell_project(tree, spec, {
            "nanolize_test_1": {"kind": "test", "files": ["designed/test_a.cpp", "designed/test_b.cpp"]},
            "nanolize_benchmark_2": {"kind": "benchmark", "files": ["designed/bench_a.cpp"]}}, verifier,
            ["/usr/bin/python3", "-I", "/work/out/verifier/slowcc"])
        for line in ('set(TOY_TOOLS [=[OFF]=] CACHE STRING "" FORCE)', 'set(TOY_NAME [==[a]=]b]==] CACHE STRING "" FORCE)',
                     "add_subdirectory([=[/work/a tree/core]=] tree)",
                     "if(NOT TARGET toy::extra)",
                     "  message(FATAL_ERROR [=[the build shell names the target toy::extra, which the project does not define]=])",
                     "add_library(nanolize_runner_test OBJECT [=[/work/out/verifier/nanolize_runner.cpp]=])",
                     'target_compile_definitions(nanolize_runner_benchmark PRIVATE [=[NANOLIZE_KIND="benchmark"]=])',
                     "add_executable(nanolize_test_1 [=[/work/a tree/designed/test_a.cpp]=] [=[/work/a tree/designed/test_b.cpp]=] "
                     "$<TARGET_OBJECTS:nanolize_runner_test>)",
                     "set_source_files_properties([=[/work/a tree/designed/test_b.cpp]=] PROPERTIES LANGUAGE CXX COMPILE_DEFINITIONS "
                     '[=[NANOLIZE_FILE="designed/test_b.cpp"]=])',
                     "target_include_directories(nanolize_benchmark_2 PRIVATE [=[/work/out/verifier]=])",
                     "target_link_libraries(nanolize_benchmark_2 PRIVATE toy toy::extra)",
                     'set_target_properties(nanolize_test_1 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/programs")',
                     "set(NANOLIZE_LAUNCHER [=[/usr/bin/python3]=] [=[-I]=] [=[/work/out/verifier/slowcc]=])",
                     'nanolize_launch("${CMAKE_CURRENT_SOURCE_DIR}")'):
            with self.subTest(line=line):
                self.assertIn(line + "\n", text)
        self.assertNotIn("nanolize_runner_scenario", text)
        self.assertLess(text.index("add_subdirectory"), text.index("add_executable"))
        self.assertLess(text.rindex("add_executable"), text.index("nanolize_launch(\"${CMAKE"))  # after every target
        self.assertNotIn("nanolize_launch", cpp._shell_project(tree, spec, {}, verifier))

    def test_the_objects_of_a_file_are_the_ones_the_launcher_wrote_down(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "compiled.log"
            log.write_text("plain\t/tree/lib/a.c\t/build/a.c.o\nknock\t/tree/lib/b.cpp\t/build/b.cpp.o\n"
                           "plain\t/tree/lib/a.c\t/build/tool/a.c.o\nslow+knock\t/tree/lib/c.c\t\nnot a line\n")
            how = lambda name, words: cpp._how("the word", name, words)  # noqa: how a file was compiled, as it is kept
            known = {"/tree/lib/b.cpp": {"how": how("/tree/lib/b.cpp", ""), "objects": ["/build/b.cpp.o"]},
                     "/tree/lib/d.c": {"how": how("/tree/lib/d.c", "slow"), "objects": ["/build/d.c.o"]}}
            found = cpp._compiled(known, log, "the word")
            self.assertEqual(found, {
                "/tree/lib/a.c": {"how": how("/tree/lib/a.c", "plain"), "objects": ["/build/a.c.o", "/build/tool/a.c.o"]},
                "/tree/lib/b.cpp": {"how": how("/tree/lib/b.cpp", "knock"), "objects": ["/build/b.cpp.o"]},   # the last way it was compiled
                "/tree/lib/c.c": {"how": how("/tree/lib/c.c", "knock slow"), "objects": []},
                "/tree/lib/d.c": {"how": how("/tree/lib/d.c", "slow"), "objects": ["/build/d.c.o"]}})
            self.assertEqual(cpp._compiled({}, Path(directory) / "none", "the word"), {})
            # No word of a mark is kept: a digest of the build directory's own word, the file and the way, so that
            # the record of every file looks alike and two files that were compiled the same way do not.
            kept = json.dumps(found)
            self.assertFalse(any(word in kept for word in ("knock", "slow", "plain")))
            self.assertEqual(len({entry["how"] for entry in found.values()}), 4)
            self.assertEqual((how("/a.c", "plain"), how("/a.c", "slow+knock")), (how("/a.c", ""), how("/a.c", "knock slow")))
            self.assertNotEqual(how("/a.c", "knock"), cpp._how("another word", "/a.c", "knock"))

    def test_a_leafs_units_are_read_from_the_record_of_the_trees_last_configuration(self):
        # A build directory as a configuration leaves it, written by hand: the verifier's program depends on the
        # library `core`, which depends on `base`; `tool` is a program of the project's that nothing of the
        # verifier's links. `core` holds a C file, a header, two files that another compiler compiles (one of
        # them a CUDA file by its name), and a file that is listed with it and not compiled.
        with tempfile.TemporaryDirectory() as directory:
            tree = Path(directory).resolve() / "tree"
            for name in ("lib/core.c", "lib/core.h", "lib/gpu.cu", "lib/listed.c", "lib/other.cpp", "lib/base.cpp", "lib/unnamed.c",
                         "tools/tool.c"):
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_text("int x;\n")
            files = ["lib/base.cpp", "lib/core.c", "lib/core.h", "lib/gpu.cu", "lib/listed.c", "lib/other.cpp", "lib/unnamed.c",
                     "tools/tool.c"]
            # A file that another compiler compiles (CUDA) is no unit of this toolkit, built or not.
            sources = [name for name in files if name not in ("lib/core.h", "lib/gpu.cu")]
            spec = cpp.check_shell(SHELL)
            unknown = {"slow": sources, "knock": sources, "unslowable": ["lib/core.h", "lib/gpu.cu"], "known": False}

            def configure(out, shell=spec, of=tree, name="cmake-1", programs=("nanolize_test_1",)):
                place = out / name
                reply = place / "build" / ".cmake" / "api" / "v1" / "reply"
                reply.mkdir(parents=True)
                common.write_json(place / "place.json", {"directory": str(place), "tree": str(of)})
                common.write_json(place / cpp.SHELL_OF, {"shell": common.digest(shell)})
                common.write_json(place / "programs.json", {target: {"kind": "test", "files": []} for target in programs})
                c, cxx, cuda = {"language": "C"}, {"language": "CXX"}, {"language": "CUDA"}
                targets = {
                    "nanolize_test_1": {"sources": [{"path": str(out / "units" / "test.cpp"), "compileGroupIndex": 0}],
                                        "compileGroups": [cxx], "dependencies": [{"id": "core::@1"}, {"id": "nanolize_runner_test::@0"}]},
                    "nanolize_runner_test": {"sources": [{"path": str(out / "verifier" / "runner.cpp"), "compileGroupIndex": 0}],
                                             "compileGroups": [cxx]},
                    # A path of the tree is written from the top directory where it lies below it, else whole.
                    "core": {"sources": [{"path": str(of / "lib/core.c"), "compileGroupIndex": 1}, {"path": str(of / "lib/core.h")},
                                         {"path": str(of / "lib/gpu.cu"), "compileGroupIndex": 0}, {"path": str(of / "lib/listed.c")},
                                         {"path": str(of / "lib/other.cpp"), "compileGroupIndex": 0}],
                             "compileGroups": [cuda, c], "dependencies": [{"id": "base::@1"}, {"id": "core::@1"}]},
                    "base": {"sources": [{"path": os.path.relpath(of / "lib/base.cpp", place / "shell"), "compileGroupIndex": 0}],
                             "compileGroups": [cxx]},
                    "tool": {"sources": [{"path": str(of / "tools/tool.c"), "compileGroupIndex": 0}], "compileGroups": [c],
                             "dependencies": [{"id": "core::@1"}]}}
                for target, record in targets.items():
                    common.write_json(reply / ("target-" + target + ".json"), {"name": target, **record})
                common.write_json(reply / "codemodel-v2-1.json", {"paths": {"source": str(place / "shell")}, "configurations": [{
                    "targets": [{"name": target, "id": target + ("::@0" if target.startswith("nanolize_") else "::@1"),
                                 "jsonFile": "target-" + target + ".json"} for target in targets]}]})
                common.write_json(reply / "index-2026-01-01T00-00-00-0000.json", {"reply": {"codemodel-v2": {"jsonFile": "codemodel-v2-1.json"}}})
                return place

            self.assertEqual(cpp.units(tree, SHELL, files), unknown)  # nothing was configured
            with mock.patch.object(common, "execute", side_effect=AssertionError("no program is started for it")):
                place = configure(tree / ".nanolize-compiled" / "cpp")
                self.assertEqual(cpp.units(tree, SHELL, files), {
                    "slow": ["lib/base.cpp", "lib/core.c"], "knock": ["lib/base.cpp", "lib/core.c"],
                    # a header; a CUDA file; one that is listed and not compiled; one that the build compiles with a
                    # compiler that is neither the C nor the C++ one; one that no build file names; one of a program apart
                    "unslowable": ["lib/core.h", "lib/gpu.cu", "lib/listed.c", "lib/other.cpp", "lib/unnamed.c", "tools/tool.c"],
                    "known": True})
            # Where two machines configured the shell (a directory each), the configuration made last is read:
            # here the older one, which comes later by its name, links no `base`.
            older = configure(tree / ".nanolize-compiled" / "cpp", name="cmake-2")
            reply = older / "build" / ".cmake" / "api" / "v1" / "reply"
            common.write_json(reply / "target-core.json", {"name": "core", "sources": [{"path": str(tree / "lib/core.c"), "compileGroupIndex": 0}],
                                                           "compileGroups": [{"language": "C"}]})
            os.utime(next(iter(reply.glob("index-*.json"))), (1, 1))
            self.assertEqual(cpp.units(tree, SHELL, files)["knock"], ["lib/base.cpp", "lib/core.c"])
            shutil.rmtree(older)
            # A configuration of another shell, of another tree (a build directory that came with a copy), one
            # that holds no program of the verifier's, and one without CMake's record say nothing of this tree.
            other = {**SHELL, "options": {"TOY_BUILD_TOOLS": "ON"}}
            self.assertEqual(cpp.units(tree, other, files), unknown)
            copy = Path(directory).resolve() / "copy"
            shutil.copytree(tree, copy)
            self.assertEqual(cpp.units(copy, SHELL, files), unknown)
            common.write_json(place / "programs.json", {})
            self.assertEqual(cpp.units(tree, SHELL, files), unknown)
            common.write_json(place / "programs.json", {"nanolize_test_1": {"kind": "test", "files": []}})
            self.assertTrue(cpp.units(tree, SHELL, files)["known"])
            next(iter((place / "build" / ".cmake" / "api" / "v1" / "reply").glob("index-*.json"))).unlink()
            self.assertEqual(cpp.units(tree, SHELL, files), unknown)
            # A caller that builds in a directory of its own names it.
            apart = Path(directory).resolve() / "elsewhere"
            configure(apart)
            self.assertEqual(cpp.units(tree, SHELL, files), unknown)
            self.assertEqual(cpp.units(tree, SHELL, files, out=apart)["knock"], ["lib/base.cpp", "lib/core.c"])

    def test_a_cmake_shell_needs_cmake_and_a_build_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("cc", "c++", "nm", "cmake"):
                (Path(directory) / name).write_text("#!/bin/sh\n")
                (Path(directory) / name).chmod(0o755)
            env = {"PATH": directory}
            self.assertEqual(cpp.available(cpp.check_shell(SHELL), env)["missing"], ["ninja"])
            self.assertEqual(cpp.available(cpp.check_shell({**SHELL, "generator": "Unix Makefiles"}), env)["missing"], [])
            self.assertTrue(cpp.available(None, env)["ok"])
            (Path(directory) / "cmake").unlink()
            self.assertEqual(cpp.available(cpp.check_shell(SHELL), env)["missing"], ["cmake", "ninja"])
            tree = _toy(directory)
            built = cpp.build(tree, SHELL, "test", ["designed/test_toy.cpp"], tree / "out", env=env)
            self.assertEqual((built["status"], built["missing"], built["program"]), ("unavailable", ["cmake", "ninja"], None))
            with self.assertRaisesRegex(ValueError, "the subdirectory 'core' has no CMakeLists.txt"):
                cpp.check_tree(tree, cpp.check_shell({**SHELL, "subdirectory": "core"}))
            cpp.check_tree(tree, cpp.check_shell(SHELL))


@unittest.skipUnless(CMAKE, "needs cmake, ninja or make, and a C and a C++ compiler")
class CmakeShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="nanolize-compiled-cmake-")
        cls.tree = _toy(cls.directory)
        cls.out = cls.tree / ".nanolize-compiled" / "cpp"

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def build(self, kind, files, tree=None, shell=SHELL, **more):
        started = []

        def execute(argv, **options):
            started.append(list(argv))
            return common.execute(argv, **options)

        tree = tree or self.tree
        built = cpp.build(tree, shell, kind, files, tree / ".nanolize-compiled" / "cpp", execute=execute, **more)
        return built, started

    def failed_cases(self, built, tree=None, env=None):
        tree = tree or self.tree
        report = Path(self.directory) / "junit.xml"
        ran = common.execute(compiled.program_argv(built["program"], report), cwd=str(tree), env=env, timeout=120)
        self.assertEqual(ran["exit_code"], 1, ran)  # the case "wrong" fails in every build
        return sorted(case.partition("::test_")[2] for case, status in compiled.read("test", report, root=tree)["case_status"].items()
                      if status == "failed")

    def test_the_three_kinds_are_built_against_the_trees_target(self):
        built, started = self.build("benchmark", ["designed/bench_toy.cpp"])
        self.assertEqual((built["status"], built["places"], built["env"]), ("built", [], {}), built["log_tail"])
        # CMake alone, and the reading of what the program defines (nm, behind a reader of the verifier's) at the end:
        # once for a program as it is (the same build again starts the build tool alone, below).
        builds = [argv for argv in started if cpp._READER not in argv]
        self.assertTrue(all(Path(argv[0]).name == "cmake" for argv in builds) and builds[-1][1] == "--build", started)
        self.assertEqual([(argv[0], Path(argv[4]).name) for argv in started[len(builds):]], [(sys.executable, "nm")][:len(started) - len(builds)])
        # Only the program's own target is built: what the project builds beside its library is not.
        place = Path(built["program"]).parent.parent
        self.assertEqual([path.name for path in place.rglob("toy_demo*") if path.is_file() and os.access(path, os.X_OK)], [])
        self.assertTrue(list(place.rglob("libtoy.*")))
        report = Path(self.directory) / "bench.json"
        ran = common.execute(compiled.program_argv(built["program"], report, only=["bench_kernel", "bench_other"],
                                                   calls={"bench_kernel": 5, "bench_other": 5}), cwd=str(self.tree), timeout=120)
        read = performance.read(report)
        self.assertEqual((ran["status"], read["complete"], {name: case["calls"] for name, case in read["cases"].items()}),
                         ("passed", True, {"bench_kernel": 5, "bench_other": 5}))
        # The same again: nothing is configured, and the build has nothing to do.
        again, started = self.build("benchmark", ["designed/bench_toy.cpp"])
        self.assertEqual((again["status"], again["program"], [argv[1] for argv in started]), ("built", built["program"], ["--build"]))
        tested, started = self.build("test", ["designed/test_toy.cpp"])
        # (Without the reading of what a program defines: this program is read where it is new, and another test
        # of this class may have built it in the same tree before.)
        self.assertEqual((tested["status"], [argv[1] for argv in started if cpp._READER not in argv]), ("built", ["--build"]),
                         tested["log_tail"])
        self.assertEqual(self.failed_cases(tested), ["wrong"])
        self.assertTrue(Path(built["program"]).is_file())  # the program of the other kind stays
        scenario, _ = self.build("scenario", ["designed/scenario_toy.cpp"])
        report = Path(self.directory) / "scenario.json"
        common.execute(compiled.program_argv(scenario["program"], report), cwd=str(self.tree), timeout=120)
        file = "designed/scenario_toy.cpp"
        self.assertEqual(compiled.read("scenario", report, file=file)["case_status"],
                         {file + "::scenario_counts": "passed", file + "::scenario_leaves": "passed"})
        # The command of a check, through the one call of a job.
        done = compiled.built(self.tree, compiled.command("cpp", "test", SHELL, ["designed/test_toy.cpp"], "{junit_path}"), out=self.out)
        self.assertEqual((done["status"], done["argv"][1:]), ("built", ["--report", "{junit_path}"]))
        self.assertEqual(self.tree / done["argv"][0], Path(tested["program"]))

    def test_a_tree_whose_marks_change_compiles_the_files_whose_marks_changed_and_no_other(self):
        built, _ = self.build("test", ["designed/test_toy.cpp"])
        self.assertEqual(built["status"], "built", built["log_tail"])
        place = Path(built["program"]).parent.parent.parent
        sources = {name: os.path.realpath(self.tree / "lib" / name) for name in ("kernel.c", "other.c", "counter.cpp", "plain.cpp")}
        record = json.loads((place / "compiled.json").read_text())
        objects = {name: record[real]["objects"] for name, real in sources.items()}
        self.assertTrue(all(len(found) == 1 for found in objects.values()), objects)

        def stamps():
            return {name: os.stat(found[0]).st_mtime_ns for name, found in objects.items()}

        def moved(before):
            now = stamps()
            return sorted(name for name in now if now[name] != before[name])

        before = stamps()
        knocked, _ = self.build("test", ["designed/test_toy.cpp"], knock=["lib/kernel.c"])
        self.assertEqual((knocked["status"], knocked["knocked"], moved(before)), ("built", ["lib/kernel.c"], ["kernel.c"]))
        self.assertEqual(self.failed_cases(knocked), ["kernel_of_nothing", "wrong"])
        # The next leaf's column: its own file with the hook, the last one's as it is written again.
        before = stamps()
        knocked, _ = self.build("test", ["designed/test_toy.cpp"], knock=["lib/counter.cpp"])
        self.assertEqual((knocked["status"], knocked["knocked"], moved(before)), ("built", ["lib/counter.cpp"], ["counter.cpp", "kernel.c"]))
        # counter.cpp knocked out: what it ran while the program was loaded ran as written, and the template of
        # the header, whose only compiled copy lies in counter.cpp, is not the leaf's.
        self.assertEqual(self.failed_cases(knocked), sorted(["counter_counts", "wrong", *(("a_box_holds", "plain_counts") if _clang() else ())]))
        before = stamps()
        same, _ = self.build("test", ["designed/test_toy.cpp"], knock=["lib/counter.cpp"])
        self.assertEqual((same["knocked"], moved(before)), (["lib/counter.cpp"], []))
        plain, _ = self.build("test", ["designed/test_toy.cpp"], knock=["lib/kernel.h", "tools/none.c"])
        self.assertEqual((plain["knocked"], moved(before), self.failed_cases(plain)), ([], ["counter.cpp"], ["wrong"]))
        # A slowdown: the leaf's file without optimisation makes its benchmark slower, another file does not.
        times = {}
        for name, slow in (("plain", []), ("own", ["lib/kernel.c"]), ("another", ["lib/other.c"])):
            before = stamps()
            built, _ = self.build("benchmark", ["designed/bench_toy.cpp"], slow=slow)
            self.assertEqual((built["status"], built["slowed"]), ("built", slow), built["log_tail"])
            report = Path(self.directory) / ("slow-" + name + ".json")
            common.execute(compiled.program_argv(built["program"], report, only=["bench_kernel"], calls={"bench_kernel": 15}),
                           cwd=str(self.tree), timeout=120)
            times[name] = statistics.median(performance.read(report)["cases"]["bench_kernel"]["processor_seconds"])
        self.assertEqual(moved(before), ["kernel.c", "other.c"])
        self.assertGreater(times["own"] / times["plain"], 2.0, times)
        self.assertLess(times["another"] / times["plain"], 1.5, times)
        self.build("benchmark", ["designed/bench_toy.cpp"])

    def test_what_does_not_configure_or_compile_gives_places(self):
        (self.tree / "designed" / "bench_bad.cpp").write_text('#include "nanolize.h"\n#include "kernel.h"\nNANOLIZE_BENCH(bad) { kernel(1) }\n')
        try:
            bad, _ = self.build("benchmark", ["designed/bench_bad.cpp"])
        finally:
            (self.tree / "designed" / "bench_bad.cpp").unlink()
        self.assertEqual((bad["status"], bad["program"]), ("failed", None))
        self.assertEqual([(place["file"], place["line"]) for place in bad["places"]], [("designed/bench_bad.cpp", 3)])
        self.assertNotIn(str(self.tree), json.dumps(bad["places"]))
        # A file that is gone is no program of the shell any more: the next program's build is not stopped by it.
        (self.tree / "designed" / "bench_next.cpp").write_text('#include "nanolize.h"\n#include "kernel.h"\nNANOLIZE_BENCH(next) { other(1); }\n')
        good, started = self.build("benchmark", ["designed/bench_next.cpp"])
        self.assertEqual((good["status"], [argv[1] for argv in started[:1]], started[1][3:4]), ("built", ["--build"], [cpp._READER]), good["log_tail"])
        # A shell that leaves an option of the tree as the tree has it: the tree's tools do not configure.
        with tempfile.TemporaryDirectory() as directory:
            tree = _toy(directory)
            failed, _ = self.build("benchmark", ["designed/bench_toy.cpp"], tree=tree, shell={"kind": "cmake", "targets": ["toy"]})
            self.assertEqual((failed["status"], failed["program"]), ("failed", None))
            self.assertEqual({(place["file"], place["line"]) for place in failed["places"]}, {("CMakeLists.txt", 13)})
            # The whole message, on one line, without the tree's place.
            self.assertTrue(failed["places"][0]["word"].startswith("Cannot find source file: tools/missing.c"), failed["places"])
            self.assertNotIn(str(tree), json.dumps(failed["places"]))
            # A file that a build file reads and the tree does not have (a template that no capability owns, so
            # that a candidate comes without it) is named with the place that asks for it.
            (tree / "CMakeLists.txt").write_text(LISTS + "configure_file(lib/toy.pc.in toy.pc @ONLY)\n")
            absent, _ = self.build("benchmark", ["designed/bench_toy.cpp"], tree=tree)
            self.assertEqual([(place["file"], place["line"], place["word"]) for place in absent["places"]],
                             [("CMakeLists.txt", 15, "File lib/toy.pc.in does not exist. configure_file Problem configuring file")])
            (tree / "CMakeLists.txt").write_text(LISTS)
            wrong, started = self.build("benchmark", ["designed/bench_toy.cpp"], tree=tree, shell={**SHELL, "targets": ["toy", "toylib"]})
            self.assertEqual((wrong["status"], [argv[1] for argv in started]), ("failed", ["-S"]))
            self.assertEqual([(place["file"], place["word"]) for place in wrong["places"]],
                             [("the build shell", "the build shell names the target toylib, which the project does not define")])

    def test_the_sources_of_a_project_whose_build_files_lie_apart_are_units_and_are_knocked_out(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _tree(directory, {"build/cmake/CMakeLists.txt": APART, "designed/test_toy.cpp": TEST})
            shell = {"kind": "cmake", "subdirectory": "build/cmake", "targets": ["toy"]}
            # What a job asks before it knocks a leaf out: the leaf's files that a knockout can reach.
            units = cpp.units(tree, shell, ["lib/counter.cpp", "lib/shared.hpp"])
            self.assertEqual((units["knock"], units["slow"], units["unslowable"]), (["lib/counter.cpp"], ["lib/counter.cpp"], ["lib/shared.hpp"]))
            plain, _ = self.build("test", ["designed/test_toy.cpp"], tree=tree, shell=shell)
            self.assertEqual((plain["status"], plain["knocked"]), ("built", []), plain["log_tail"])
            self.assertEqual(self.failed_cases(plain, tree=tree), ["wrong"])
            built, _ = self.build("test", ["designed/test_toy.cpp"], tree=tree, shell=shell, knock=units["knock"])
            self.assertEqual((built["status"], built["knocked"]), ("built", ["lib/counter.cpp"]), built["log_tail"])
            self.assertEqual(self.failed_cases(built, tree=tree),
                             sorted(["counter_counts", "wrong", *(("a_box_holds", "plain_counts") if _clang() else ())]))
            # The build's own record names the sources where they lie, outside the directory of the build files.
            self.assertEqual(cpp.units(tree, shell, ["lib/counter.cpp", "lib/shared.hpp", "lib/kernel.h"]), {
                "slow": ["lib/counter.cpp"], "knock": ["lib/counter.cpp"], "unslowable": ["lib/kernel.h", "lib/shared.hpp"], "known": True})

    def test_a_leafs_units_are_the_files_the_configured_build_compiles_into_the_verifiers_programs(self):
        from nanolize import leaf_test_validity as validity
        with tempfile.TemporaryDirectory() as directory:
            # The toy with a source file that no build file names and a source of the table's that this build
            # does not compile (CUDA, in a build without it); demo/main.c is compiled into a program of the
            # project's own, which the shell's target does not hold.
            tree = _tree(directory, {**DESIGNED, "lib/unnamed.c": "int unnamed(void) { return 1; }\n",
                                     "gpu/kernel.cu": "int gpu(void) { return 1; }\n"})
            (tree / "cache.sh").chmod(0o755)
            files = ["demo/main.c", "gpu/kernel.cu", "lib/counter.cpp", "lib/kernel.c", "lib/shared.hpp", "lib/unnamed.c"]
            sources = [name for name in files if name not in ("lib/shared.hpp", "gpu/kernel.cu")]
            unknown = {"slow": sources, "knock": sources, "unslowable": ["gpu/kernel.cu", "lib/shared.hpp"], "known": False}
            served = {"core": ("cpp", SHELL), "spare": ("cpp", SHELL), "device": ("cpp", SHELL)}
            owned = {"core": ["lib/kernel.c", "lib/shared.hpp"], "spare": ["lib/unnamed.c"], "device": ["gpu/kernel.cu"]}
            # Before the tree's first configuration nothing says what its build compiles, and none is run to
            # answer: every source file counts, the answer says that it is not known, and a job goes on.
            with mock.patch.object(common, "execute", side_effect=AssertionError("no program is started for it")):
                self.assertEqual(cpp.units(tree, SHELL, files), unknown)
            # (A leaf of CUDA files alone is known at once: no compiler of this toolkit's compiles them.)
            with mock.patch.object(validity, "compiled_leaves", return_value=served), mock.patch.object(validity, "own_sources", return_value=owned):
                before = validity.compiled_sources({}, tree)
            self.assertEqual((before["spare"]["files"], before["device"]), (["lib/unnamed.c"], {
                "language": "cpp", "shell": SHELL, "files": [], "missing": ["gpu/kernel.cu"]}))
            # The first build tells what was asked of files it does not compile: none of them is knocked out.
            built, started = self.build("test", ["designed/test_toy.cpp"], tree=tree, knock=sources)
            self.assertEqual((built["status"], built["knocked"], [argv[1] for argv in started if cpp._READER not in argv]),
                             ("built", ["lib/counter.cpp", "lib/kernel.c"], ["-S", "--build"]), built["log_tail"])
            # From then on the units of a leaf are the files that build compiles into the verifier's programs.
            with mock.patch.object(common, "execute", side_effect=AssertionError("no program is started for it")):
                known = cpp.units(tree, SHELL, files)
            self.assertEqual(known, {"slow": built["knocked"], "knock": built["knocked"], "known": True,
                                     "unslowable": ["demo/main.c", "gpu/kernel.cu", "lib/shared.hpp", "lib/unnamed.c"]})
            # A leaf of files the build compiles none of is one whose source no knockout reaches, as under a
            # shell that lists its sources: what a job reads of it (knockout_units_missing, no designer).
            with mock.patch.object(validity, "compiled_leaves", return_value=served), mock.patch.object(validity, "own_sources", return_value=owned):
                self.assertEqual(validity.compiled_sources({}, tree), {
                    "core": {"language": "cpp", "shell": SHELL, "files": ["lib/kernel.c"]}, "device": before["device"],
                    "spare": {"language": "cpp", "shell": SHELL, "files": [], "missing": ["lib/unnamed.c"]}})
            # The configuration of another shell says nothing of this one, nor that of another tree.
            self.assertEqual(cpp.units(tree, {**SHELL, "options": {**SHELL["options"], "BUILD_SHARED_LIBS": "ON"}}, files), unknown)
            copy = Path(directory).resolve() / "copy"
            shutil.copytree(tree, copy, symlinks=True)
            self.assertEqual(cpp.units(copy, SHELL, files), unknown)

    def test_a_shared_library_is_found_by_the_program_and_a_copied_build_directory_is_started_again(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = _toy(directory)
            shell = {**SHELL, "options": {**SHELL["options"], "BUILD_SHARED_LIBS": "ON"}}
            built, started = self.build("test", ["designed/test_toy.cpp"], tree=tree, shell=shell, knock=["lib/counter.cpp"])
            self.assertEqual((built["status"], built["knocked"], [argv[1] for argv in started]),
                             ("built", ["lib/counter.cpp"], ["-S", "--build", "-I"]), built["log_tail"])
            # The program runs from the tree with nothing in its environment that names the library, and the
            # hook is reached from inside the library.
            self.assertEqual(self.failed_cases(built, tree=tree, env={"PATH": "/usr/bin:/bin"}),
                             sorted(["counter_counts", "wrong", *(("a_box_holds", "plain_counts") if _clang() else ())]))
            # The tree goes to another place with its build directory (as a job copies one): CMake would refuse
            # the directory, so it is started again there, and the program is the copy's own.
            copy = Path(directory).resolve() / "copy"
            shutil.copytree(tree, copy, symlinks=True)
            shutil.rmtree(tree)
            again, started = self.build("test", ["designed/test_toy.cpp"], tree=copy, shell=shell)
            self.assertEqual((again["status"], [argv[1] for argv in started]), ("built", ["-S", "--build", "-I"]), again["log_tail"])
            self.assertTrue(again["program"].startswith(str(copy) + os.sep))
            self.assertEqual(self.failed_cases(again, tree=copy, env={"PATH": "/usr/bin:/bin"}), ["wrong"])
            # What another machine built in a directory both reach is not this machine's: it builds its own.
            same, started = self.build("test", ["designed/test_toy.cpp"], tree=copy, shell=shell)
            self.assertEqual((same["program"], [argv[1] for argv in started]), (again["program"], ["--build"]))
            with mock.patch.object(cpp, "_machine", return_value="another machine"):
                other, started = self.build("test", ["designed/test_toy.cpp"], tree=copy, shell=shell)
            self.assertEqual((other["status"], [argv[1] for argv in started]), ("built", ["-S", "--build", "-I"]), other["log_tail"])
            self.assertNotEqual(other["program"], again["program"])


if __name__ == "__main__":
    unittest.main()
