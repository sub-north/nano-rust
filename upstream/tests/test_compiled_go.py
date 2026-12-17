# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Go toolkit of the compiled generators (nanolize.compiled.go): the build shell, the three
programs and their reports, the slowdown and the knockout by file.

The tests that build need ``go`` on PATH and skip where it is not there. They share one build
cache, so that the standard library is compiled once.
"""
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import leaf_test_validity, performance, scenarios
from nanolize.compiled import common, go

GO = shutil.which("go")
SHARED = None  # the build cache and the module path of every build of this module's tests

# Two files of one package. alpha.go initialises twice (a package variable and an init): both run
# before any case, armed or not.
ALPHA = """package toy

var table = build()

var ready bool

func init() { ready = len(table) == 4 }

func build() []int { return []int{1, 2, 3, 4} }

func step(value int) int { return value*31 + table[value&3] }

// Sum is the workload: a loop of small calls, which a build without inlining pays for.
func Sum(count int) int {
	total := 0
	for index := 0; index < count; index++ {
		total += step(index) & 7
	}
	return total
}

// Ready says that the package's initialisation ran.
func Ready() bool { return ready }
"""
BETA = """package toy

import "strings"

// Join puts the parts together.
func Join(parts []string) string { return strings.Join(parts, "-") }
"""
BENCH = """//go:build nanolize

// The toy's workloads.
package bench_toy

import (
	"fmt"
	"nanolize"

	"example.com/toy"
)

var sink int

func init() {
	// Summing three million numbers.
	// claim: sum-speed
	nanolize.Bench("sum", func() {
		fmt.Println("a workload's own output goes nowhere")
		sink += toy.Sum(3000000)
	})
	nanolize.Bench("join", func() { sink += len(toy.Join([]string{"a", "b"})) })
	nanolize.Bench("breaks", func() { panic("this workload does not run") })
}
"""
TEST = """//go:build nanolize

package toy_test

import (
	"testing"

	"example.com/toy"
)

var started = toy.Sum(3) // a package variable of the test file: initialised before the knockout is armed

// The sum of the first four steps.
func TestSum(t *testing.T) {
	if toy.Sum(4) != 4 || !toy.Ready() {
		t.Fatalf("got %d, ready %v", toy.Sum(4), toy.Ready())
	}
}

func TestJoin(t *testing.T) {
	if toy.Join([]string{"a", "b"}) != "a-b" {
		t.Fatal("not joined")
	}
}

func TestSkipped(t *testing.T) { t.Skip("nothing to see") }
"""
SCENARIO = """//go:build nanolize

package scenario_toy

import (
	"fmt"
	"nanolize"
	"os"
	"strings"
	"time"

	"example.com/toy"
)

func init() {
	nanolize.Scenario("joined", func() string {
		directory, _ := os.Getwd()
		fmt.Println("in", directory)
		fmt.Fprintln(os.Stderr, "a warning")
		return toy.Join([]string{"x", "y"})
	})
	nanolize.Scenario("panics", func() string { panic("no such part") })
	nanolize.Scenario("exits", func() string { os.Exit(7); return "" })
	nanolize.Scenario("leaves", func() string { os.Exit(0); return "never given back" })
	nanolize.Scenario("long", func() string { return strings.Repeat("ab", 10000) })
	nanolize.Scenario("bytes", func() string { os.Stdout.Write([]byte{'a', 0xff, 'b'}); return "" })
	nanolize.Scenario("sums", func() string { return fmt.Sprint(toy.Sum(4)) })
	nanolize.Scenario("elsewhere", func() string {
		go func() { panic("in another goroutine") }()
		time.Sleep(10 * time.Second)
		return "not reached"
	})
}
"""


def setUpModule():
    global SHARED
    if GO is not None:
        SHARED = tempfile.mkdtemp(prefix="nanolize-go-tests-")


def tearDownModule():
    if SHARED is not None:
        # The module cache is written read-only: made writable before it goes.
        for folder, _, names in os.walk(SHARED):
            os.chmod(folder, 0o755)
        shutil.rmtree(SHARED, ignore_errors=True)


def environment():
    return {**os.environ, "GOCACHE": os.path.join(SHARED, "cache"), "GOPATH": os.path.join(SHARED, "path")}


def directly(base):
    """The environment of a go command a test starts itself (not through the toolkit): with a temporary directory
    of its own below ``base``, as the toolkit gives its builds one, so that nothing of it is in the system's."""
    own = Path(base) / "go-tmp"
    own.mkdir(exist_ok=True)
    return {**environment(), "GOFLAGS": "-mod=mod", "GOWORK": "off", "GOTMPDIR": str(own)}


def limited():
    """A program that was built from designed files runs under a limit of processes."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    wanted = 4096 if hard == resource.RLIM_INFINITY else min(4096, hard)
    resource.setrlimit(resource.RLIMIT_NPROC, (wanted, hard))


def run(program, *arguments, cwd, env=None):
    return subprocess.run([str(program), *arguments], cwd=str(cwd), env=env or environment(), capture_output=True,
                          text=True, timeout=120, preexec_fn=limited)


def toy(base):
    """The toy module below ``base`` and its designed files, which lie in a directory of the tree
    that Go's own build of the tree passes over (its name begins with a dot)."""
    tree = Path(base) / "tree"
    for name, text in (("go.mod", "module example.com/toy\n\ngo 1.21\n"), ("alpha.go", ALPHA), ("beta.go", BETA),
                       (".designed/bench_toy.go", BENCH), (".designed/toy_test.go", TEST),
                       (".designed/scenario_toy.go", SCENARIO)):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    return tree


class ShellTests(unittest.TestCase):
    """What needs no compiler: the shell's description, the units of a leaf, what is on PATH."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = toy(temporary.name)

    def test_the_default_shell_is_read_from_go_mod_and_a_tree_without_one_has_none(self):
        self.assertEqual(go.default_shell(self.tree), {"module": "example.com/toy", "path": "."})
        (self.tree / "go.mod").write_text("// module of.a/comment\nmodule \"quoted.example/m\" // its path\n")
        self.assertEqual(go.default_shell(self.tree), {"module": "quoted.example/m", "path": "."})
        (self.tree / "go.mod").unlink()
        self.assertIsNone(go.default_shell(self.tree))

    def test_a_shell_is_normalized_and_a_wrong_one_is_refused_with_what_is_wrong(self):
        self.assertEqual(go.check_shell({"module": "example.com/toy"}), {"module": "example.com/toy", "path": "."})
        self.assertEqual(go.check_shell({"module": "example.com/toy", "path": "sub/"})["path"], "sub")
        for wrong, said in (([], "must be an object"), ({"module": "example.com/toy", "crate": "x"}, "does not know: crate"),
                            ({"path": "."}, "module must be"), ({"module": "has space"}, "module must be"),
                            ({"module": "example.com/toy", "path": "../out"}, "inside the tree"),
                            ({"module": "example.com/toy", "path": "/abs"}, "inside the tree"),
                            ({"module": "example.com/toy", "path": 3}, "path must be")):
            with self.assertRaisesRegex(ValueError, said):
                go.check_shell(wrong)

    def test_the_units_of_a_leaf_are_its_files_that_hold_a_function_body(self):
        spec = go.default_shell(self.tree)
        for name, text in (("inner/deep.go", "package inner\n\nvar Deep = func() int { return 1 }\n"), ("alpha_test.go", "package toy\n"),
                           ("fast_amd64.s", "// assembly\n"), ("doc.go", "// Package toy.\npackage toy\n\nconst Limit = 3\n"),
                           ("stub.go", "package toy\n\nfunc add(a, b int) int\n"),
                           ("bridge.go", "package toy\n\n// #include <stdlib.h>\nimport \"C\"\n\nfunc viaC() {}\n"),
                           ("testdata/t.go", "package t\n\nfunc T() {}\n")):
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text(text)
        found = go.units(self.tree, spec, ["alpha.go", "beta.go", "inner/deep.go", "fast_amd64.s", "alpha_test.go", "gone.go", "doc.go",
                                           "stub.go", "bridge.go", "testdata/t.go", "README.md"])
        # One leaf of two is told from the other in the same package: a file is a unit.
        self.assertEqual(found["slow"], ["alpha.go", "beta.go", "inner/deep.go"])
        self.assertEqual(found["knock"], ["alpha.go", "beta.go", "bridge.go", "doc.go", "inner/deep.go", "stub.go", "testdata/t.go"])
        self.assertEqual(found["reasons"], {"fast_amd64.s": "assembly", "doc.go": "no function body", "stub.go": "no function body",
                                            "bridge.go": "cgo", "testdata/t.go": "no package of the shell's module"})
        self.assertEqual(found["unslowable"], sorted(found["reasons"]))
        self.assertEqual(go.units(self.tree, spec, ["alpha.go"])["slow"], ["alpha.go"])
        # The older tool, whole packages without optimisation: only for a leaf that owns all of a package's files.
        self.assertEqual(go.unoptimisable(self.tree, spec, ["alpha.go", "beta.go", "doc.go", "stub.go", "bridge.go", "inner/deep.go"]),
                         ["example.com/toy", "example.com/toy/inner"])
        self.assertEqual(go.unoptimisable(self.tree, spec, ["alpha.go", "inner/deep.go"]), ["example.com/toy/inner"])
        # A file outside the shell's module is no file the verifier's package can be reached from.
        outside = go.units(self.tree, {"module": "example.com/toy", "path": "inner"}, ["alpha.go", "inner/deep.go"])
        self.assertEqual((outside["slow"], outside["reasons"]), (["inner/deep.go"], {"alpha.go": "no package of the shell's module"}))

    def test_the_cases_of_a_designed_file_are_read_from_its_text_with_their_sentences(self):
        self.assertEqual(go.cases("benchmark", BENCH), [
            {"name": "bench_sum", "sentence": "Summing three million numbers.\nclaim: sum-speed", "line": 18},
            {"name": "bench_join", "sentence": "", "line": 22}, {"name": "bench_breaks", "sentence": "", "line": 23}])
        self.assertEqual(go.cases("test", TEST), [{"name": "TestSum", "sentence": "The sum of the first four steps.", "line": 14},
                                                  {"name": "TestJoin", "sentence": "", "line": 20},
                                                  {"name": "TestSkipped", "sentence": "", "line": 26}])
        self.assertEqual([case["name"] for case in go.cases("scenario", SCENARIO)][:3],
                         ["scenario_joined", "scenario_panics", "scenario_exits"])
        self.assertEqual(go.cases("scenario", BENCH), [])  # another kind's registrations are none of this kind
        # What only reads like a registration is none: in a comment, in a string, a test helper, a method.
        tricky = ("//go:build nanolize\n\npackage tricky\n\nimport \"nanolize\"\n\n"
                  "// nanolize.Bench(\"in_a_comment\", nil)\nvar text = `nanolize.Bench(\"in_a_raw_string\", nil)`\n"
                  "var other = \"nanolize.Bench(\\\"in_a_string\\\", nil)\"\n/* nanolize.Bench(\"in_a_block\", nil) */\n"
                  "func init() {\n\t// The real one.\n\n\tnanolize.Bench(\n\t\t\"real\", func() {})\n\tnanolize.Bench(name(), func() {})\n}\n")
        self.assertEqual(go.cases("benchmark", tricky), [{"name": "bench_real", "sentence": "", "line": 14}])  # a blank line parts the comment
        helpers = ("//go:build nanolize\n\npackage x\n\nimport \"testing\"\n\nfunc Testing(t *testing.T) {}\nfunc Testhelper(t *testing.T) {}\n"
                   "func TestMain(m *testing.M) {}\nfunc (s suite) TestMethod(t *testing.T) {}\nfunc Test(t *testing.T) {}\n"
                   "func Test_under(t *testing.T) {}\n")
        # Go's own rule: Test, then no lower-case letter; a method and TestMain are no tests.
        self.assertEqual([case["name"] for case in go.cases("test", helpers)], ["Test", "Test_under"])
        with self.assertRaisesRegex(ValueError, "kind must be"):
            go.cases("bench", BENCH)

    def test_a_designed_file_is_refused_before_any_build_for_what_it_must_not_be_or_do(self):
        for kind, text in (("benchmark", BENCH), ("test", TEST), ("scenario", SCENARIO)):
            self.assertEqual(go.check_file(kind, text), [], kind)
        refused = lambda kind, text, said: self.assertTrue(any(said in reason for reason in go.check_file(kind, text)),
                                                           (said, go.check_file(kind, text)))
        refused("benchmark", BENCH.replace("//go:build nanolize\n", ""), "Its first line is not `//go:build nanolize`")
        refused("benchmark", BENCH.replace("package bench_toy", "package main"), "It is a package main")
        refused("benchmark", BENCH + "\nfunc main() {}\n", "It defines a function main")
        refused("scenario", BENCH, "It registers no scenario")
        refused("test", BENCH, "It registers no test")
        refused("benchmark", BENCH.replace('nanolize.Bench("join"', "nanolize.Bench(joined"), "no plain string literal")
        refused("benchmark", BENCH.replace('"join"', '"sum"'), "The name 'sum' is registered twice")
        refused("benchmark", BENCH.replace('"join"', '"not a name"'), "The name 'not a name' is no identifier")
        refused("test", TEST.replace('"testing"', '"os/exec"\n\t"testing"'), "It starts a process")
        refused("test", TEST.replace('"testing"', '"net/http"\n\t"testing"'), "It opens a socket (net/http)")
        refused("test", TEST + "\nfunc TestEnv(t *testing.T) { os.Clearenv() }\n", "clears the environment")
        refused("scenario", SCENARIO.replace('"a warning"', '"NANOLIZE_ARMED"'), "It names the knockout's switch")
        # A registration that is commented out, or quoted in a string, is none: nothing is held against the file.
        self.assertEqual(go.check_file("benchmark", BENCH + "// nanolize.Bench(old, nil)\nvar text = `nanolize.Bench(name(), nil)`\n"), [])
        # A package that only reads and writes texts is no socket, and a word in a comment is no import.
        self.assertEqual(go.check_file("test", TEST.replace('"testing"', '"net/url"\n\t"testing"') + "// import \"os/exec\"\n"), [])

    def test_what_is_on_path_is_said_and_a_build_without_go_is_unavailable(self):
        nowhere = {"PATH": str(self.tree)}
        self.assertEqual(go.available(nowhere), {"ok": False, "programs": {}, "missing": ["go"]})
        built = go.build(self.tree, go.default_shell(self.tree), "benchmark", [".designed/bench_toy.go"],
                         self.tree.parent / "out", env=nowhere)
        self.assertEqual((built["status"], built["program"]), ("unavailable", None))
        with self.assertRaisesRegex(ValueError, "kind must be"):
            go.build(self.tree, go.default_shell(self.tree), "bench", [".designed/bench_toy.go"], self.tree.parent / "out")


@unittest.skipIf(GO is None, "go is not on PATH")
class BuiltTests(unittest.TestCase):
    """One toy module, built once for each kind and arm; the tests read what the programs wrote."""

    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp(prefix="nanolize-go-toy-"))
        cls.addClassCleanup(shutil.rmtree, str(cls.base), True)
        cls.tree = toy(cls.base)
        cls.spec = go.default_shell(cls.tree)
        cls.built = {}

    def build(self, kind, label="plain", **more):
        """The program of one kind and arm, built once for the class."""
        key = (kind, label)
        if key not in self.built:
            name = {"benchmark": "bench_toy.go", "test": "toy_test.go", "scenario": "scenario_toy.go"}[kind]
            self.built[key] = go.build(self.tree, self.spec, kind, [".designed/" + name], self.base / ("out-%s-%s" % key),
                                       env=environment(), **more)
        result = self.built[key]
        self.assertEqual(result["status"], "built", result["log_tail"])
        return result

    def report(self, kind, label="plain", *arguments, **more):
        program = self.build(kind, label, **more)["program"]
        path = self.base / ("report-%s-%s-%d" % (kind, label, len(list(self.base.glob("report-*")))))
        done = run(program, "--report", str(path), *arguments, cwd=self.tree)
        return done, path

    def test_a_benchmark_report_is_the_python_runners_and_its_reader_takes_it(self):
        done, path = self.report("benchmark", "plain", "--calls", json.dumps({"bench_sum": 7}))
        self.assertEqual((done.returncode, done.stdout), (1, ""))  # one workload panicked; a workload's output goes nowhere
        self.assertIn("bench_breaks panicked: this workload does not run", done.stderr)
        written = json.loads(path.read_text())
        self.assertEqual((written["schema_version"], written["loaded"], written["complete"]), (1, True, True))
        self.assertEqual([case["name"] for case in written["cases"]], ["bench_sum", "bench_join", "bench_breaks"])
        timed, fixed, broken = written["cases"]
        self.assertEqual(set(timed), {"name", "calls", "seconds", "processor_seconds", "first_seconds"})
        self.assertEqual((timed["calls"], len(timed["seconds"]), len(timed["processor_seconds"])), (7, 7, 7))
        self.assertTrue(all(value > 0 for value in timed["seconds"] + timed["processor_seconds"]))
        # Without a number from the verifier the runner fixes one as the Python runner does: a short call a thousand times.
        self.assertEqual((fixed["calls"], len(fixed["seconds"])), (1000, 1000))
        self.assertEqual(broken, {"name": "bench_breaks", "error": {"type": "panic", "importing": False}})
        read = performance.read(path)
        self.assertEqual((read["loaded"], read["complete"], read["error"], sorted(read["cases"])),
                         (True, True, None, ["bench_breaks", "bench_join", "bench_sum"]))
        self.assertFalse(Path(str(path) + ".tmp").exists())

    def test_only_names_the_workloads_that_run_and_the_other_options_are_the_python_runners(self):
        done, path = self.report("benchmark", "plain", "--only", "bench_join,bench_sum", "--sample-seconds", "0.001",
                                 "--max-call-seconds", "0.0000001")
        self.assertEqual(done.returncode, 0, done.stderr)
        cases = {case["name"]: case for case in json.loads(path.read_text())["cases"]}
        self.assertEqual(sorted(cases), ["bench_join", "bench_sum"])
        self.assertEqual(set(cases["bench_sum"]), {"name", "too_slow"})  # its first two calls both took longer
        self.assertTrue(performance.read(path)["complete"])
        refused = run(self.build("benchmark")["program"], "--calls", "[]", "--report", str(path), cwd=self.tree)
        self.assertEqual(refused.returncode, 1)
        self.assertIn("--calls is no object of numbers", refused.stderr)

    def test_a_package_without_optimisation_is_compiled_so_and_changes_no_source(self):
        # What the build decided is in the program it made (the settings the go command writes into it): that
        # package, and no other, without optimisation and without inlining. How much slower that makes a workload
        # is the compiler's and the processor's; no clock is asked here.
        settings = {}
        for label, more in (("plain", {}), ("slow", {"unoptimised": ["example.com/toy"]})):
            done, path = self.report("benchmark", label, "--calls", json.dumps({"bench_sum": 9}), "--only", "bench_sum", **more)
            self.assertEqual(done.returncode, 0, done.stderr)
            said = subprocess.run([GO, "version", "-m", self.built[("benchmark", label)]["program"]], capture_output=True,
                                  text=True, env=environment(), timeout=120)
            settings[label] = [line.split("\t")[2] for line in said.stdout.splitlines() if line.startswith("\tbuild\t-gcflags")]
        self.assertEqual(settings, {"plain": [], "slow": ['-gcflags="example.com/toy=-N -l"']})
        self.assertEqual((self.built[("benchmark", "slow")]["unoptimised"], self.built[("benchmark", "slow")]["slowed"]),
                         (["example.com/toy"], []))
        self.assertEqual(((self.tree / "alpha.go").read_text(), (self.tree / "beta.go").read_text()), (ALPHA, BETA))

    def test_a_test_passes_and_its_report_is_a_junit_file_the_verifier_reads(self):
        done, path = self.report("test")
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        read = leaf_test_validity.parse_junit(path)
        self.assertEqual(read["case_status"], {".designed/toy_test.go::TestSum": "passed", ".designed/toy_test.go::TestJoin": "passed",
                                               ".designed/toy_test.go::TestSkipped": "skipped"})
        one, other = self.report("test", "plain", "--only", "TestJoin")
        self.assertEqual(sorted(leaf_test_validity.parse_junit(other)["case_status"]), [".designed/toy_test.go::TestJoin"])
        alone = run(self.build("test")["program"], "--case", "TestSum", cwd=self.tree)
        self.assertEqual(alone.returncode, 0)
        self.assertIn("--- PASS: TestSum", alone.stdout)

    def test_a_knocked_file_kills_the_test_that_uses_it_and_no_other_and_initialisation_still_runs(self):
        killed, path = self.report("test", "knock-alpha", knock=["alpha.go"])
        self.assertEqual(self.built[("test", "knock-alpha")]["knocked"], ["alpha.go"])
        self.assertEqual(killed.returncode, 1)
        read = leaf_test_validity.parse_junit(path)
        # alpha.go's package variable and its init ran before the knockout was armed, and so did the test file's
        # own package variable, which calls into alpha.go: the binary started and the other test passed.
        self.assertEqual(read["case_status"], {".designed/toy_test.go::TestSum": "failed", ".designed/toy_test.go::TestJoin": "passed",
                                               ".designed/toy_test.go::TestSkipped": "skipped"})
        self.assertIn('<failure type="exit" message="entered knocked-out code">', path.read_text())
        other, path = self.report("test", "knock-beta", knock=["beta.go"])
        self.assertEqual(leaf_test_validity.parse_junit(path)["case_status"][".designed/toy_test.go::TestJoin"], "failed")
        self.assertEqual(leaf_test_validity.parse_junit(path)["case_status"][".designed/toy_test.go::TestSum"], "passed")
        # Nothing of the tree was written: the knocked copies are the build's own.
        self.assertEqual((self.tree / "alpha.go").read_text(), ALPHA)
        self.assertNotIn(go.KNOCKED, (self.tree / "beta.go").read_text())

    def test_a_scenario_report_is_the_python_runners_and_says_how_each_case_ended(self):
        done, path = self.report("scenario")
        self.assertEqual(done.returncode, 0, done.stderr)
        written = json.loads(path.read_text())
        self.assertEqual((written["schema_version"], written["loaded"], written["complete"]), (1, True, True))
        cases = {case["name"]: case for case in written["cases"]}
        self.assertEqual(list(cases), ["scenario_" + name for name in ("joined", "panics", "exits", "leaves", "long", "bytes", "sums", "elsewhere")])
        self.assertTrue(all(set(case) == {"name", "observed", "importing"} and case["importing"] is False for case in cases.values()))
        self.assertEqual(cases["scenario_joined"]["observed"],
                         {"returned": "x-y", "stdout": "in <root>\n", "stderr": "a warning\n", "warnings": []})
        # A panic is its message, without the goroutines Go writes after it; an exit is its status.
        self.assertEqual(cases["scenario_panics"]["observed"],
                         {"raised": {"type": "panic", "message": "no such part"}, "stdout": "", "stderr": "", "warnings": []})
        self.assertEqual(cases["scenario_exits"]["observed"]["raised"], {"type": "exit", "message": "status 7"})
        # A call that ends its process with success did not return: nothing is taken for what it gave back.
        self.assertEqual(cases["scenario_leaves"]["observed"]["raised"], {"type": "exit", "message": "status 0"})
        long = cases["scenario_long"]["observed"]["returned"]
        self.assertEqual((long["start"], long["length"], long["sha256"]),
                         ("ab" * 8192, 20000, hashlib.sha256(b"ab" * 10000).hexdigest()))
        self.assertEqual(cases["scenario_bytes"]["observed"]["stdout"], "a\\xffb")
        # A panic the scenario's own goroutine does not see ends the process as Go ends it: its status, and of
        # what Go wrote the message alone (the goroutines after it name addresses, which two runs write differently).
        self.assertEqual(cases["scenario_elsewhere"]["observed"],
                         {"raised": {"type": "exit", "message": "status 2"}, "stdout": "",
                          "stderr": "panic: in another goroutine\n", "warnings": []})
        read = scenarios.read(path, ".designed/scenario_toy.go")
        self.assertEqual((read["case_evidence"], read["cases"]["executed"], read["cases"]["passed"]), ("available", 8, 8))
        only, path = self.report("scenario", "plain", "--only", "scenario_sums")
        self.assertEqual([case["name"] for case in json.loads(path.read_text())["cases"]], ["scenario_sums"])

    def test_a_knocked_file_changes_what_the_scenario_that_uses_it_shows(self):
        done, path = self.report("scenario", "knock-alpha", knock=["alpha.go"])
        self.assertEqual(done.returncode, 0, done.stderr)
        cases = {case["name"]: case["observed"] for case in json.loads(path.read_text())["cases"]}
        # The knocked function ended the process with the knockout's own status, and said so on standard error.
        self.assertEqual((cases["scenario_sums"]["raised"], cases["scenario_sums"]["stderr"]),
                         ({"type": "exit", "message": "status %d" % go.KNOCKED_STATUS}, go.KNOCKED + "\n"))
        self.assertEqual(cases["scenario_joined"]["returned"], "x-y")  # it does not use the knocked file

    def test_a_designed_file_that_does_not_compile_gives_its_places_and_no_program(self):
        (self.tree / ".designed" / "bench_broken.go").write_text(
            "//go:build nanolize\n\npackage broken\n\nimport \"nanolize\"\n\nfunc init() {\n\tnanolize.Bench(\"x\", func() { missing() })\n}\n")
        built = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go", ".designed/bench_broken.go"],
                         self.base / "out-broken", env=environment())
        self.assertEqual((built["status"], built["program"]), ("failed", None))
        self.assertEqual(built["places"], [{"file": ".designed/bench_broken.go", "line": 8, "word": "undefined: missing"}])
        self.assertIn("undefined: missing", built["log_tail"])
        # A file of the tree that does not compile is named relative to the tree.
        (self.tree / "beta.go").write_text(BETA + "\nfunc broken() int { return undefined }\n")
        try:
            built = go.build(self.tree, self.spec, "test", [".designed/toy_test.go"], self.base / "out-broken-tree", env=environment())
        finally:
            (self.tree / "beta.go").write_text(BETA)
        self.assertEqual((built["status"], built["places"]), ("failed", [{"file": "beta.go", "line": 8, "word": "undefined: undefined"}]))

    def test_two_designed_files_are_two_packages_and_names_that_cannot_be_reported_are_refused(self):
        again = self.tree / ".designed" / "more"
        again.mkdir(exist_ok=True)
        # The same package name and the same variable as the other file: each file is a package of its own.
        (again / "bench_toy.go").write_text(BENCH.replace('"sum"', '"sum_again"').replace('"join"', '"join_again"')
                                            .replace('"breaks"', '"breaks_again"'))
        built = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go", ".designed/more/bench_toy.go"],
                         self.base / "out-two", env=environment())
        self.assertEqual(built["status"], "built", built["log_tail"])
        path = self.base / "two.json"
        run(built["program"], "--report", str(path), "--only", "bench_join,bench_join_again", cwd=self.tree)
        self.assertEqual(sorted(performance.read(path)["cases"]), ["bench_join", "bench_join_again"])
        (again / "bench_toy.go").write_text(BENCH)  # the same names twice
        built = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go", ".designed/more/bench_toy.go"],
                         self.base / "out-two", env=environment())
        done = run(built["program"], "--report", str(path), cwd=self.tree)
        self.assertEqual(done.returncode, 1)
        self.assertIn('the name "sum" is registered twice', done.stderr)
        read = performance.read(path)
        self.assertEqual((read["loaded"], read["error"], read["cases"]), (False, {"type": "NameError", "importing": False}, {}))

    def test_an_export_is_knocked_in_place_and_what_is_left_is_named(self):
        export = self.base / "export"
        shutil.copytree(self.tree, export, ignore=shutil.ignore_patterns(".git"))
        (export / "bridge.go").write_text("package toy\n\n// #include <stdlib.h>\nimport \"C\"\n\nfunc viaC() {}\n")
        (export / "fast_amd64.s").write_text("// assembly\n")
        (export / "split.go").write_text("package toy\n\n//go:nosplit\nfunc low() {}\n\nfunc high() { _ = func() {} }\n")
        (export / "bad.go").write_text("package toy\n\nfunc (\n")
        (export / "doc.go").write_text("// Package toy is a toy.\npackage toy\n")
        done = go.knock(export, ["alpha.go", "bridge.go", "fast_amd64.s", "split.go", "bad.go", "alpha_test.go", "gone.go", "README", "doc.go"],
                        out=self.base / "out-knock", env=environment())
        self.assertEqual((done["mode"], done["files"], done["functions"]), ("rewritten", ["alpha.go", "split.go"], 5 + 2))
        # A second knockout of the same export writes no second guard.
        again = go.knock(export, ["alpha.go"], out=self.base / "out-knock", env=environment())
        self.assertEqual((again["files"], again["left"]), ([], [{"file": "alpha.go", "reason": "it is knocked already"}]))
        with self.assertRaisesRegex(ValueError, "must stay inside the tree"):
            go.knock(export, ["../alpha.go"], out=self.base / "out-knock", env=environment())
        self.assertEqual({item["file"]: item["reason"] for item in done["left"]},
                         {"bridge.go": "cgo", "fast_amd64.s": "assembly", "split.go": "1 functions marked //go:nosplit",
                          "bad.go": "the Go parser does not read it", "alpha_test.go": "a test file", "gone.go": "it is not there",
                          "README": "no Go file", "doc.go": "no function body"})
        self.assertEqual((export / "doc.go").read_text(), "// Package toy is a toy.\npackage toy\n")
        text = (export / "alpha.go").read_text()
        self.assertEqual((text.count(go.KNOCKED), text.count('import nanolizeos "os"')), (5, 1))
        self.assertEqual((export / "bridge.go").read_text().count(go.KNOCKED), 0)
        self.assertIn("//go:nosplit\nfunc low() {}", (export / "split.go").read_text())
        # The knocked export builds, and a test that enters the knocked file dies where the export is the tree.
        built = go.build(export, self.spec, "test", [".designed/toy_test.go"], self.base / "out-export", env=environment())
        self.assertEqual(built["status"], "failed")  # bad.go is a file of the package: the export does not compile
        (export / "bad.go").unlink()
        (export / "bridge.go").unlink()
        built = go.build(export, self.spec, "test", [".designed/toy_test.go"], self.base / "out-export", env=environment())
        self.assertEqual(built["status"], "built", built["log_tail"])
        path = self.base / "export.xml"
        run(built["program"], "--report", str(path), cwd=export)
        self.assertEqual(leaf_test_validity.parse_junit(path)["case_status"][".designed/toy_test.go::TestSum"], "failed")

    def test_one_out_holds_the_programs_of_several_builds_and_every_program_goes_through_the_callers_runner(self):
        started = []

        def execute(argv, *, cwd, env, timeout):
            started.append(Path(argv[0]).name + " " + (argv[1] if len(argv) > 1 else ""))
            return common.execute(argv, cwd=cwd, env=env, timeout=timeout)
        out = self.base / "out-shared"
        tree = lambda: sorted((str(path.relative_to(self.tree)), path.read_bytes() if path.is_file() else None)
                              for path in self.tree.rglob("*"))
        before = tree()
        built = [go.build(self.tree, self.spec, kind, [".designed/" + name], out, env=environment(), execute=execute, **more)
                 for kind, name, more in (("benchmark", "bench_toy.go", {}), ("scenario", "scenario_toy.go", {}),
                                          ("test", "toy_test.go", {}), ("test", "toy_test.go", {"knock": ["alpha.go"]}))]
        self.assertEqual([item["status"] for item in built], ["built"] * 4, [item["log_tail"] for item in built])
        programs = [Path(item["program"]) for item in built]
        self.assertEqual(len(set(programs)), 4)
        self.assertTrue(all(program.is_file() and program.parent.parent == out.resolve() / "b" for program in programs))
        self.assertEqual([item["env"] for item in built], [{}] * 4)  # a Go program needs nothing in its environment
        # go, the knockout's program and the builds of the verifier's two helper programs: nothing started otherwise.
        self.assertEqual(sorted(set(started)), ["go build", "go mod", "go test", "knock -overlay"])
        self.assertEqual(sorted(entry.name for entry in out.iterdir()), ["b", "tools"])  # the tests name the build cache themselves
        own = go.build(self.tree, self.spec, "scenario", [".designed/scenario_toy.go"], self.base / "out-own-cache",
                       env={key: value for key, value in environment().items() if key != "GOCACHE"})
        self.assertEqual((own["status"], (self.base / "out-own-cache" / "go-cache").is_dir()), ("built", True))
        # The same call again builds in the same place; the other programs stay.
        again = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go"], out, env=environment(), execute=execute)
        self.assertEqual((again["program"], again["status"]), (str(programs[0]), "built"))
        self.assertTrue(all(program.is_file() for program in programs))
        # A runner that refuses a program: the build fails with what it said, and nothing is left running.
        refusing = lambda argv, **more: {"status": "execution_failed", "exit_code": None, "stdout": "", "stderr": "not allowed", "seconds": 0.0}
        failed = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go"], self.base / "out-refused",
                          env=environment(), execute=refusing)
        # No build was judged: that is another thing than a build that failed, and the result says which program.
        self.assertEqual((failed["status"], failed["program"], failed["log_tail"], failed["not_started"]),
                         ("unavailable", None, "not allowed", "go"))
        self.assertFalse((self.base / "out-refused" / "go-tmp").exists())
        # Nothing of this wrote into the tree (no go.sum, no cache), and a program writes its report and nothing else.
        for program in programs[1:]:
            run(program, "--report", str(self.base / "written"), cwd=self.tree)
        self.assertEqual(tree(), before)
        # An out inside the tree, where the job puts it: the tree outside that directory stays as it was.
        inside = self.tree / ".nanolize-compiled" / "go-test"
        placed = go.build(self.tree, self.spec, "test", [".designed/toy_test.go"], inside, env=environment(), knock=["beta.go"])
        self.assertEqual(placed["status"], "built", placed["log_tail"])
        self.assertEqual(run(placed["program"], "--report", str(inside / "junit.xml"), cwd=self.tree).returncode, 1)
        shutil.rmtree(self.tree / ".nanolize-compiled")
        self.assertEqual(tree(), before)

    def test_a_test_main_that_ends_the_process_passes_nothing(self):
        (self.tree / ".designed" / "quiet_test.go").write_text(
            "//go:build nanolize\n\npackage quiet\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n"
            "func TestMain(m *testing.M) { os.Exit(0) }\n\nfunc TestNeverRuns(t *testing.T) { t.Fatal(\"it would fail\") }\n")
        built = go.build(self.tree, self.spec, "test", [".designed/quiet_test.go"], self.base / "out-quiet", env=environment())
        self.assertEqual(built["status"], "built", built["log_tail"])
        path = self.base / "quiet.xml"
        done = run(built["program"], "--report", str(path), cwd=self.tree)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(leaf_test_validity.parse_junit(path)["case_status"], {".designed/quiet_test.go::TestNeverRuns": "failed"})
        self.assertIn('message="the test did not run to its end"', path.read_text())

    def test_a_build_that_takes_longer_than_it_may_is_ended(self):
        # A temporary directory of this build's own: the system's is other processes' too, also other tests'.
        own = self.base / "own-tmp"
        own.mkdir()
        with patch.object(go, "_tool", side_effect=AssertionError("not reached")):
            built = go.build(self.tree, self.spec, "benchmark", [".designed/bench_toy.go"], self.base / "out-late",
                             env={**environment(), "GOCACHE": str(self.base / "cold-cache"), "TMPDIR": str(own)}, timeout=0.05)
        self.assertEqual((built["status"], built["program"]), ("timed_out", None))
        # What the go command that was ended left behind is gone with the build: its work directory is below out,
        # not in the temporary directory the environment names.
        self.assertFalse((self.base / "out-late" / "go-tmp").exists())
        self.assertEqual(sorted(own.iterdir()), [])


class UnitTests(unittest.TestCase):
    """Rules of the module that need no compiler."""

    def test_the_shell_requires_a_module_at_the_major_version_its_path_names(self):
        self.assertEqual([go._required(path) for path in (
            "example.com/toy", "example.com/toy/v2", "example.com/toy/v12", "gopkg.in/toy.v3", "gopkg.in/toy.v0",
            "example.com/v1", "example.com/toy/v2x")],
            ["v0.0.0", "v2.0.0", "v12.0.0", "v3.0.0", "v0.0.0", "v0.0.0", "v0.0.0"])

    def test_the_environment_of_a_go_call_is_the_callers_with_what_the_shell_needs(self):
        out = Path("/somewhere/out")
        made = go._environment({"PATH": "/bin", "GOFLAGS": "-mod=vendor -buildvcs=true -trimpath"}, out)
        self.assertEqual(made, {"PATH": "/bin", "GOFLAGS": "-trimpath -mod=mod -buildvcs=false", "GOWORK": "off",
                                "GOTOOLCHAIN": "local", "GOCACHE": str(out / "go-cache"), "GOTMPDIR": str(out / "go-tmp")})
        kept = go._environment({"GOCACHE": "/cache", "GOTOOLCHAIN": "go1.99", "GOWORK": "/tree/go.work", "GOTMPDIR": "/tmp"}, out)
        self.assertEqual((kept["GOCACHE"], kept["GOTOOLCHAIN"], kept["GOWORK"], kept["GOTMPDIR"]),
                         ("/cache", "go1.99", "off", str(out / "go-tmp")))

    def test_a_place_names_no_file_of_the_verifiers_and_no_path_of_the_machine(self):
        with tempfile.TemporaryDirectory() as base:
            tree, shell = Path(base).resolve() / "tree", Path(base).resolve() / "out" / "shell"
            (tree / "two").mkdir(parents=True)
            (shell / "designed" / "d0").mkdir(parents=True)
            copy = shell / "designed" / "d0" / "designed.go"
            output = "\n".join([
                "# nanolize/designed/d0",
                "designed/d0/designed.go:7:2: undefined: missing",
                "\tdesigned/d0/designed.go:9:2: use of internal package example.com/toy/internal/deep not allowed",
                "cmd/main.go:5:2: import \"nanolize/designed/d0\" is a program, not an importable package",
                "%s/two/a.go:1:1: found packages two (a.go) and other (b.go) in %s/two" % (tree, tree),
                "designed/d0/designed.go:3:8: package foo/bar is not in std (/opt/go/src/foo/bar)",
                "/opt/go/src/fmt/print.go:1:1: " + "x" * 500,
                *("designed/d0/designed.go:%d:1: more" % line for line in range(100, 140))])
            found = go._places(output, {str(copy): ".designed/bench_toy.go"}, tree, shell)
        self.assertEqual(found[:5], [
            {"file": ".designed/bench_toy.go", "line": 7, "word": "undefined: missing"},
            # An indented line is a place too; a file of the shell that no author wrote is none.
            {"file": ".designed/bench_toy.go", "line": 9, "word": "use of internal package example.com/toy/internal/deep not allowed"},
            {"file": "two/a.go", "line": 1, "word": "found packages two (a.go) and other (b.go) in <root>/two"},
            {"file": ".designed/bench_toy.go", "line": 3, "word": "package foo/bar is not in std (bar)"},
            {"file": "print.go", "line": 1, "word": "x" * go.MAX_WORD}])
        self.assertEqual(len(found), go.MAX_PLACES)

    def test_the_shells_go_mod_names_the_trees_go_version_where_it_is_newer_than_the_verifiers(self):
        nothing = lambda argv, **more: {"status": "failed", "exit_code": 1, "stdout": "", "stderr": "", "seconds": 0.0}
        with tempfile.TemporaryDirectory() as base:
            tree, shell = toy(base), Path(base) / "shell"
            shell.mkdir()
            written = {}
            for version in ("1.12", "1.21", "1.23.4"):
                (tree / "go.mod").write_text("module example.com/toy\n\ngo %s\n" % version)
                go._go_mod(shell, go.default_shell(tree), tree, nothing, {}, 5)
                written[version] = (shell / "go.mod").read_text().split("\n")[2]
            # The verifier's own sources need 1.21; a tree that asks for more is given what it asks for.
            self.assertEqual(written, {"1.12": "go 1.21", "1.21": "go 1.21", "1.23.4": "go 1.23"})

    def test_a_shell_that_does_not_fit_the_tree_is_refused_and_a_module_path_is_a_path(self):
        with tempfile.TemporaryDirectory() as base:
            tree = toy(base)
            self.assertIsNone(go.check_tree(tree, {"module": "example.com/toy", "path": "."}))
            with self.assertRaisesRegex(ValueError, "names the module example.com/toy, not example.com/other"):
                go.check_tree(tree, {"module": "example.com/other", "path": "."})
            with self.assertRaisesRegex(ValueError, "has no go.mod"):
                go.check_tree(tree, {"module": "example.com/toy", "path": ".designed"})
        for wrong in ("/abs", "./rel", "-flag"):
            with self.assertRaisesRegex(ValueError, "module must be"):
                go.check_shell({"module": wrong})

    def test_what_is_no_package_of_the_module_is_no_unit_and_generic_code_is_not_changed_by_the_compilers_flags(self):
        with tempfile.TemporaryDirectory() as base:
            tree = toy(base)
            for name, text in (("nested/go.mod", "module example.com/nested\n"), ("nested/n.go", "package nested\n\nfunc N() {}\n"),
                               ("testdata/t.go", "package t\n\nfunc T() {}\n"), ("_old/o.go", "package o\n\nfunc O() {}\n"),
                               ("generic/g.go", "package generic\n\ntype Box[T any] struct{ v T }\n\n"
                                                "func Map[T any](in []T, f func(T) T) []T { return in }\n\n"
                                                "func (b Box[T]) Get() T { return b.v }\n"),
                               ("mixed/m.go", "package mixed\n\nfunc Plain() {}\n\nfunc Of[T any](v T) T { return v }\n")):
                (tree / name).parent.mkdir(parents=True, exist_ok=True)
                (tree / name).write_text(text)
            spec = go.default_shell(tree)
            every = ["nested/n.go", "testdata/t.go", "_old/o.go", "generic/g.go", "mixed/m.go"]
            # Without optimisation: some of mixed is plain code, and that much is changed; generic code is not.
            self.assertEqual(go.unoptimisable(tree, spec, every), ["example.com/toy/mixed"])
            # By file a generic function is slowed as any other; what the go command passes over is not reached.
            found = go.units(tree, spec, every)
            self.assertEqual((found["slow"], found["unslowable"]), (["generic/g.go", "mixed/m.go"], ["_old/o.go", "nested/n.go", "testdata/t.go"]))
            self.assertEqual([go._unoptimised(tree.resolve(), spec, unit) for unit in (
                "example.com/toy", "example.com/toy/mixed", "example.com/toy/generic", "example.com/toy/nested",
                "example.com/toy/testdata", "example.com/toy/absent", "example.com/other")],
                [True, True, False, False, False, False, False])

    def test_a_file_of_the_tree_that_reaches_for_the_verifiers_machinery_is_named(self):
        self.assertEqual(go.reach(ALPHA), [])
        self.assertEqual(go.reach("package toy\n\n// nanolize is a word like any other\nvar nanolizer = 1\n"), [])
        for text, named in (
                ("package toy\n\nimport \"nanolize\"\n", "the verifier's package nanolize"),
                ("package toy\n\nimport slow \"example.com/toy/internal/nanolizeslow\"\n", "the slowdown's package nanolizeslow"),
                ("package toy\n\nimport \"os\"\n\nvar armed = os.Getenv(\"NANOLIZE_ARMED\") != \"\"\n", "the knockout's switch NANOLIZE_ARMED"),
                ("package toy\n\nvar inCase = \"NANOLIZE_CASE\"\n", "the test program's mark NANOLIZE_CASE"),
                ("package toy\n\nconst descriptor = \"NANOLIZE_RETURNED_FD\"\n", "the scenario program's descriptor NANOLIZE_RETURNED_FD"),
                ("package toy\n\nconst counts = \"NANOLIZE_SLOW_COUNTS\"\n", "the slowdown's counts NANOLIZE_SLOW_COUNTS"),
                ("//go:build nanolize && linux\n\npackage toy\n", "the build tag nanolize"),
                ("// +build nanolize\n\npackage toy\n", "the build tag nanolize"),
                ("package toy\n\nconst where = \".nanolize-compiled/go-test\"\n", "the build directory .nanolize-compiled")):
            self.assertEqual(go.reach(text), [named], text)
        # A go.mod or go.work that names a module of the verifier's name, or the build directory.
        self.assertEqual(go.reach("module example.com/toy\n\ngo 1.21\n\nrequire example.com/dep v1.0.0\n", build_file=True), [])
        self.assertEqual(go.reach("module example.com/toy\n\nreplace nanolize => ./mine\n", build_file=True), ["a module nanolize"])
        self.assertEqual(go.reach("go 1.22\n\nuse ./.nanolize-compiled/x\n", build_file=True), ["the build directory .nanolize-compiled"])

    def test_a_name_longer_than_a_reader_takes_is_refused(self):
        long = "n" * (go.MAX_NAME + 1)
        self.assertTrue(any("no identifier of at most 180 characters" in reason
                            for reason in go.check_file("benchmark", BENCH.replace('"join"', '"%s"' % long))))
        self.assertEqual(go.check_file("benchmark", BENCH.replace('"join"', '"%s"' % long[1:])), [])


def tree_of(base, files, module="example.com/toy"):
    """A tree below ``base`` made of ``files`` ({name: text}), with a go.mod unless the files have one."""
    tree = Path(base) / "tree"
    for name, text in {"go.mod": "module %s\n\ngo 1.21\n" % module, **files}.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)
    return tree


SHAPE = """package toy

type Square struct{ Side int }

func (s Square) Area() int { return s.Side * s.Side }

func (s *Square) Grow() { s.Side++ }

func Largest[T int | float64](values []T) T {
	best := values[0]
	for _, value := range values {
		if value > best {
			best = value
		}
	}
	return best
}
"""
GUARD = """package toy

import "fmt"

// Protected turns a panic of what it calls into an error, as a project's own entry point may.
func Protected(call func()) (err error) {
	defer func() {
		if raised := recover(); raised != nil {
			err = fmt.Errorf("recovered: %v", raised)
		}
	}()
	call()
	return nil
}
"""
SHAPE_TEST = """//go:build nanolize

package shape_test

import (
	"fmt"
	"os"
	"testing"

	"example.com/toy"
)

func init() { fmt.Println("TestMode off; Tests of the toy are welcome", toy.Square{Side: 1}.Area()) }

func TestMain(m *testing.M) {
	fmt.Println("TestFixtures ready")
	os.Exit(m.Run())
}

func TestValueMethod(t *testing.T) {
	if (toy.Square{Side: 3}).Area() != 9 {
		t.Fatal("area")
	}
}

func TestPointerMethod(t *testing.T) {
	square := &toy.Square{Side: 1}
	square.Grow()
	if square.Side != 2 {
		t.Fatal("grow")
	}
}

func TestGeneric(t *testing.T) {
	if toy.Largest([]int{1, 3, 2}) != 3 {
		t.Fatal("largest")
	}
}

func TestRecovered(t *testing.T) {
	// The project recovers what the call panics with: only an end of the process shows that the call entered the leaf.
	if err := toy.Protected(func() { _ = (toy.Square{Side: 2}).Area() }); err != nil {
		t.Skip("an error path")
	}
}

func TestGuardAlone(t *testing.T) {
	if toy.Protected(func() {}) != nil {
		t.Fatal("no error expected")
	}
}
"""
RULES_BENCH = """//go:build nanolize

package rules

import (
	"nanolize"
	"os"
	"time"
)

var calls = map[string]int{}

func busy(span time.Duration) {
	for start := time.Now(); time.Since(start) < span; {
	}
}

func init() {
	nanolize.Bench("sleeps", func() { time.Sleep(20 * time.Millisecond) })
	nanolize.Bench("slowish", func() { busy(60 * time.Millisecond) })
	nanolize.Bench("uneven", func() {
		calls["uneven"]++
		if calls["uneven"] == 2 {
			time.Sleep(150 * time.Millisecond)
		}
	})
	nanolize.Bench("first_slow", func() {
		calls["first_slow"]++
		if calls["first_slow"] == 1 {
			time.Sleep(60 * time.Millisecond)
		}
	})
	nanolize.Bench("quick", func() {})
	nanolize.Bench("loud", func() {
		print("the builtin print goes to the descriptor\\n")
		os.NewFile(1, "kept").WriteString("a handle of the descriptor\\n")
	})
	nanolize.Bench("leaves", func() { os.Exit(3) })
	nanolize.Bench("never", func() {})
}
"""
RULES_SCENARIO = """//go:build nanolize

package rules

import (
	"fmt"
	"nanolize"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

func init() {
	nanolize.Scenario("where", func() string {
		given, _ := os.Getwd()
		resolved, _ := filepath.EvalSymlinks(given)
		fmt.Println(given, resolved)
		return "ok"
	})
	nanolize.Scenario("killed", func() string { syscall.Kill(os.Getpid(), syscall.SIGKILL); return "" })
	nanolize.Scenario("pointer", func() string { value := 7; panic(&value) })
	nanolize.Scenario("leaves_a_process", func() string {
		child := exec.Command("sleep", "300")
		child.Stdout = os.Stdout
		child.Start()
		fmt.Println("child", child.Process.Pid)
		return "left"
	})
	nanolize.Scenario("hangs", func() string { time.Sleep(300 * time.Second); return "" })
}
"""
RULES_TEST = """//go:build nanolize

package rules_test

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestLoud(t *testing.T) {
	fmt.Println(strings.Repeat("line of output\\n", 2000) + "a control character \\x01 and <xml> & more")
	t.Fatal("it fails after all that")
}

func TestLeavesAProcess(t *testing.T) {
	child := exec.Command("sleep", "300")
	child.Stdout = os.Stdout
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(os.Getenv("LEFT_BEHIND"), []byte(fmt.Sprint(child.Process.Pid)), 0o644)
}

func TestHangs(t *testing.T) { time.Sleep(300 * time.Second) }

func TestKillsItself(t *testing.T) { syscall.Kill(os.Getpid(), syscall.SIGKILL) }

func TestExitsWithSuccess(t *testing.T) { os.Exit(0) }
"""


def dumping():
    """In a program's process before it starts: core files as large as the machine lets them be, so
    that a program that does not turn them off shows it."""
    limited()
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))


def writes_core_files(directory):
    """Whether a process that a signal ends leaves a core file in its working directory on this
    machine (tried with one that aborts in ``directory``)."""
    subprocess.run([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGABRT)"], cwd=str(directory),
                   capture_output=True, preexec_fn=dumping)
    return any(Path(directory).iterdir())


def alive(pid):
    """Whether the process ``pid`` runs. One that has ended and was not waited for yet is no running process, and
    neither is one that is gone between the two looks here."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if not os.path.isdir("/proc/self"):
        return True  # no more to ask here
    try:
        return Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False  # it was waited for between the two looks


@unittest.skipIf(GO is None, "go is not on PATH")
class RulesTests(unittest.TestCase):
    """Rules of the programs and of the shell, each on a tree of its own."""

    def setUp(self):
        self.base = Path(tempfile.mkdtemp(prefix="nanolize-go-rules-"))
        self.addCleanup(shutil.rmtree, str(self.base), True)

    def built(self, tree, kind, name, label="out", **more):
        result = go.build(tree, go.default_shell(tree), kind, [name], self.base / label, env=environment(), **more)
        self.assertEqual(result["status"], "built", result["log_tail"])
        return result

    def test_methods_and_generic_functions_are_knocked_and_a_recover_of_the_project_does_not_save_the_case(self):
        tree = tree_of(self.base, {"shape.go": SHAPE, "guard.go": GUARD, ".designed/zzz_test.go": SHAPE_TEST})
        statuses = {}
        for label, knock in (("plain", []), ("shape", ["shape.go"]), ("guard", ["guard.go"])):
            # The designed file's own name sorts last and its init calls into the leaf: it still runs unarmed.
            program = self.built(tree, "test", ".designed/zzz_test.go", knock=knock)["program"]
            path = self.base / (label + ".xml")
            run(program, "--report", str(path), cwd=tree)
            statuses[label] = {case.split("::")[1][4:]: status for case, status in leaf_test_validity.parse_junit(path)["case_status"].items()}
        names = ["ValueMethod", "PointerMethod", "Generic", "Recovered", "GuardAlone"]
        # What the file or its TestMain prints is no case: the cases are the tests read in the file's text.
        self.assertEqual({label: sorted(found) for label, found in statuses.items()}, dict.fromkeys(statuses, sorted(names)))
        self.assertEqual([statuses["plain"][name] for name in names], ["passed"] * 5)
        # A value method, a pointer method and a generic function end the case; so does the call the project recovers.
        self.assertEqual([statuses["shape"][name] for name in names], ["failed", "failed", "failed", "failed", "passed"])
        self.assertEqual([statuses["guard"][name] for name in names], ["passed", "passed", "passed", "failed", "failed"])

    def test_the_benchmark_programs_rules_of_calls_clocks_and_output(self):
        tree = tree_of(self.base, {"toy.go": "package toy\n", ".designed/bench_windows.go": RULES_BENCH})
        program = self.built(tree, "benchmark", ".designed/bench_windows.go")["program"]  # a name Go would read as a constraint
        path = self.base / "report.json"
        done = run(program, "--report", str(path), "--calls", json.dumps({"bench_quick": 5000, "bench_sleeps": 5}),
                   "--max-call-seconds", "0.03", "--only", "bench_sleeps,bench_slowish,bench_uneven,bench_first_slow,bench_quick,bench_loud",
                   cwd=tree)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))  # nothing reaches the descriptors either
        cases = {case["name"]: case for case in json.loads(path.read_text())["cases"]}
        # The second clock is the process's processor time: a sleeping workload uses next to none.
        sleeps = cases["bench_sleeps"]
        self.assertGreater(statistics.median(sleeps["seconds"]), 0.015)
        self.assertLess(statistics.median(sleeps["processor_seconds"]), 0.005)
        self.assertEqual(set(cases["bench_slowish"]), {"name", "too_slow"})  # both its first calls took longer than the limit
        self.assertEqual(cases["bench_uneven"]["calls"], 1000)  # fixed from the shortest of three calls, not from the slow one
        self.assertEqual(cases["bench_first_slow"]["calls"], 1000)  # the limit is held against a second call
        self.assertGreater(cases["bench_first_slow"]["first_seconds"], 0.03)
        self.assertEqual(cases["bench_quick"]["calls"], 1000)  # at most a thousand, also where the verifier names more
        # A call of 60 ms: the sample of 0.2 s asks for four calls, and five are the least.
        run(program, "--report", str(path), "--only", "bench_slowish", cwd=tree)
        self.assertEqual(json.loads(path.read_text())["cases"][0]["calls"], 5)
        # The report is written after every workload: one that ends the process leaves the earlier ones, not complete.
        left = run(program, "--report", str(path), "--only", "bench_quick,bench_leaves,bench_never", "--calls", json.dumps({"bench_quick": 5}),
                   cwd=tree)
        read = performance.read(path)
        self.assertEqual((left.returncode, read["complete"], sorted(read["cases"])), (3, False, ["bench_quick"]))
        # A benchmark has no case to run alone, and a refused call writes nothing into the tree.
        before = sorted(str(entry) for entry in tree.rglob("*"))
        refused = run(program, "--case", "bench_quick", cwd=tree)
        self.assertEqual((refused.returncode, sorted(str(entry) for entry in tree.rglob("*"))), (1, before))
        self.assertIn("not --case", refused.stderr)

    def test_the_scenario_programs_rules_of_how_a_case_ended(self):
        tree = tree_of(self.base, {"toy.go": "package toy\n", ".designed/scenario_js.go": RULES_SCENARIO})
        program = self.built(tree, "scenario", ".designed/scenario_js.go")["program"]
        link = self.base / "link"
        link.symlink_to(tree)
        path = self.base / "report.json"
        started = time.monotonic()
        done = run(program, "--report", str(path), "--case-seconds", "2", cwd=link, env={**environment(), "PWD": str(link)})
        took = time.monotonic() - started
        self.assertEqual(done.returncode, 0, done.stderr)
        cases = {case["name"][9:]: case["observed"] for case in json.loads(path.read_text())["cases"]}
        self.assertEqual(cases["where"]["stdout"], "<root> <root>\n")  # the tree's path as given and as resolved
        self.assertEqual(cases["killed"]["raised"], {"type": "signal", "message": "signal 9"})
        # The address of a value is another one in every run: a panic that says one is recorded without it.
        self.assertEqual(cases["pointer"]["raised"], {"type": "panic", "message": "0x..."})
        self.assertEqual(cases["hangs"]["raised"], {"type": "timeout", "message": "took longer than 2 seconds"})
        # A process a case left behind does not keep the program waiting, and is ended with the case.
        self.assertEqual(cases["leaves_a_process"]["returned"], "left")
        self.assertLess(took, 30)
        child = int(cases["leaves_a_process"]["stdout"].split()[1])
        self.assertFalse(alive(child))
        self.assertTrue(scenarios.read(path, ".designed/scenario_js.go")["case_evidence"] == "available")

    def test_the_test_programs_rules_of_how_a_case_ended(self):
        tree = tree_of(self.base, {"toy.go": "package toy\n", ".designed/x_windows_test.go": RULES_TEST})
        program = self.built(tree, "test", ".designed/x_windows_test.go")["program"]
        path = self.base / "junit.xml"
        started = time.monotonic()
        done = run(program, "--report", str(path), "--case-seconds", "2", cwd=tree,
                   env={**environment(), "LEFT_BEHIND": str(self.base / "left")})
        self.assertEqual(done.returncode, 1)
        self.assertLess(time.monotonic() - started, 30)
        import xml.etree.ElementTree as ElementTree
        found = {case.get("name")[4:]: case.find("failure") for case in ElementTree.parse(path).getroot().iter("testcase")}
        self.assertEqual(sorted(found), ["ExitsWithSuccess", "Hangs", "KillsItself", "LeavesAProcess", "Loud"])
        self.assertEqual((found["KillsItself"].get("type"), found["KillsItself"].get("message")), ("signal", "signal 9"))
        # A failed case keeps the bounded end of what it wrote, with what XML has no place for written out.
        self.assertEqual((found["Loud"].get("type"), found["Loud"].get("message")), ("exit", "status 1"))
        self.assertLessEqual(len(found["Loud"].text), 4100)
        self.assertIn("a control character \\x01 and <xml> & more", found["Loud"].text)
        self.assertIn("it fails after all that", found["Loud"].text)
        self.assertEqual((found["Hangs"].get("type"), found["Hangs"].get("message")), ("timeout", "took longer than 2 seconds"))
        self.assertIsNone(found["LeavesAProcess"])  # it passed, and what it left running is gone
        self.assertFalse(alive(int((self.base / "left").read_text())))
        # Go itself fails a test that ends the process with success.
        self.assertIsNotNone(found["ExitsWithSuccess"])
        self.assertEqual(leaf_test_validity.parse_junit(path)["case_status"][".designed/x_windows_test.go::TestLeavesAProcess"], "passed")
        # --only that names no test of the file runs nothing, and that is no success.
        none = run(program, "--report", str(path), "--only", "TestAbsent", cwd=tree)
        self.assertEqual(none.returncode, 1)
        self.assertIn("no test was run", none.stderr)

    def test_a_case_that_a_signal_ends_leaves_no_core_file_in_the_tree(self):
        probe = self.base / "probe"
        probe.mkdir()
        if not writes_core_files(probe):
            self.skipTest("this machine writes no core file into a working directory")
        # Go's runtime ends a program that is told to abort with a status of its own; where a program asks for a
        # crash (GOTRACEBACK=crash, debug.SetTraceback), or foreign code faults, the signal ends it and the system
        # writes a core file.
        aborts = "debug.SetTraceback(\"crash\"); syscall.Kill(os.Getpid(), syscall.SIGABRT); time.Sleep(5 * time.Second)"
        imports = "\t\"os\"\n\t\"runtime/debug\"\n\t\"syscall\"\n\t\"time\"\n"
        tree = tree_of(self.base, {"toy.go": "package toy\n", ".designed/scenario_x.go": (
            "//go:build nanolize\n\npackage x\n\nimport (\n\t\"nanolize\"\n%s)\n\n"
            "func init() { nanolize.Scenario(\"aborts\", func() string { %s; return \"\" }) }\n" % (imports, aborts)),
            ".designed/x_test.go": ("//go:build nanolize\n\npackage x\n\nimport (\n%s\t\"testing\"\n)\n\n"
                                    "func TestAborts(t *testing.T) { %s }\n" % (imports, aborts)),
            ".designed/bench_x.go": ("//go:build nanolize\n\npackage x\n\nimport (\n\t\"nanolize\"\n%s)\n\n"
                                     "func init() { nanolize.Bench(\"aborts\", func() { %s }) }\n" % (imports, aborts))})
        before = sorted(str(entry.relative_to(tree)) for entry in tree.rglob("*"))
        for kind, name in (("scenario", "scenario_x.go"), ("test", "x_test.go"), ("benchmark", "bench_x.go")):
            program = self.built(tree, kind, ".designed/" + name, "out-" + kind)["program"]
            subprocess.run([program, "--report", str(self.base / ("report-" + kind))], cwd=str(tree), env=environment(),
                           capture_output=True, timeout=120, preexec_fn=dumping)
            # The signal ended the case (the workload: the program itself); nothing of it is left in the tree.
            self.assertEqual(sorted(str(entry.relative_to(tree)) for entry in tree.rglob("*")), before, kind)
        observed = json.loads((self.base / "report-scenario").read_text())["cases"][0]["observed"]
        self.assertEqual(observed["raised"], {"type": "signal", "message": "signal 6"})

    def test_an_import_that_cannot_be_had_has_its_place_in_whatever_form_the_go_command_says_it(self):
        # In a designed file: a package the tree does not have (what a candidate dropped), a module nobody
        # provides, a package below internal (said on an indented line under the package's name), a program.
        # In a file of the tree: the same, with the place in that file.
        bench = ("//go:build nanolize\n\npackage x\n\nimport (\n\t\"nanolize\"\n\n\tgone \"%s\"\n)\n\n"
                 "func init() { nanolize.Bench(\"x\", func() { gone.Do() }) }\n")
        test = ("//go:build nanolize\n\npackage x\n\nimport (\n\t\"testing\"\n\n\tgone \"%s\"\n)\n\n"
                "func TestX(t *testing.T) { gone.Do() }\n")
        uses = bench % "example.com/toy"
        more = {"internal/deep/deep.go": "package deep\n\nfunc Do() {}\n", "cmd/tool/main.go": "package main\n\nfunc main() {}\n"}
        inside = "package toy\n\nimport gone \"%s\"\n\nfunc Do() { gone.Do() }\n"
        for index, (kind, name, designed, toy, place, said) in enumerate((
                ("benchmark", "bench_x.go", bench % "example.com/toy/missing", "package toy\n", (".designed/bench_x.go", 8),
                 "does not contain package example.com/toy/missing"),
                ("benchmark", "bench_x.go", bench % "example.org/other/missing", "package toy\n", (".designed/bench_x.go", 8),
                 "cannot find module providing package example.org/other/missing"),
                ("test", "x_test.go", test % "example.com/toy/internal/deep", "package toy\n", (".designed/x_test.go", 8),
                 "use of internal package example.com/toy/internal/deep not allowed"),
                ("test", "x_test.go", test % "example.com/toy/cmd/tool", "package toy\n", (".designed/x_test.go", 8),
                 "is a program, not an importable package"),
                ("benchmark", "bench_x.go", uses, inside % "example.com/toy/missing", ("toy.go", 3),
                 "does not contain package example.com/toy/missing"),
                ("benchmark", "bench_x.go", uses, inside % "example.org/other/missing", ("toy.go", 3),
                 "cannot find module providing package example.org/other/missing"))):
            base = self.base / ("import-%d" % index)
            tree = tree_of(base, {"toy.go": toy, ".designed/" + name: designed, **more})
            built = go.build(tree, go.default_shell(tree), kind, [".designed/" + name], base / "out",
                             env={**environment(), "GOPROXY": "off"})
            self.assertEqual((built["status"], built["program"]), ("failed", None), built["log_tail"])
            self.assertEqual([(found["file"], found["line"]) for found in built["places"]], [place], built["log_tail"])
            self.assertIn(said, built["places"][0]["word"])
            self.assertNotIn(str(self.base), built["places"][0]["word"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "only Linux ends a case's process with its program")
    def test_a_program_that_is_ended_takes_its_running_case_with_it(self):
        # A job ends a check by its process group. A case is the head of a group of its own, so that signal does
        # not reach it; the system ends it with the program instead. Before, a case that never ends went on.
        hangs = "os.WriteFile(os.Getenv(\"CASE_PID\"), []byte(fmt.Sprint(os.Getpid())), 0o644); time.Sleep(300 * time.Second)"
        imports = "\t\"fmt\"\n\t\"os\"\n\t\"time\"\n"
        tree = tree_of(self.base, {"toy.go": "package toy\n", ".designed/scenario_x.go": (
            "//go:build nanolize\n\npackage x\n\nimport (\n\t\"nanolize\"\n%s)\n\n"
            "func init() { nanolize.Scenario(\"hangs\", func() string { %s; return \"\" }) }\n" % (imports, hangs)),
            ".designed/x_test.go": ("//go:build nanolize\n\npackage x\n\nimport (\n%s\t\"testing\"\n)\n\n"
                                    "func TestHangs(t *testing.T) { %s }\n" % (imports, hangs))})
        for kind, name in (("scenario", "scenario_x.go"), ("test", "x_test.go")):
            program = self.built(tree, kind, ".designed/" + name, "out-" + kind)["program"]
            told = self.base / ("pid-" + kind)
            process = subprocess.Popen([program, "--report", str(self.base / "report")], cwd=str(tree), start_new_session=True,
                                       env={**environment(), "CASE_PID": str(told)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                end = time.monotonic() + 60
                while not (told.exists() and told.read_text()) and time.monotonic() < end:
                    time.sleep(0.05)
                case = int(told.read_text())
                self.assertTrue(alive(case))
                os.killpg(process.pid, signal.SIGKILL)  # the program's group: the case is in one of its own
                process.wait(30)
                end = time.monotonic() + 10
                while alive(case) and time.monotonic() < end:
                    time.sleep(0.05)
                self.assertFalse(alive(case), kind)
            finally:
                if process.poll() is None:
                    process.kill()
                if told.exists() and told.read_text() and alive(int(told.read_text())):
                    os.kill(int(told.read_text()), signal.SIGKILL)

    @unittest.skipUnless(sys.platform.startswith("linux"), "what Linux does with a limit of processor time")
    def test_the_processor_clocks_are_current_in_a_process_with_a_limit_of_processor_time(self):
        # Under `ulimit -t` Linux keeps a process's processor time by ticks: its clock stands between two of
        # them, and a fifth of a millisecond of work reads as none four times in five. The two places that read
        # that clock (the benchmark program's second clock, the slowdown's) ask for the thread's time first,
        # which makes the system count up to now. Their own source files, in a program of this test: two hundred
        # rounds of a fifth of a millisecond of work for each, and how many of them read as under a quarter of it.
        base = self.base / "limited"
        base.mkdir()
        for name, package in (("runner/processor_linux.go", "nanolize"), ("slow/processor_linux.go", "nanolizeslow"),
                              ("slow/clock.go", "nanolizeslow")):
            text, clauses = re.subn(r"^package %s$" % package, "package main", (go.ASSETS / name).read_text(), flags=re.M)
            self.assertEqual(clauses, 1)
            (base / name.replace("/", "_")).write_text(text)
        (base / "go.mod").write_text("module example.com/limited\n\ngo 1.21\n")
        (base / "main.go").write_text("""package main

import (
	"fmt"
	"time"
)

func short(read func() float64) int {
	found := 0
	for round := 0; round < 200; round++ {
		before, begun := read(), time.Now()
		for time.Since(begun) < 200*time.Microsecond {
		}
		if read()-before < 50e-6 {
			found++
		}
	}
	return found
}

func main() {
	fmt.Println(short(processorSeconds), short(func() float64 { return float64(processor()) / 1e9 }))
}
""")
        built = subprocess.run([GO, "build", "-o", "limited", "."], cwd=str(base), capture_output=True, text=True, timeout=600,
                               env=directly(base))
        self.assertEqual(built.returncode, 0, built.stderr)

        def with_a_limit():
            limited()
            hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            resource.setrlimit(resource.RLIMIT_CPU, (3600 if hard == resource.RLIM_INFINITY else min(3600, hard), hard))

        done = subprocess.run([str(base / "limited")], capture_output=True, text=True, timeout=120, preexec_fn=with_a_limit)
        self.assertEqual(done.returncode, 0, done.stderr)
        runner, slowdown = (int(number) for number in done.stdout.split())
        # Without the thread's clock some 160 of the 200 read short; with it, only a round the machine took the
        # processor away in.
        self.assertLess(runner, 100, done.stdout)
        self.assertLess(slowdown, 100, done.stdout)

    def test_names_that_cannot_be_reported_are_refused_by_each_program(self):
        tree = tree_of(self.base, {"toy.go": "package toy\n"})
        for kind, call, name in (("scenario", 'nanolize.Scenario(%s, func() string { return "" })', "twice"),
                                 ("scenario", 'nanolize.Scenario(%s, func() string { return "" })', "not a name"),
                                 ("benchmark", "nanolize.Bench(%s, func() {})", "n" * 181)):
            (tree / ".designed").mkdir(exist_ok=True)
            registered = "\n".join("\t" + call % json.dumps(name) for _ in range(2 if name == "twice" else 1))
            (tree / ".designed" / "file.go").write_text("//go:build nanolize\n\npackage file\n\nimport \"nanolize\"\n\nfunc init() {\n%s\n}\n" % registered)
            program = self.built(tree, kind, ".designed/file.go")["program"]
            path = self.base / "report.json"
            done = run(program, "--report", str(path), cwd=tree)
            self.assertEqual(done.returncode, 1, name)
            self.assertRegex(done.stderr, "registered twice" if name == "twice" else "no identifier of at most 180 characters")
            written = json.loads(path.read_text())
            self.assertEqual((written["loaded"], written["cases"], written["error"]), (False, [], {"type": "NameError", "importing": False}))

    def test_a_module_at_a_major_version_and_the_trees_own_replacements_are_built_against(self):
        # A module path that names its major version: the shell requires it at that version, or nothing builds.
        designed = ("//go:build nanolize\n\npackage file\n\nimport (\n\t\"fmt\"\n\t\"nanolize\"\n\n\ttoy \"%s\"\n)\n\n"
                    "func init() { nanolize.Scenario(\"sum\", func() string { return fmt.Sprint(toy.Sum()) }) }\n")
        tree = tree_of(self.base / "v2", {"toy.go": "package toy\n\nfunc Sum() int { return 2 }\n",
                                          ".designed/scenario_sum.go": designed % "example.com/toy/v2"}, module="example.com/toy/v2")
        path = self.base / "report.json"
        run(self.built(tree, "scenario", ".designed/scenario_sum.go", "out-v2")["program"], "--report", str(path), cwd=tree)
        self.assertEqual(json.loads(path.read_text())["cases"][0]["observed"]["returned"], "2")
        # The tree replaces a module by a directory of its own, and a workspace file names a sibling module: the
        # program is built against those, as the project's own build is (no proxy is asked: there is none).
        tree = tree_of(self.base / "replaced", {
            "go.mod": "module example.com/toy\n\ngo 1.22\n\nrequire (\n\texample.com/dep v1.0.0\n\texample.com/sibling v0.0.0\n)\n\n"
                      "replace example.com/dep => ./dep\n\nexclude example.com/unused v1.2.3\n",
            "go.work": "go 1.22\n\nuse (\n\t.\n\t./sibling\n)\n",
            "toy.go": "package toy\n\nimport (\n\t\"example.com/dep\"\n\t\"example.com/sibling\"\n)\n\nfunc Sum() int { return dep.Value + sibling.Value }\n",
            "dep/go.mod": "module example.com/dep\n", "dep/dep.go": "package dep\n\nconst Value = 40\n",
            "sibling/go.mod": "module example.com/sibling\n", "sibling/sibling.go": "package sibling\n\nconst Value = 2\n",
            ".designed/scenario_sum.go": designed % "example.com/toy"})
        offline = {**environment(), "GOPROXY": "off", "GOFLAGS": "-mod=mod"}
        built = go.build(tree, go.default_shell(tree), "scenario", [".designed/scenario_sum.go"], self.base / "out-replaced", env=offline)
        self.assertEqual(built["status"], "built", built["log_tail"])
        run(built["program"], "--report", str(path), cwd=tree)
        self.assertEqual(json.loads(path.read_text())["cases"][0]["observed"]["returned"], "42")
        shell = (Path(built["program"]).parent / "shell" / "go.mod").read_text()
        self.assertIn("go 1.22\n", shell)  # the tree's Go version where it is newer than the verifier's sources need
        self.assertIn("exclude example.com/unused v1.2.3\n", shell)
        self.assertEqual(sorted(str(entry.relative_to(tree)) for entry in tree.rglob("*") if entry.is_file()),
                         [".designed/scenario_sum.go", "dep/dep.go", "dep/go.mod", "go.mod", "go.work", "sibling/go.mod",
                          "sibling/sibling.go", "toy.go"])  # no go.sum, no go.work.sum: nothing was written into the tree

    def test_slowed_and_knocked_name_what_was_compiled_so_and_two_builds_at_once_follow_each_other(self):
        tree = toy(self.base)
        (tree / "doc.go").write_text("// Package toy is a toy.\npackage toy\n")
        (tree / "alpha_test.go").write_text("package toy\n\nfunc helper() int { return 1 }\n")  # the project's own test file
        (tree / "testdata").mkdir()
        (tree / "testdata" / "t.go").write_text("package t\n\nfunc T() int { return 1 }\n")
        given = []

        def execute(argv, **more):
            given.append(list(argv))
            return common.execute(argv, **more)
        built = go.build(tree, go.default_shell(tree), "test", [".designed/toy_test.go"], self.base / "out", env=environment(),
                         unoptimised=["example.com/toy", "example.com/toy/testdata", "example.com/absent"],
                         knock=["beta.go", "doc.go", "alpha_test.go"], slow=["alpha.go", "testdata/t.go", "alpha_test.go"], jobs=2,
                         execute=execute)
        # A file under testdata is given a statement by the tool, but it is no file of the build: the verifier's
        # package is not reached from there, and units() does not name it.
        self.assertEqual((built["status"], built["unoptimised"], built["knocked"]), ("built", ["example.com/toy"], ["beta.go"]))
        self.assertEqual(built["slowed"], ["alpha.go"])
        compiling = next(argv for argv in given if argv[:3] == ["go", "test", "-c"])
        self.assertEqual([word for word in compiling if word.startswith("-gcflags")], ["-gcflags=example.com/toy=-N -l"])
        self.assertEqual(compiling[compiling.index("-p") + 1], "2")
        # Two builds into one directory at the same moment: each answers with a result.
        import threading
        results = []
        threads = [threading.Thread(target=lambda: results.append(
            go.build(tree, go.default_shell(tree), "benchmark", [".designed/bench_toy.go"], self.base / "out-two", env=environment())))
            for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(300)
        self.assertEqual([result["status"] for result in results], ["built", "built"])


WORK = """package toy

import "time"

var table = [4]int{1, 2, 3, 4}

func step(value int) int { return value*31 + table[value&3] }

// Work is a loop of arithmetic: some milliseconds for a few million rounds.
func Work(count int) int {
	total := 0
	for index := 0; index < count; index++ {
		total += (index*31 + table[index&3]) & 7
	}
	return total
}

// Steps does the same work through a function of the file for every round.
func Steps(count int) int {
	total := 0
	for index := 0; index < count; index++ {
		total += step(index) & 7
	}
	return total
}

// Twice enters the file's functions inside one of them, three deep: the time is taken once.
func Twice(count int) int { return half(count) + half(count) }

func half(count int) int { return quarter(count/2) + quarter(count/2) }

func quarter(count int) int { return Work(count/2) + Work(count/2) }

// Largest is generic: it is compiled where it is called with its types.
func Largest[T int | float64](values []T, rounds int) T {
	best := values[0]
	for round := 0; round < rounds; round++ {
		for _, value := range values {
			if value > best {
				best = value
			}
		}
	}
	return best
}

// Naps only waits.
func Naps() { time.Sleep(20 * time.Millisecond) }

// Panics leaves by a panic.
func Panics() { panic("left by a panic") }

// Tiny is a function of a nanosecond.
func Tiny(value int) int { return value + 1 }
"""
OTHER = """package toy

// Other is the neighbour's work, in the same package.
func Other(count int) int {
	total := 0
	for index := 0; index < count; index++ {
		total += (index*17 + 3) & 7
	}
	return total
}
"""
SLOW_BENCH = """//go:build nanolize

package slow

import (
	"nanolize"

	"example.com/toy"
)

var sink int

var numbers = func() []int {
	made := make([]int, 4096)
	for index := range made {
		made[index] = index * 7 % 1013
	}
	return made
}()

func init() {
	nanolize.Bench("work", func() { sink += toy.Work(3000000) })
	nanolize.Bench("steps", func() { sink += toy.Steps(300000) })
	nanolize.Bench("twice", func() { sink += toy.Twice(3000000) })
	nanolize.Bench("generic", func() { sink += toy.Largest(numbers, 1500) })
	nanolize.Bench("naps", func() { toy.Naps() })
	nanolize.Bench("other", func() { sink += toy.Other(3000000) })
	nanolize.Bench("after_panic", func() {
		func() {
			defer func() { recover() }()
			toy.Panics()
		}()
		sink += toy.Work(3000000)
	})
	nanolize.Bench("tiny", func() {
		for index := 0; index < 1000000; index++ {
			sink += toy.Tiny(index)
		}
	})
}
"""
SLOW_TEST = """//go:build nanolize

package slow_test

import (
	"testing"

	"example.com/toy"
)

func TestWork(t *testing.T) {
	if toy.Work(4) != 4 || toy.Twice(16) != 32 || toy.Tiny(1) != 2 {
		t.Fatal("a slowed function gives another answer")
	}
}
"""


TIMED = 5  # the timed calls a run of these tests asks for
RAN = TIMED + 1  # how often the benchmark program then calls a workload: once before the timed calls


@unittest.skipIf(GO is None, "go is not on PATH")
class SlowTests(unittest.TestCase):
    """The slowdown by file: one tree with two files of one package, built once for each arm.

    The tests hold what the guards decided, read from the counts the slowdown's package keeps in the file that
    ``NANOLIZE_SLOW_COUNTS`` names: the calls whose time it took, the calls it passed over, what it set out to
    spend. Those are the same on every machine. A clock is asked one thing only (``slower``): two programs that
    differ in more than the factor differ in where the compiler put their code, and on some processors that alone
    is a factor of two for the same loop, in either direction.
    """

    ARMS = {"plain": {}, "zero": {"slow": ["work.go"], "factor": 0}, "once": {"slow": ["work.go"], "factor": 1},
            "thrice": {"slow": ["work.go"], "factor": 3}, "other": {"slow": ["other.go"], "factor": 1},
            "other_zero": {"slow": ["other.go"], "factor": 0}}

    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp(prefix="nanolize-go-slow-"))
        cls.addClassCleanup(shutil.rmtree, str(cls.base), True)
        cls.tree = tree_of(cls.base, {"work.go": WORK, "other.go": OTHER, ".designed/bench_slow.go": SLOW_BENCH,
                                      ".designed/slow_test.go": SLOW_TEST})
        cls.spec = go.default_shell(cls.tree)
        cls.before = sorted((str(path.relative_to(cls.tree)), path.read_bytes()) for path in cls.tree.rglob("*") if path.is_file())
        cls.built, cls.counted = {}, {}
        for label, arm in cls.ARMS.items():
            cls.built[label] = go.build(cls.tree, cls.spec, "benchmark", [".designed/bench_slow.go"], cls.base / "out",
                                        env=environment(), **arm)

    def ran(self, arm, name, counts=None):
        """The program of ``arm`` runs the workload ``name`` alone, ``RAN`` times; its case of the report."""
        report = self.base / ("%s-%s.json" % (arm, name))
        done = run(self.built[arm]["program"], "--report", str(report), "--only", "bench_" + name,
                   "--calls", json.dumps({"bench_" + name: TIMED}), cwd=self.tree,
                   env={**environment(), **({go.SLOW_COUNTS: str(counts)} if counts else {})})
        self.assertEqual(done.returncode, 0, done.stderr)
        case = performance.read(report)["cases"]["bench_" + name]
        self.assertEqual(len(case["processor_seconds"]), TIMED)
        return case

    def counts(self, arm, name):
        """What the guards counted while the program of ``arm`` ran the workload ``name`` alone (kept for the class)."""
        if (arm, name) not in self.counted:
            path = self.base / ("%s-%s.counts" % (arm, name))
            started = time.monotonic()
            case = self.ran(arm, name, path)
            lasted = time.monotonic() - started
            self.assertEqual(path.stat().st_size, 64)  # eight numbers of eight bytes
            self.counted[(arm, name)] = {**go.slow_counts(path), "lasted": lasted, "waited": min(case["seconds"])}
        return self.counted[(arm, name)]

    def owed(self, counts, factor):
        """What the guards set out to spend is the factor times the time they counted and the marking of every
        call, each call's rounded down; the factor is the build's."""
        self.assertEqual(counts["factor"], round(factor * 1e6), counts)
        self.assertGreater(counts["marking"], 0, counts)
        due = factor * (counts["seen"] + counts["calls"] * counts["marking"])
        self.assertTrue(due - counts["calls"] <= counts["spend"] <= due, (due, counts))

    def slower(self, name, slowed, against, attempts=5):
        """The one thing a clock is asked: a program takes more than 1.3 times the processor time of the same
        program at a smaller factor (it should take twice), by the least of the timed calls, in one of several
        attempts. One-sided and wide, between two programs whose code is the same, and no time is divided by."""
        shown = []
        for attempt in range(attempts):
            fast = min(self.ran(against, name)["processor_seconds"])
            slow = min(self.ran(slowed, name)["processor_seconds"])
            shown.append((slow, fast))
            if slow > 1.3 * fast:
                return
        self.fail("%s: %s never took more than 1.3 times what %s took: %s" % (name, slowed, against, shown))

    def test_every_arm_is_built_and_names_the_files_it_slowed(self):
        self.assertEqual({label: built["status"] for label, built in self.built.items()}, dict.fromkeys(self.ARMS, "built"),
                         [built["log_tail"] for built in self.built.values()])
        self.assertEqual({label: built["slowed"] for label, built in self.built.items()},
                         {"plain": [], "zero": ["work.go"], "once": ["work.go"], "thrice": ["work.go"], "other": ["other.go"],
                          "other_zero": ["other.go"]})
        # Arms that differ in the factor alone are programs of their own, side by side.
        self.assertEqual(len({built["program"] for built in self.built.values()}), 6)
        # The files a build slowed are files units() names: a job holds the one against the other.
        self.assertEqual(go.units(self.tree, self.spec, ["work.go", "other.go"])["slow"], ["other.go", "work.go"])
        # Nothing of it is in the tree: the changed copies and the verifier's package are the build's own.
        self.assertEqual(sorted((str(path.relative_to(self.tree)), path.read_bytes()) for path in self.tree.rglob("*") if path.is_file()),
                         self.before)

    def test_a_slowed_file_takes_its_time_again_as_often_as_the_factor_says(self):
        for arm, factor in (("once", 1), ("thrice", 3)):
            counts = self.counts(arm, "work")
            # Every call of the workload is one outermost call of the slowed file, and its time was counted.
            self.assertEqual((counts["calls"], counts["below"]), (RAN, 0), counts)
            self.assertGreater(counts["seen"], 0, counts)
            self.owed(counts, factor)
        self.slower("work", "once", "zero")
        self.slower("work", "thrice", "once")

    def test_a_factor_of_nothing_marks_and_spends_nothing(self):
        # The same guards are entered as with a factor, the same calls are taken and passed over, and nothing is
        # owed: what the unslowed arms of a comparison are built with.
        for name in ("work", "steps", "twice", "generic", "naps", "after_panic", "tiny"):
            zero, once = self.counts("zero", name), self.counts("once", name)
            self.assertEqual((zero["calls"], zero["below"]), (once["calls"], once["below"]), name)
            self.assertGreater(zero["calls"], 0, name)
            self.assertEqual((zero["spend"], zero["factor"]), (0, 0), (name, zero))
            self.owed(zero, 0)

    def test_the_neighbours_file_in_the_same_package_is_not_slowed_and_does_not_slow(self):
        # other.go slowed: work.go's workload enters no guard, so nothing is counted and nothing is owed.
        beside = self.counts("other", "work")
        self.assertEqual([beside[key] for key in ("calls", "below", "seen", "spend", "read")], [0] * 5, beside)
        # other.go's own workload is taken, and owes its time once; at factor 0 it owes nothing.
        own = self.counts("other", "other")
        self.assertEqual((own["calls"], own["below"]), (RAN, 0), own)
        self.owed(own, 1)
        self.owed(self.counts("other_zero", "other"), 0)
        # work.go slowed: other.go's workload enters no guard.
        beside = self.counts("once", "other")
        self.assertEqual([beside[key] for key in ("calls", "below", "seen", "spend", "read")], [0] * 5, beside)
        # A program without a slowed file has nothing of the slowdown in it: nobody keeps counts.
        path = self.base / "plain.counts"
        self.ran("plain", "work", path)
        self.assertFalse(path.exists())
        self.assertIsNone(go.slow_counts(path))
        path.write_bytes(b"not the counts")
        self.assertIsNone(go.slow_counts(path))
        # The reader is the common layer's, for every toolkit that slows by statement: one file, one order.
        self.assertIs(go.slow_counts, common.slow_counts)
        self.assertEqual((go.SLOW_COUNTS, go.SLOW_COUNTED), (common.SLOW_COUNTS, common.SLOW_COUNTED))
        path.write_bytes(struct.pack("=8q", 6, 84, 1000, 2000, 1, 3, 70, 2000000))
        self.assertEqual(common.slow_counts(path), {"calls": 6, "below": 84, "seen": 1000, "spend": 2000, "held": 1,
                                                    "read": 3, "marking": 70, "factor": 2000000})

    def test_a_call_below_the_outermost_is_counted_once(self):
        # Twice enters functions of its file three deep (two, four and eight calls below it): the outermost call's
        # time is taken, once, and the fourteen below are passed over.
        for arm, factor in (("zero", 0), ("once", 1)):
            counts = self.counts(arm, "twice")
            self.assertEqual((counts["calls"], counts["below"]), (RAN, 14 * RAN), counts)
            self.owed(counts, factor)

    def test_a_generic_function_is_slowed_like_any_other(self):
        counts = self.counts("once", "generic")
        self.assertEqual((counts["calls"], counts["below"]), (RAN, 0), counts)
        self.assertGreater(counts["seen"], 0, counts)
        self.owed(counts, 1)

    def test_a_function_that_only_waits_is_not_slowed(self):
        # Twenty milliseconds of sleep use no processor time: every call's time was cut to what the process used
        # meanwhile, which is a small part of the wait (held against a quarter of it), and that is what is owed.
        counts = self.counts("once", "naps")
        self.assertGreaterEqual(counts["waited"], 0.019)  # it did wait
        self.assertEqual((counts["calls"], counts["held"]), (RAN, RAN), counts)
        self.assertLess(counts["seen"], RAN * 0.005e9, counts)
        self.owed(counts, 1)

    def test_a_function_left_by_a_panic_leaves_the_count_right(self):
        # The workload enters a function that panics and then one that works: both are outermost calls. A count
        # the panic left standing would make the second a call below the first.
        counts = self.counts("once", "after_panic")
        self.assertEqual((counts["calls"], counts["below"]), (2 * RAN, 0), counts)
        self.owed(counts, 1)

    def test_a_marked_function_called_inside_the_file_is_passed_over_whatever_the_factor(self):
        # Steps calls a function of its own file for every round: with the mark that function is no longer built
        # into its caller and counts its entry and its leaving, some nanoseconds a call, the same with factor 0
        # and with factor 1. That is why the unslowed arms of a comparison are built with factor 0: against them
        # the slowed arm takes its time again, no more.
        for arm, factor in (("zero", 0), ("once", 1)):
            counts = self.counts(arm, "steps")
            self.assertEqual((counts["calls"], counts["below"]), (RAN, 300000 * RAN), counts)
            self.owed(counts, factor)

    def test_a_function_of_a_nanosecond_is_slowed_too_and_the_processor_time_is_not_read_for_every_call(self):
        # A million calls from outside the file, each an outermost call that owes its own short time and its
        # marking. The processor time is read at an entry no more often than every tenth of a millisecond, however
        # many calls there are: held against the time the whole program ran, which can only be longer.
        counts = self.counts("once", "tiny")
        self.assertEqual((counts["calls"], counts["below"]), (1000000 * RAN, 0), counts)
        self.owed(counts, 1)
        self.assertTrue(1 <= counts["read"] <= counts["lasted"] / 1e-4 + 1, counts)
        # A spending that short is counted by the steady clock: it is spent all the same.
        self.slower("tiny", "once", "zero")

    def test_a_designed_test_passes_with_its_file_slowed_and_a_file_is_not_slowed_and_knocked_at_once(self):
        built = go.build(self.tree, self.spec, "test", [".designed/slow_test.go"], self.base / "out", env=environment(),
                         slow=["work.go"], factor=1)
        self.assertEqual((built["status"], built["slowed"]), ("built", ["work.go"]), built["log_tail"])
        path = self.base / "slow.xml"
        done = run(built["program"], "--report", str(path), cwd=self.tree)
        self.assertEqual((done.returncode, leaf_test_validity.parse_junit(path)["case_status"]),
                         (0, {".designed/slow_test.go::TestWork": "passed"}))
        with self.assertRaisesRegex(ValueError, "slowed and knocked out at once: work.go"):
            go.build(self.tree, self.spec, "test", [".designed/slow_test.go"], self.base / "out", slow=["work.go"], knock=["work.go"])
        for wrong in (-1, True, "2", float("inf")):
            with self.assertRaisesRegex(ValueError, "factor must be"):
                go.build(self.tree, self.spec, "test", [".designed/slow_test.go"], self.base / "out", slow=["work.go"], factor=wrong)

    def test_the_common_layers_marks_carry_the_files_and_the_factor_to_the_build(self):
        from nanolize import compiled
        tree = tree_of(self.base / "marked", {"work.go": WORK, "other.go": OTHER, ".designed/bench_slow.go": SLOW_BENCH})
        argv = compiled.command("go", "benchmark", go.default_shell(tree), [".designed/bench_slow.go"], "{junit_path}")
        programs = {}
        for label, marks in (("zero", {"slow": ["work.go"], "factor": 0}), ("once", {"slow": ["work.go"], "factor": 1}),
                             ("default", {"slow": ["work.go"]}), ("plain", {})):
            compiled.mark(tree, "go", **marks)
            self.assertEqual(compiled.marked(tree, "go"), {"slow": marks.get("slow", []), "knock": [],
                                                           **({"factor": float(marks["factor"])} if "factor" in marks else {})})
            environment_before = dict(os.environ)
            os.environ.update(environment())
            try:
                built = compiled.built(tree, argv)
            finally:
                os.environ.clear()
                os.environ.update(environment_before)
            self.assertEqual((built["status"], built["slowed"]), ("built", marks.get("slow", [])), built["log_tail"])
            programs[label] = built["argv"][0]
        # The factor is part of what a program is: an arm at 0 and an arm at 1 are two programs; without a factor
        # in the marks the toolkit's own (once) is taken, which is the arm at 1.
        self.assertEqual((len(set(programs.values())), programs["default"]), (3, programs["once"]))
        with self.assertRaisesRegex(ValueError, "factor must be"):
            compiled.mark(tree, "go", slow=["work.go"], factor=-1)


TICK = 23  # nanoseconds one reading of a clock takes, in the clocks below
MILLI, MICRO = 1000000, 1000
CLOCKS = """package nanolizeslow

// The test's clocks in place of the machine's: time passes only where a clock is read (Tick for
// every reading) and where the test says that the program works or waits.
var (
	Now, Used int64 = 1, 1 // the steady clock and the processor's, in nanoseconds
	Tick      int64 = %d
	StandAt   int64 = -1 // the processor time at which the process is next taken off the processor
	StandFor  int64      // for how long: the steady clock goes on, the processor's stands
	Readings  int64      // readings of the steady clock so far
	JumpAt    int64 = %d // the reading of the steady clock before which the process is taken off the processor
	JumpBy    int64 = %d // for how long
	factor          = 1.0
)

func pass(by int64) {
	if StandAt >= 0 && Used+by >= StandAt {
		Now, StandAt = Now+StandFor, -1
	}
	Now, Used = Now+by, Used+by
}

func steady() int64 {
	if Readings++; Readings == JumpAt {
		Now += JumpBy
	}
	pass(Tick)
	return Now
}

func processor() int64 { pass(Tick); return Used }

// Work is processor time the program uses; Wait is time in which it uses none.
func Work(by int64) { pass(by) }
func Wait(by int64) { Now += by }

// Counts is what the guards counted so far; SetFactor is the factor from here on.
func Counts() []int64          { return append([]int64(nil), counts[:]...) }
func SetFactor(factor float64) { spending = factor }
"""
CLOCKED = """package main

import (
	"encoding/json"
	"os"

	slow "example.com/clocked/nanolizeslow"
)

func marked(body func()) { defer slow.Leave(slow.Enter()); body() }

type shown struct {
	Name      string
	Now, Used int64   // what passed on the two clocks
	Counts    []int64 // what was counted meanwhile
}

var all []shown

func show(name string, run func()) {
	now, used, counts := slow.Now, slow.Used, slow.Counts()
	run()
	after := slow.Counts()
	for index := range after {
		after[index] -= counts[index]
	}
	all = append(all, shown{name, slow.Now - now, slow.Used - used, after})
}

const (
	micro = int64(1000)
	milli = int64(1000000)
)

func main() {
	all = append(all, shown{"start", 0, 0, slow.Counts()})
	for _, factor := range []float64{0, 1, 3} {
		slow.SetFactor(factor)
		name := map[float64]string{0: "zero", 1: "once", 3: "thrice"}[factor]
		show("long_"+name, func() { marked(func() { slow.Work(3 * milli) }) })
		show("nested_"+name, func() {
			marked(func() {
				marked(func() { slow.Work(milli) })
				marked(func() { slow.Work(milli) })
			})
		})
		slow.Work(milli)
		show("short_"+name, func() {
			for index := 0; index < 1000; index++ {
				marked(func() { slow.Work(40) })
			}
		})
		slow.Work(milli)
	}
	slow.SetFactor(1)
	// The process is taken off the processor for five milliseconds, one millisecond into the spending.
	slow.StandAt, slow.StandFor = slow.Used+4*milli, 5*milli
	show("stands", func() { marked(func() { slow.Work(3 * milli) }) })
	slow.Work(milli)
	show("waits", func() { marked(func() { slow.Wait(20 * milli); slow.Work(200 * micro) }) })
	slow.Work(milli)
	show("waits_briefly", func() { marked(func() { slow.Wait(500 * micro) }) })
	// A reading of the processor time at an entry, then work outside the slowed code for less than a
	// reading is good for, then a call that waits.
	slow.Work(milli)
	marked(func() {})
	slow.Work(50 * micro)
	show("counted_on", func() { marked(func() { slow.Wait(20 * milli); slow.Work(200 * micro) }) })
	// The process waits outside the slowed code for longer than a reading is good for.
	slow.Wait(20 * milli)
	show("read_again", func() { marked(func() { slow.Wait(20 * milli); slow.Work(200 * micro) }) })
	slow.SetFactor(0)
	slow.Work(milli)
	show("many", func() {
		for index := 0; index < 2000; index++ {
			marked(func() { slow.Work(micro) })
		}
	})
	// A short spending in which the process is taken off the processor for a millisecond.
	slow.SetFactor(1)
	slow.Work(milli)
	show("overrun", func() {
		marked(func() { slow.Work(40); slow.StandAt, slow.StandFor = slow.Used+2*slow.Tick+1, milli })
	})
	show("after_overrun", func() {
		for index := 0; index < 100; index++ {
			marked(func() { slow.Work(40) })
		}
	})
	json.NewEncoder(os.Stdout).Encode(all)
}
"""
@unittest.skipIf(GO is None, "go is not on PATH")
class SlowClockTests(unittest.TestCase):
    """The slowdown's rules of time, held against clocks of the test's own: the package's source with the two
    clocks of the machine replaced by two the test moves. A reading of a clock takes ``TICK`` nanoseconds, the
    program works and waits for as long as the test says, and the process is taken off the processor when the test
    says. So every number is the same on every machine, and a rule that only a clock shows is held exactly."""

    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp(prefix="nanolize-go-clocked-"))
        cls.addClassCleanup(shutil.rmtree, str(cls.base), True)
        package = cls.base / "nanolizeslow"
        package.mkdir()
        for path in sorted((go.ASSETS / "slow").iterdir()):
            if path.name != "clock.go" and not path.name.startswith("processor_"):  # the machine's clocks
                shutil.copyfile(path, package / path.name)
        (cls.base / "go.mod").write_text("module example.com/clocked\n\ngo 1.21\n")
        (cls.base / "main.go").write_text(CLOCKED)
        # Two programs: one whose clocks only go as the test says, and one in which the process is taken off the
        # processor for a millisecond while the package measures its marking at the start (in the first of its
        # eight rounds, before the first reading of the fifty-first call: 1 + 2 * 50 readings came before).
        cls.shown, cls.disturbed = (cls.program(package, name, *jump) for name, jump in (("clocked", (-1, 0)), ("disturbed", (102, MILLI))))

    @classmethod
    def program(cls, package, name, at, by):
        (package / "clocks.go").write_text(CLOCKS % (TICK, at, by))
        built = subprocess.run([GO, "build", "-o", name, "."], cwd=str(cls.base), capture_output=True, text=True,
                               timeout=600, env=directly(cls.base))
        assert built.returncode == 0, built.stderr
        done = run(cls.base / name, cwd=cls.base)
        assert done.returncode == 0, done.stderr
        return {item["Name"]: {"now": item["Now"], "used": item["Used"], **dict(zip(go.SLOW_COUNTED, item["Counts"]))}
                for item in json.loads(done.stdout)}

    def test_what_the_marking_takes_is_measured_less_what_its_own_readings_see(self):
        # A marked call with nothing in it reads the steady clock twice. The second reading is seen between the
        # two; the first is not: one reading is what the marking takes beyond what it sees.
        self.assertEqual(self.shown["start"]["marking"], TICK)
        # The least of eight rounds: a round in which the process was taken off the processor counts for nothing.
        self.assertEqual(self.disturbed["start"]["marking"], TICK)
        # The eight thousand calls of that measuring are not the program's: the counts begin after it.
        for shown in (self.shown["start"], self.disturbed["start"]):
            self.assertEqual([shown[key] for key in ("calls", "below", "seen", "spend", "held", "read", "factor")],
                             [0, 0, 0, 0, 0, 0, 1000000], shown)

    def test_a_call_takes_its_time_again_as_often_as_the_factor_says_and_calls_below_it_once(self):
        for label, factor in (("zero", 0), ("once", 1), ("thrice", 3)):
            for name, work, below in (("long_", 3 * MILLI, 0), ("nested_", 2 * MILLI, 2)):
                shown = self.shown[name + label]
                self.assertEqual((shown["calls"], shown["below"]), (1, below), shown)
                # What was counted is the work and the readings between the entry and the leaving.
                self.assertTrue(work <= shown["seen"] <= work + 3 * TICK, shown)
                # What is owed is the factor times that and the marking; the processor time the call used is the
                # work, what was owed, and some readings.
                self.assertEqual(shown["spend"], factor * (shown["seen"] + TICK), shown)
                self.assertTrue(0 <= shown["used"] - work - shown["spend"] <= 10 * TICK, shown)

    def test_short_calls_together_spend_what_they_owe(self):
        # A thousand calls of forty nanoseconds. A spending that short ends with a reading of the clock, which
        # goes on beyond what was owed: that is taken off the next call's, so the thousand together spend what
        # they owe and not a part of a reading more for every call.
        plain = self.shown["short_zero"]
        self.assertEqual((plain["calls"], plain["spend"]), (1000, 0), plain)
        for label, factor in (("once", 1), ("thrice", 3)):
            shown = self.shown["short_" + label]
            self.assertEqual((shown["calls"], shown["below"]), (1000, 0), shown)
            self.assertEqual(shown["spend"], factor * (shown["seen"] + 1000 * TICK), shown)
            spent = shown["used"] - plain["used"]
            self.assertTrue(abs(spent - shown["spend"]) <= MICRO + 5 * TICK, (spent, shown))

    def test_time_off_the_processor_is_not_time_spent(self):
        # The process is taken off the processor for five milliseconds while it spends three: the work that was
        # owed is done all the same, by the processor's clock.
        shown = self.shown["stands"]
        self.assertEqual(shown["now"] - shown["used"], 5 * MILLI, shown)
        self.assertEqual(shown["spend"], shown["seen"] + TICK, shown)
        self.assertTrue(0 <= shown["used"] - 3 * MILLI - shown["spend"] <= 10 * TICK, shown)

    def test_a_wait_of_more_than_a_millisecond_is_not_counted_and_a_shorter_one_is(self):
        shown = self.shown["waits"]  # twenty milliseconds of waiting and a fifth of a millisecond of work
        self.assertEqual((shown["calls"], shown["held"]), (1, 1), shown)
        self.assertTrue(200 * MICRO <= shown["seen"] <= 200 * MICRO + 3 * TICK, shown)
        self.assertEqual(shown["spend"], shown["seen"] + TICK, shown)
        shown = self.shown["waits_briefly"]  # half a millisecond: the processor time is not asked for
        self.assertEqual((shown["calls"], shown["held"]), (1, 0), shown)
        self.assertGreaterEqual(shown["seen"], 500 * MICRO, shown)

    def test_the_processor_time_at_an_entry_is_counted_on_from_a_reading_that_is_good_for_a_tenth_of_a_millisecond(self):
        # Fifty microseconds of work after the last reading: no new reading at the entry, and those fifty
        # microseconds are not taken for work of the call.
        shown = self.shown["counted_on"]
        self.assertEqual((shown["read"], shown["held"]), (0, 1), shown)
        self.assertTrue(200 * MICRO <= shown["seen"] <= 200 * MICRO + 3 * TICK, shown)
        # Twenty milliseconds of waiting after the last reading: counted on, they would be processor time the
        # process did not use. The entry reads again.
        shown = self.shown["read_again"]
        self.assertEqual((shown["read"], shown["held"]), (1, 1), shown)
        self.assertTrue(200 * MICRO <= shown["seen"] <= 200 * MICRO + 3 * TICK, shown)
        # Two thousand calls of a microsecond: a reading for every tenth of a millisecond that passed, no more.
        shown = self.shown["many"]
        self.assertEqual(shown["calls"], 2000, shown)
        self.assertTrue(2 <= shown["read"] <= shown["now"] / (MILLI / 10) + 1, shown)

    def test_at_most_a_microsecond_of_what_a_short_spending_went_on_is_taken_off_the_next_calls(self):
        # The process is taken off the processor for a millisecond inside one short spending (not inside the
        # call: its time is the forty nanoseconds and its readings).
        shown = self.shown["overrun"]
        self.assertEqual(shown["now"] - shown["used"], MILLI, shown)
        self.assertLessEqual(shown["seen"], 40 + 3 * TICK, shown)
        # The hundred calls after it spend what they owe less one microsecond: without the limit they would
        # spend nothing for a millisecond, and without the carrying they would spend all of it.
        shown, plain = self.shown["after_overrun"], self.shown["short_zero"]
        spent = shown["used"] - plain["used"] * 100 / 1000
        self.assertTrue(abs(spent - (shown["spend"] - MICRO)) <= 5 * TICK, (spent, shown))


if __name__ == "__main__":
    unittest.main()
