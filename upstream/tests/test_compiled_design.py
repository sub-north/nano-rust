# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test design for leaves of a compiled language (C/C++, Rust, Go): which leaves are asked for files of
their own language, how their files are named, gated and read, and what their sessions, their reviews
and the job's rules before a Submit say of them.

Nothing is built here. The toolkits read designed files from their text (cases, check_file), which needs
no compiler; the run that is made before any designer of a language is asked and the trial of the
designed files are stand-ins. tests/test_compiled_design_job.py designs, builds and knocks out for real
where the compilers are on PATH."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_validity import POLICY

from nanolize import (compiled, design_static, ecosystems, effort_runner, execution, execution_readiness, languages,
                      leaf_test_design, prompts)
from nanolize import verification as core
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import freeze
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import leaf_languages, validate_policy

SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}
RUN_ONE = "import sys\nopen(sys.argv[2], 'w').write('<testsuite/>')\n"
GO_TEST = ('//go:build nanolize\n\npackage calc_test\n\nimport (\n\t"testing"\n\n\t"example.test/calc/calc"\n)\n\n'
           "// Two small numbers.\nfunc TestAdd(t *testing.T) {\n\tif calc.Add(2, 3) != 5 {\n\t\tt.Fatal(\"2+3\")\n\t}\n}\n\n"
           "func TestAddZero(t *testing.T) {\n\tif calc.Add(0, 0) != 0 {\n\t\tt.Fatal(\"0+0\")\n\t}\n}\n")
GO_SCENARIO = ('//go:build nanolize\n\npackage shown\n\nimport (\n\t"fmt"\n\n\t"example.test/calc/calc"\n\t"nanolize"\n)\n\n'
               'func init() {\n\tnanolize.Scenario("add_negative", func() string { return fmt.Sprint(calc.Add(-2, -3)) })\n}\n')
CPP_TEST = ('#include "nanolize.h"\n\nextern "C" {\n#include "sum.h"\n}\n\n'
            "NANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(sum(2, 3) == 5); }\n")
CPP_SCENARIO = ('#include "nanolize.h"\n#include <string>\n\nextern "C" {\n#include "sum.h"\n}\n\n'
                "NANOLIZE_SCENARIO(sum_of_negatives) { return std::to_string(sum(-2, -3)); }\n")
RUST_TEST = ("use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n        // Two small numbers.\n"
             '        ("add_two", add_two),\n        ("add_zero", add_zero),\n    ]\n}\n\n'
             "fn add_two() {\n    assert_eq!(add(2, 3), 5);\n}\n\nfn add_zero() {\n    assert_eq!(add(0, 0), 0);\n}\n")
RUST_SCENARIO = ("use calc::add;\n\npub fn scenarios() -> Vec<(&'static str, fn() -> String)> {\n"
                 '    vec![("add_negative", add_negative)]\n}\n\nfn add_negative() -> String {\n    add(-2, -3).to_string()\n}\n')
PY_TEST = "import gen\n\n\ndef test_make():\n    assert gen.make() == 1\n"
# What each language's instructions name as refused before any build: a word of the instructions, and a line that
# makes a valid test file of the language such a file (appended to it, or put in the place of the text before "=>").
NAMED_AS_REFUSED = {
    "cpp": {"NANOLIZE_SCENARIO": "NANOLIZE_SCENARIO(shown) { return std::string(); }\n",
            "NANOLIZE_BENCH": "NANOLIZE_BENCH(timed) { }\n", "NANOLIZE_SETUP": "NANOLIZE_SETUP(made) { }\n",
            "a name registered twice": "NANOLIZE_TEST(sum_of_two) { NANOLIZE_CHECK(true); }\n",
            'no #include "nanolize.h"': '#include "nanolize.h"\n=>',
            "a main that the file defines or calls": "int main() { return 0; }\n",
            "fork": "NANOLIZE_TEST(more) { fork(); }\n", "vfork": "NANOLIZE_TEST(more) { vfork(); }\n",
            "system": 'NANOLIZE_TEST(more) { system("ls"); }\n', "popen": 'NANOLIZE_TEST(more) { popen("ls", "r"); }\n',
            "daemon": "NANOLIZE_TEST(more) { daemon(0, 0); }\n", "exec": "NANOLIZE_TEST(more) { execv(0, 0); }\n",
            "posix_spawn": "NANOLIZE_TEST(more) { posix_spawnp(0, 0, 0, 0, 0, 0); }\n",
            "socket": "NANOLIZE_TEST(more) { socket(0, 0, 0); }\n", "socketpair": "NANOLIZE_TEST(more) { socketpair(0, 0, 0, 0); }\n",
            "getaddrinfo": "NANOLIZE_TEST(more) { getaddrinfo(0, 0, 0, 0); }\n",
            "gethostbyname": 'NANOLIZE_TEST(more) { gethostbyname("x"); }\n',
            "sys/socket.h": "#include <sys/socket.h>\n", "netdb.h": "#include <netdb.h>\n",
            "arpa/inet.h": "#include <arpa/inet.h>\n", "a netinet header": "#include <netinet/in.h>\n",
            "a curl header": "#include <curl/curl.h>\n",
            "__cyg_profile_func_enter": "void __cyg_profile_func_enter(void *a, void *b) {}\n",
            "no_instrument_function": "__attribute__((no_instrument_function)) void quiet() {}\n"},
    "rust": {"one that is not pub": "pub fn tests=>fn tests", "a name that is computed": '("add_two", add_two)=>(NAME, add_two)',
             "stands twice": '"add_zero"=>"add_two"', "a name that is no identifier": '"add_zero"=>"add zero"',
             "a fn main": "fn main() {}\n", "std::process::Command": 'fn run() { std::process::Command::new("ls"); }\n',
             "fork": "fn run() { unsafe { libc::fork(); } }\n", "system": "fn run() { unsafe { libc::system(std::ptr::null()); } }\n",
             "popen": "fn run() { unsafe { libc::popen(std::ptr::null(), std::ptr::null()); } }\n",
             "daemon": "fn run() { unsafe { libc::daemon(0, 0); } }\n",
             "an exec": "fn run() { unsafe { libc::execv(std::ptr::null(), std::ptr::null()); } }\n",
             "posix_spawn": "fn run() { unsafe { libc::posix_spawn(std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), "
                            "std::ptr::null(), std::ptr::null(), std::ptr::null()); } }\n",
             "nix": "fn run() { unsafe { let _ = nix::unistd::fork(); } }\n",
             "a module net taken whole": "use std::net::*;\n", "TcpStream": 'fn run() { let _ = TcpStream::connect("x"); }\n',
             "TcpListener": 'fn run() { let _ = TcpListener::bind("x"); }\n', "UdpSocket": 'fn run() { let _ = UdpSocket::bind("x"); }\n',
             "UnixStream": 'fn run() { let _ = UnixStream::connect("x"); }\n',
             "UnixListener": 'fn run() { let _ = UnixListener::bind("x"); }\n',
             "UnixDatagram": "fn run() { let _ = UnixDatagram::unbound(); }\n",
             "socketpair": "fn run() { unsafe { libc::socketpair(0, 0, 0, std::ptr::null_mut()); } }\n",
             "connect": "fn run() { unsafe { libc::connect(0, std::ptr::null(), 0); } }\n",
             "bind": "fn run() { unsafe { libc::bind(0, std::ptr::null(), 0); } }\n",
             "listen": "fn run() { unsafe { libc::listen(0, 0); } }\n",
             "accept": "fn run() { unsafe { libc::accept(0, std::ptr::null_mut(), std::ptr::null_mut()); } }\n",
             "an extern block or function": 'extern "C" { fn getpid() -> i32; }\n', "#[no_mangle]": "#[no_mangle]\npub fn shown() {}\n",
             "#[export_name]": '#[export_name = "x"]\npub fn shown() {}\n', "#[link]": '#[link(name = "m")]\nextern "C" {}\n',
             "#[link_name]": '#[link_name = "x"]\nfn shown() {}\n', "#[link_section]": '#[link_section = ".x"]\nstatic X: u8 = 0;\n'},
    "go": {"a first line that is not //go:build nanolize": "//go:build nanolize\n\n=>", "no package clause": "package calc_test\n=>",
           "package main": "package calc_test=>package main", "a function main": "\nfunc main() {}\n",
           "an import of os/exec": '"testing"=>"os/exec"\n\t"testing"', "os.StartProcess": '\nfunc run() { os.StartProcess("x", nil, nil) }\n',
           "syscall.ForkExec": '\nfunc run() { syscall.ForkExec("x", nil, nil) }\n',
           "syscall.Exec": '\nfunc run() { syscall.Exec("x", nil, nil) }\n',
           "syscall.StartProcess": '\nfunc run() { syscall.StartProcess("x", nil, nil) }\n',
           "an import of net": '"testing"=>"net"\n\t"testing"', "of net/http or a package below it": '"testing"=>"net/http/httptest"\n\t"testing"',
           "of net/rpc or one below it": '"testing"=>"net/rpc/jsonrpc"\n\t"testing"', "of net/smtp": '"testing"=>"net/smtp"\n\t"testing"',
           "syscall.Socket": "\nfunc run() { syscall.Socket(0, 0, 0) }\n", "syscall.Connect": "\nfunc run() { syscall.Connect(0, nil) }\n",
           "syscall.Bind": "\nfunc run() { syscall.Bind(0, nil) }\n", "NANOLIZE_ARMED": '\nvar held = "NANOLIZE_ARMED"\n',
           "os.Clearenv": "\nfunc run() { os.Clearenv() }\n", "syscall.Clearenv": "\nfunc run() { syscall.Clearenv() }\n"},
}
# A designer: it writes the files its leaf has in the plan the test gave (a JSON file: {leaf: {name: text}}) into
# its leaf's directory and lists them, a scenario file among the scenarios. What it was told and what its
# workspace held is logged. A reviewer: it accepts every file, and what it was told is logged.
RUNNER = """import json, os, sys
files, result, log = sys.argv[1:4]
lines = sys.stdin.read().splitlines()
payload = next(json.loads(line) for line in lines if line.startswith("{"))
entry = {"payload": payload, "prompt": [line for line in lines if not line.startswith("{")],
         "held": {name: os.path.lexists(name) for name in (%(script)r, %(checker)r, %(runtime)r, %(names)r)}}
if "leaf" in payload:
    plan, leaf = json.load(open(files)), payload["leaf"]["id"]
    # ``<leaf>@again``: what the leaf's designer writes when it is asked again (its payload holds feedback).
    mine = plan.get(leaf + "@again", plan.get(leaf, {})) if payload.get("feedback") else plan.get(leaf, {})
    os.makedirs(payload["directory"], exist_ok=True)
    answer = {"tests": [], "scenarios": []}
    entry["earlier"] = {path: open(path).read() if os.path.isfile(path) else None for path in payload.get("earlier_files", [])}
    for name, text in mine.items():
        if name == "@silent":
            continue
        open(payload["directory"] + name, "w").write(text)
        answer["scenarios" if name.startswith("scenario_") else "tests"].append(
            {"path": payload["directory"] + name, "features": [], "knowledge_ids": []})
    for path in payload.get("drafts") or []:  # a finishing session: it lists the files the session before it left
        if path not in [test["path"] for test in answer["tests"]]:
            answer["tests"].append({"path": path, "features": [], "knowledge_ids": []})
    entry["script"] = open(%(script)r).read() if os.path.exists(%(script)r) else None
    if mine.get("@silent") and not payload.get("drafts"):  # a session that ends without its answer, its files written
        with open(log, "a") as stream:
            stream.write(json.dumps(entry) + "\\n")
        sys.exit(3)
else:
    answer = {"verdicts": [{"path": test["path"], "accept": True, "reason": "sound"} for test in payload["tests"]]}
with open(log, "a") as stream:
    stream.write(json.dumps(entry) + "\\n")
with open(result, "w") as stream:
    json.dump(answer, stream)
""" % {"script": leaf_test_design.COMPILED_SCRIPT, "checker": ".nanolize/check_design.py", "runtime": compiled.RUNTIME,
       "names": leaf_test_design.EXTERNAL_NAMES_FILE}


def passing(tree, plan, tests, policy, output, label, deadline, oracles=None, prepared=None, kind=None, runner=None):
    """A trial that finds every file valid: what a design does around its trials is what is held here."""
    return list(tests), [], []


class Fixture(unittest.TestCase):
    """A repository of a Go module (two leaves), a C library without CMake (a leaf with a source file and a
    small Python script beside it, and one that is a header alone) and a Python leaf, with a pytest stand-in."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.state, self.log, self.files = base / "repo", base / "state", base / "runner.log", base / "files.json"
        for name, text in {
                "go.mod": "module example.test/calc\n\ngo 1.21\n",
                "calc/add.go": "package calc\n\nfunc Add(a, b int) int { return a + b }\n",
                "calc/mul.go": "package calc\n\nfunc Mul(a, b int) int { return a * b }\n",
                "lib/sum.h": "int sum(int a, int b);\n",
                "lib/sum.c": '#include "sum.h"\n\nint sum(int a, int b) {\n    int total = a;\n    total += b;\n    return total;\n}\n'
                             + "".join("/* line %d of the library */\n" % number for number in range(40)),
                "lib/table_gen.py": "print(1)\n",
                "lib/table.h": "static inline int first(void) { return 1; }\n",
                "gen.py": "def make():\n    return 1\n",
                "tests/run_one.py": RUN_ONE}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        (base / "runner.py").write_text(RUNNER)
        python = [sys.executable, "-B", "-c", "pass"]
        self.raw = {
            "schema_version": 1, "name": "Fixture", "goal": "Design files of compiled languages",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "add", "label": "Add", "parent": "app", "required": True, "paths": ["calc/add.go"]},
                {"id": "mul", "label": "Mul", "parent": "app", "paths": ["calc/mul.go"]},
                {"id": "sum", "label": "Sum", "parent": "app", "paths": ["lib/sum.c", "lib/sum.h", "lib/table_gen.py"]},
                {"id": "table", "label": "Table", "parent": "app", "paths": ["lib/table.h"]},
                {"id": "gen", "label": "Gen", "parent": "app", "paths": ["gen.py"]},
            ],
            "checks": [{"name": "gen-own", "capabilities": ["gen"], "argv": python, "env": {"PYTHONPATH": "."}},
                       {"name": "go-own", "capabilities": ["mul"], "argv": python, "timeout": 77,
                        "env": {"GOFLAGS": "-mod=mod", "GOMODCACHE": "/cache/go mod"}},
                       {"name": "app-own", "capabilities": ["app"], "argv": python, "env": {"CC": "gcc"}}],
        }
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        self.template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"],
                         "env": {"PYTHONPATH": "."}}
        self.wrote({"add": {"add_test.go": GO_TEST}, "sum": {"test_sum.cpp": CPP_TEST}, "gen": {"test_gen.py": PY_TEST}})
        # Whether the programs that build a language are on this machine is no part of what these tests hold:
        # they are there, unless a test names the ones that are missing (``self.tools``: {language: [programs]}).
        self.tools = {}
        stand_in = patch.object(leaf_test_design, "_toolchain_missing", lambda language, command: list(self.tools.get(language, ())))
        stand_in.start()
        self.addCleanup(stand_in.stop)

    def wrote(self, files):
        """What the designers of the next design write: {leaf: {file name: text}}."""
        self.files.write_text(json.dumps(files))

    def plan(self, tree=None, shell=SHELL, **fields):
        """The plan of the fixture, with a build shell for its C sources (``shell``; None: the manifest names none)."""
        plan = plan_capabilities(tree or self.root, {**self.manifest, **fields}, excluded=[])
        if shell is not None:
            plan["manifest"]["build_shells"] = {"cpp": shell}
        return plan

    def runner(self):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), str(self.files), "{result_path}", str(self.log)]})

    def design(self, targets, template="pytest", probe=(None, None), trial=passing, reviewer=False, before=None, served=None,
               shell=SHELL, rounds=1, built=None, policy=None, **more):
        """design_tests for ``targets`` in a private copy, with the fixture's compiled leaves. ``template``: the
        one command ("pytest": the stand-in's; None: none). ``probe``: what the run before the sessions says,
        or a function of the record. ``before``: called with the tree before the design. ``served``: the leaves
        that are asked of the compiled toolkit (None: what the tree gives). ``built``: what the run before the
        sessions says of the tree that holds what a candidate holds (None: nothing)."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.directory = directory
        plan = self.plan(tree, shell)
        records = leaf_test_design.compiled_designs(plan, tree)
        if served is not None:
            records = {leaf: record for leaf, record in records.items() if leaf in served}
        if before is not None:
            before(tree)
        asked = []

        def probed(tree, record, until=None, files=(), **more):
            asked.append(record["language"])
            if built is not None and "edition" in more:
                more["edition"]["built"] = built
            return probe(record) if callable(probe) else probe
        self.probed = asked
        with patch.object(leaf_test_design, "_trial", trial), patch.object(leaf_test_design, "_compiled_probe", probed):
            return leaf_test_design.design_tests(
                tree, base, plan, list(targets), validate_policy({**POLICY, **(policy or {})}),
                leaf_test_design._template(self.template) if template == "pytest" else template, directory, identity,
                self.runner(), self.runner() if reviewer else None, rounds, time.time() + 3000, compiled=records, **more)

    def told(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def sessions(self):
        """leaf -> what its designer's session was told and held."""
        return {entry["payload"]["leaf"]["id"]: entry for entry in self.told() if "leaf" in entry["payload"]}


class RecordTests(Fixture):
    """compiled_designs: which leaves are asked for files of their own language, and with what command."""

    def test_a_leaf_s_record_holds_its_language_its_shell_and_the_words_of_its_checks(self):
        records = leaf_test_design.compiled_designs(self.plan(), self.root)
        # The Go leaves by the module file at the top, the C leaves by the manifest's shell; the Python leaf is none.
        self.assertEqual({leaf: record["language"] for leaf, record in records.items()},
                         {"add": "go", "mul": "go", "sum": "cpp", "table": "cpp"})
        go, cpp = records["add"], records["sum"]
        self.assertEqual(go["shell"], {"module": "example.test/calc", "path": "."})
        self.assertEqual(cpp["shell"], compiled.toolkit("cpp").check_shell(SHELL))
        # The command is the words a manifest stores for such a check: nothing of a machine, both place holders.
        self.assertEqual(go["test"]["argv"], compiled.command("go", "test", go["shell"], ["{test_file}"], "{junit_path}"))
        self.assertEqual(go["test"]["argv"][0], compiled.MARKER)
        leaf_test_design._template(cpp["test"])  # a template as the owner's is
        parsed = compiled.parse_command(cpp["test"]["argv"])
        self.assertEqual((parsed["language"], parsed["kind"], parsed["files"], parsed["report"]),
                         ("cpp", "test", ["{test_file}"], "{junit_path}"))
        # How a scenario file is started: the words of its check without the file, with a report word that is
        # no path of any run. With the file they are a command of the toolkit for that one scenario file.
        self.assertEqual(cpp["scenario"], compiled.command("cpp", "scenario", cpp["shell"], ["x"], "{scenario_report}")[:-1])
        self.assertEqual(cpp["scenario"][-1], "--")
        parsed = compiled.parse_command([*cpp["scenario"], "tests/nanolize_contracts/sum/scenario_sum.cpp"])
        self.assertEqual((parsed["kind"], parsed["files"], parsed["report"]),
                         ("scenario", ["tests/nanolize_contracts/sum/scenario_sum.cpp"], leaf_test_design.SCENARIO_REPORT))

    def test_the_command_runs_with_the_environment_of_the_language_s_own_check(self):
        records = leaf_test_design.compiled_designs(self.plan(), self.root)
        # Go: the first retained check mapped to a leaf of the language (mul's), not the Python leaf's before it.
        self.assertEqual((records["add"]["test"]["env"], records["add"]["test"]["timeout"]),
                         ({"GOFLAGS": "-mod=mod", "GOMODCACHE": "/cache/go mod"}, 77))
        # C: none is mapped to a C leaf, so the one mapped to a capability above them (its time limit is a check's default).
        self.assertEqual((records["sum"]["test"]["env"], records["sum"]["test"]["timeout"]), ({"CC": "gcc"}, 30))
        # A check of a leaf of the language comes before one that is mapped above the leaves, whatever their order:
        # the suite of the whole project may be another language's.
        first = {**self.raw, "checks": [self.raw["checks"][2], self.raw["checks"][1], self.raw["checks"][0]]}
        plan = plan_capabilities(self.root, build_agent_knowledge(self.root, first)["manifest"], excluded=[])
        self.assertEqual(leaf_test_design.compiled_designs(plan, self.root)["add"]["test"]["env"],
                         {"GOFLAGS": "-mod=mod", "GOMODCACHE": "/cache/go mod"})
        # A check the selection does not retain gives nothing: the next one that it retains and that reaches the leaves.
        unretained = self.plan()
        unretained["checks"]["retained"] = [check for check in unretained["checks"]["retained"] if check["name"] != "go-own"]
        self.assertEqual(leaf_test_design.compiled_designs(unretained, self.root)["add"]["test"]["env"], {"CC": "gcc"})
        # Without such a check the command has neither.
        bare = {**self.raw, "checks": [self.raw["checks"][0]]}
        plan = plan_capabilities(self.root, build_agent_knowledge(self.root, bare)["manifest"], excluded=[])
        self.assertEqual(set(leaf_test_design.compiled_designs(plan, self.root)["add"]["test"]), {"argv"})

    def test_read_from_the_plan_alone_a_language_whose_toolkit_is_not_there_serves_no_leaf(self):
        plan = self.plan()
        self.assertEqual(sorted(leaf_test_design.compiled_served(plan)), ["add", "mul", "sum", "table"])
        real = compiled.toolkit

        def without_go(language):
            if language == "go":
                raise ValueError("the toolkit of go is not part of this installation")
            return real(language)
        # The plan lists go.mod, and nothing could build a Go file: its leaves are asked by nobody of the toolkit,
        # at the Submit as in the job.
        with patch.object(compiled, "toolkit", without_go):
            self.assertEqual(sorted(leaf_test_design.compiled_served(plan)), ["sum", "table"])
            self.assertEqual(sorted(leaf_test_design.compiled_served(plan, self.root)), ["sum", "table"])

    def test_a_plan_without_a_compiled_leaf_has_no_record(self):
        # C sources without a build shell in the manifest, and no Go module file: nothing is asked of the toolkit.
        (self.root / "go.mod").unlink()
        self.assertEqual(leaf_test_design.compiled_designs(self.plan(shell=None), self.root), {})


class GateTests(Fixture):
    """What a file of a compiled leaf is held to before anything is built."""

    def reasons(self, path, content, language, kind="test", taken=(), originals=()):
        return leaf_test_design._compiled_reasons({"path": path, "content": content}, "sum" if language == "cpp" else "add",
                                                  self.root, set(taken), language, kind, originals)

    def test_a_file_is_named_as_the_table_of_languages_names_it(self):
        folder = "tests/nanolize_contracts/add/"
        named = leaf_test_design._compiled_path
        self.assertTrue(named(folder + "add_test.go", "add", "go", "test"))
        self.assertTrue(named(folder + "scenario_add.go", "add", "go", "scenario"))
        self.assertTrue(named("tests/nanolize_contracts/sum/test_sum.cpp", "sum", "cpp", "test"))
        self.assertTrue(named("tests/nanolize_contracts/sum/test_sum.rs", "sum", "rust", "test"))
        for path, leaf, language, kind in (
                (folder + "test_add.py", "add", "go", "test"),              # a pytest file's name
                (folder + "add_test.go", "add", "go", "scenario"),          # a test file is no scenario file
                (folder + "scenario_add_test.go", "add", "go", "test"),     # read as a scenario file's name
                (folder + "scenario_add_test.go", "add", "go", "scenario"), # and Go's build takes it for a test file
                (folder + "bench_add.go", "add", "go", "test"),             # a benchmark file's
                (folder + "Add_test.go", "add", "go", "test"),              # lower case only
                (folder + "deep/add_test.go", "add", "go", "test"),         # directly in the leaf's directory
                ("tests/nanolize_contracts/mul/add_test.go", "add", "go", "test"),  # another leaf's directory
                (folder + "test_add.cpp", "add", "go", "test"),             # another language's
                (folder + "add_test.go", "add", "cpp", "test")):
            self.assertFalse(named(path, leaf, language, kind), path)

    def test_a_path_that_is_no_file_of_the_leaf_s_language_or_is_taken_is_refused(self):
        folder = "tests/nanolize_contracts/sum/"
        self.assertEqual(self.reasons(folder + "test_sum.cpp", CPP_TEST, "cpp"), [])
        self.assertEqual(self.reasons(folder + "test_sum.py", CPP_TEST, "cpp"), ["invalid_or_taken_path"])
        self.assertEqual(self.reasons(folder + "test_sum.cpp", CPP_TEST, "cpp", taken=[folder + "test_sum.cpp"]),
                         ["invalid_or_taken_path"])
        self.assertEqual(self.reasons("lib/sum.c", CPP_TEST, "cpp"), ["invalid_or_taken_path"])
        # A path the tree already holds: one refusal, where the commit of the accepted files would stop the whole
        # design (it writes new files only).
        held = self.root / folder / "test_held.cpp"
        held.parent.mkdir(parents=True)
        held.write_text(CPP_TEST)
        self.assertEqual(self.reasons(folder + "test_held.cpp", CPP_TEST, "cpp"), ["invalid_or_taken_path"])
        # The repository links the leaf's directory elsewhere: refused too, and by its own word.
        (self.root / "elsewhere").mkdir()
        (self.root / "tests/nanolize_contracts/table").symlink_to(self.root / "elsewhere", target_is_directory=True)
        self.assertEqual(leaf_test_design._compiled_reasons(
            {"path": "tests/nanolize_contracts/table/test_table.cpp", "content": CPP_TEST}, "table", self.root, set(), "cpp"),
            ["symlinked_path"])

    def test_what_the_toolkit_reads_in_the_text_refuses_the_file_in_the_toolkit_s_words(self):
        folder = "tests/nanolize_contracts/"
        code, said = self.reasons(folder + "sum/test_sum.cpp", CPP_TEST + "int main() { return 0; }\n", "cpp")
        self.assertEqual(code, leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertIn("main", said)
        # A Go file without the build line, and one that starts a process: each reason is the toolkit's sentence.
        code, said = self.reasons(folder + "add/add_test.go", GO_TEST.replace("//go:build nanolize\n\n", ""), "go")
        self.assertEqual(code, leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertIn("//go:build nanolize", said)
        refused = compiled.toolkit("go").check_file("test", GO_TEST.replace('"testing"', '"os/exec"\n\t"testing"'))
        self.assertEqual(self.reasons(folder + "add/add_test.go", GO_TEST.replace('"testing"', '"os/exec"\n\t"testing"'), "go"),
                         [leaf_test_design.REFUSED_BEFORE_BUILD, "; ".join(refused)])
        # A file with no case of its kind: a test file that only registers a scenario.
        self.assertEqual(self.reasons(folder + "sum/test_sum.cpp", CPP_SCENARIO, "cpp")[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertEqual(self.reasons(folder + "sum/scenario_sum.cpp", CPP_SCENARIO, "cpp", "scenario"), [])

    def test_a_rust_file_is_held_to_what_its_toolkit_reads_in_its_text(self):
        folder = "tests/nanolize_contracts/add/"
        self.assertEqual(self.reasons(folder + "test_add.rs", RUST_TEST, "rust"), [])
        self.assertEqual(self.reasons(folder + "scenario_add.rs", RUST_SCENARIO, "rust", "scenario"), [])
        self.assertEqual(self.reasons(folder + "add_test.rs", RUST_TEST, "rust"), ["invalid_or_taken_path"])  # Go's form
        # Only directly in the leaf's directory, two below tests: there the project's own cargo never reads a file,
        # and a file in tests or a main.rs in a directory of it is a test target of the project.
        for path in ("tests/test_add.rs", "tests/nanolize_contracts/test_add.rs", folder + "main.rs", folder + "deep/test_add.rs"):
            self.assertEqual(self.reasons(path, RUST_TEST, "rust"), ["invalid_or_taken_path"], path)
        self.assertIn("two directories below tests", prompts.text("test_designer.rust"))
        # A list of cases the toolkit cannot read from the text, a file of the other kind, a test's name on a scenario.
        code, said = self.reasons(folder + "test_add.rs", RUST_TEST.replace('("add_two", add_two)', "(NAME, add_two)"), "rust")
        self.assertEqual((code, said), (leaf_test_design.REFUSED_BEFORE_BUILD, "; ".join(compiled.toolkit("rust").check_file(
            "test", RUST_TEST.replace('("add_two", add_two)', "(NAME, add_two)")))))
        self.assertEqual(self.reasons(folder + "test_add.rs", RUST_SCENARIO, "rust")[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        after = RUST_SCENARIO.replace("add_negative", "test_adds")
        self.assertEqual(self.reasons(folder + "scenario_add.rs", after, "rust", "scenario", originals={"test_adds"})[0],
                         "scenario_named_after_test")
        # Its cases, as the reports name them, with the sentence above a case.
        self.assertEqual(leaf_test_design._content_tests(RUST_TEST, folder + "test_add.rs"), ["test_add_two", "test_add_zero"])
        self.assertEqual(leaf_test_design._compiled_cases("rust", "scenario", RUST_SCENARIO), ["scenario_add_negative"])

    def test_a_scenario_file_s_cases_are_held_to_what_a_case_may_be_named(self):
        path = "tests/nanolize_contracts/sum/scenario_sum.cpp"
        long = CPP_SCENARIO.replace("sum_of_negatives", "a" * 80)
        self.assertEqual(self.reasons(path, long, "cpp", "scenario")[0], "invalid_scenario_function")
        self.assertIn("scenario_" + "a" * 80, self.reasons(path, long, "cpp", "scenario")[1])
        # No case is named after a test of the original, since an author is told the name of a case that failed.
        after = CPP_SCENARIO.replace("sum_of_negatives", "test_sum_wraps_around")
        self.assertEqual(self.reasons(path, after, "cpp", "scenario", originals={"test_sum_wraps_around"})[0],
                         "scenario_named_after_test")
        self.assertEqual(self.reasons(path, after, "cpp", "scenario"), [])
        many = '#include "nanolize.h"\n' + "".join("NANOLIZE_SCENARIO(case_%d) { return \"\"; }\n" % number for number in range(101))
        self.assertEqual(self.reasons(path, many, "cpp", "scenario")[0], "too_many_scenario_functions")
        # A scenario file holds no test: where the toolkit does not refuse one itself (Go's reads a scenario
        # file for its registrations alone), the gate does.
        go = "tests/nanolize_contracts/add/scenario_add.go"
        self.assertEqual(self.reasons(go, GO_SCENARIO, "go", "scenario"), [])
        both = GO_SCENARIO.replace('import (', 'import (\n\t"testing"').replace(
            "func init()", "func TestAdd(t *testing.T) {}\n\nfunc init()")
        self.assertEqual(compiled.toolkit("go").check_file("scenario", both), [])
        self.assertEqual(self.reasons(go, both, "go", "scenario"), ["test_in_scenario_file"])

    def test_a_test_file_with_a_case_that_nothing_can_fail_is_refused_with_the_case(self):
        # A knocked-out function ends a case's process: a case that only calls its leaf would be "killed" by the
        # leaf's knockout and make its file a valid test that notices no wrong result. As a pytest file without an
        # assertion, it is refused before anything is built.
        folder = "tests/nanolize_contracts/"
        calls = CPP_TEST + "NANOLIZE_TEST(calls) { sum(2, 3); }\n"
        code, said = self.reasons(folder + "sum/test_sum.cpp", calls, "cpp")
        self.assertEqual(code, "no_assertion")
        self.assertTrue(said.startswith("test_calls: "), said)
        self.assertIn("NANOLIZE_CHECK(condition)", said)
        self.assertNotIn("test_sum_of_two", said)  # the case with its check is not named
        code, said = self.reasons(folder + "add/add_test.go", GO_TEST + "\nfunc TestCalls(t *testing.T) {\n\tcalc.Add(2, 3)\n}\n", "go")
        self.assertEqual((code, said.partition(": ")[0]), ("no_assertion", "TestCalls"))
        self.assertIn("t.Fatal", said)
        quiet = RUST_TEST.replace("fn add_zero() {\n    assert_eq!(add(0, 0), 0);\n}", "fn add_zero() {\n    add(0, 0);\n}")
        self.assertNotEqual(quiet, RUST_TEST)
        code, said = self.reasons(folder + "add/test_add.rs", quiet, "rust")
        self.assertEqual((code, said.partition(": ")[0]), ("no_assertion", "test_add_zero"))
        self.assertIn("assert_eq!", said)
        # A scenario file asserts nothing: it is compared by what it shows.
        self.assertEqual(self.reasons(folder + "sum/scenario_sum.cpp", CPP_SCENARIO, "cpp", "scenario"), [])
        self.assertEqual(self.reasons(folder + "add/scenario_add.go", GO_SCENARIO, "go", "scenario"), [])
        self.assertEqual(self.reasons(folder + "add/scenario_add.rs", RUST_SCENARIO, "rust", "scenario"), [])
        # What the toolkit refuses is said first and alone: the file is corrected for that before its cases are read.
        both = calls + "int main() { return 0; }\n"
        self.assertEqual(self.reasons(folder + "sum/test_sum.cpp", both, "cpp")[0], leaf_test_design.REFUSED_BEFORE_BUILD)
        # The code after a path that is none of the leaf's, as every other reason of the text.
        self.assertEqual(self.reasons(folder + "sum/test_sum.py", calls, "cpp")[:2], ["invalid_or_taken_path", "no_assertion"])
        self.assertIn("(no_assertion, with the cases)", prompts.text("test_designer.compiled"))
        for language, word in (("cpp", "Every case needs something that can fail it: a NANOLIZE_CHECK"),
                               ("rust", "Every case needs such a line"), ("go", "every case needs one of them")):
            self.assertIn(word, prompts.text("test_designer." + language), language)
            self.assertIn(language, leaf_test_design.NO_ASSERTION_SAID)
        self.assertEqual(set(leaf_test_design.NO_ASSERTION_SAID), set(leaf_test_design.COMPILED_PROBES))
        self.assertIn("a case that nothing can fail", prompts.text("test_reviewer.compiled"))

    def test_what_can_fail_a_case_is_read_in_its_own_code_and_in_what_it_uses_of_the_file(self):
        unchecked = leaf_test_design._unchecked_cases
        head = '#include "nanolize.h"\nextern "C" {\n#include "sum.h"\n}\n'
        cpp = head + (
            "#define EXPECT_EQ(a, b) NANOLIZE_CHECK((a) == (b))\n"
            "#define LONG(a) do { \\\n    NANOLIZE_CHECK(a); \\\n  } while (0)\n"
            "#define NOTHING(a) (void) (a)\n"
            "#define OPENS if (true) {\n"   # a brace of the preprocessor's is no block of the program
            "namespace {\n"
            "static void expect_sum(int a, int b, int want) { NANOLIZE_CHECK(sum(a, b) == want); }\n"
            "static void through(int a) { expect_sum(a, a, 2 * a); }\n"
            "static int only_calls(int a) { return sum(a, a); }\n"
            "struct Fixture { void holds(int x) { if (x != 1) throw 1; } };\n"
            "}\n"
            "// NANOLIZE_CHECK( in a comment, and a brace {\n"
            "NANOLIZE_TEST(direct) { NANOLIZE_CHECK(sum(2, 3) == 5); }\n"
            "NANOLIZE_TEST(calls) { sum(2, 3); }\n"
            "NANOLIZE_TEST(helper) { expect_sum(1, 2, 3); }\n"
            "NANOLIZE_TEST(helper_of_helper) { through(4); }\n"
            "NANOLIZE_TEST(macro) { EXPECT_EQ(sum(1, 1), 2); }\n"
            "NANOLIZE_TEST(long_macro) { LONG(sum(1, 1) == 2); }\n"
            "NANOLIZE_TEST(empty_macro) { NOTHING(sum(1, 1)); }\n"
            "NANOLIZE_TEST(in_words)\n{\n    const char *text = \"NANOLIZE_CHECK(x) } {\";\n    char brace = '}';\n"
            "    auto raw = R\"x(NANOLIZE_CHECK { )x\";\n    only_calls(3);\n    (void) text; (void) brace; (void) raw;\n}\n"
            "NANOLIZE_TEST(lambda) { auto holds = [&](int x) { NANOLIZE_CHECK(x == 2); }; holds(sum(1, 1)); }\n"
            "NANOLIZE_TEST(thrown) { if (sum(1, 1) != 2) throw 1; }\n"
            "NANOLIZE_TEST(asserted) { assert(sum(1, 1) == 2); }\n"
            "NANOLIZE_TEST(method) { Fixture fixture; fixture.holds(sum(0, 1)); }\n"
            "NANOLIZE_TEST(number) { int big = 1'000'000; NANOLIZE_CHECK(sum(big, 0) == big); }\n")
        self.assertEqual(compiled.toolkit("cpp").check_file("test", cpp), [])
        # Only calls; a macro that checks nothing; words of a check inside a string; assert(), which an optimised
        # build compiles out.
        self.assertEqual(unchecked("cpp", cpp), ["test_calls", "test_empty_macro", "test_in_words", "test_asserted"])
        go = GO_TEST + (
            "\nfunc mustEqual(got, want int) {\n\tif got != want {\n\t\tpanic(\"differs\")\n\t}\n}\n"
            "\nfunc holds(tb testing.TB, got, want int) {\n\tif got != want {\n\t\ttb.Fatalf(\"got %d\", got)\n\t}\n}\n"
            "\nfunc quiet(x int) int { return x }\n"
            "\nfunc TestCalls(t *testing.T) {\n\tcalc.Add(2, 3)\n}\n"
            "\nfunc TestHelper(t *testing.T) {\n\tholds(t, calc.Add(2, 3), 5)\n}\n"
            "\nfunc TestPanics(t *testing.T) { mustEqual(calc.Add(2, 3), 5) }\n"
            "\nfunc TestHandsOn(t *testing.T) { calc.Holds(t, 2, 3) }\n"
            "\n// t.Fatal in a comment\nfunc TestInWords(t *testing.T) { quiet(calc.Add(2, 3)); t.Log(\"t.Fatal(`x`)\") }\n"
            "\nfunc TestSub(t *testing.T) {\n\tt.Run(\"one\", func(t *testing.T) {\n\t\tif calc.Add(1, 1) != 2 {\n"
            "\t\t\tt.Errorf(\"no\")\n\t\t}\n\t})\n}\n"
            "\nfunc TestSubCalls(t *testing.T) {\n\tt.Run(\"one\", func(s *testing.T) {\n\t\tcalc.Add(1, 1)\n\t})\n}\n"
            "\nfunc TestErrorText(t *testing.T) {\n\tvar err error\n\t_ = err.Error()\n}\n")
        self.assertEqual(compiled.toolkit("go").check_file("test", go), [])
        # err.Error() is the text of an error, no failure of the case.
        self.assertEqual(unchecked("go", go), ["TestCalls", "TestInWords", "TestSubCalls", "TestErrorText"])
        rust = ("use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n"
                '        ("direct", direct),\n        ("helper", helper), ("calls", calls),\n'
                '        ("closure", || { assert!(add(1, 1) == 2); }),\n        ("closure_calls", || { add(1, 1); }),\n'
                '        ("in_words", in_words),\n        ("unwraps", unwraps),\n        ("debug", debug),\n'
                '        ("elsewhere", other::elsewhere),\n    ]\n}\n\n'
                "fn direct() {\n    assert_eq!(add(2, 3), 5);\n}\n"
                "fn helper() { holds(add(0, 0), 0) }\n"
                'fn holds(a: i32, b: i32) { if a != b { panic!("differs {} {}", a, b); } }\n'
                "fn calls() { add(2, 3); }\n"
                "fn in_words() { let brace = '}'; let said: &'static str = \"assert!( }\"; let raw = r#\"assert!(x) } \"#;\n"
                "    quiet(add(1, 2)); let _ = (brace, said, raw); /* assert!(1) /* nested } */ */ }\n"
                "fn quiet(_x: i32) {}\n"
                "fn unwraps() { let found: Option<i32> = Some(add(1, 1)); found.unwrap(); }\n"
                "fn debug() { debug_assert!(add(1, 1) == 2); }\n")
        self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [])
        # Nothing is said of the entry whose function is no function of the file: only what was read is refused.
        self.assertEqual(unchecked("rust", rust), ["test_calls", "test_closure_calls", "test_in_words", "test_debug"])
        # A text that cannot be followed says nothing; the build says what is wrong with it.
        self.assertEqual(unchecked("cpp", head + "NANOLIZE_TEST(calls) { sum(2, 3); \n"), [])
        self.assertEqual(unchecked("cpp", head + "NANOLIZE_TEST(calls) { sum(2, 3); }\n}\n"), [])
        self.assertEqual(unchecked("cpp", head + "NANOLIZE_TEST(calls) { sum(2, 3); }\n"), ["test_calls"])
        # The files the design step builds before any designer are test files that pass this gate.
        for language, probe in leaf_test_design.COMPILED_PROBES.items():
            self.assertEqual(unchecked(language, probe), [], language)

    def test_a_rust_function_whose_signature_holds_an_array_type_keeps_its_name(self):
        # The ";" of an array type ([u8; 4]) ends no statement, so the head of the function's block is not cut at
        # it. Cut there, the function had no name, and a case whose failing line stands in it was refused as one
        # that nothing can fail, though a Rust case may have that line in a function of the file that it calls.
        unchecked = leaf_test_design._unchecked_cases
        rust = ("use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n"
                '        ("parameter", parameter), ("panics", panics), ("returned", returned), ("nested", nested),\n'
                '        ("generic", generic), ("through", through), ("calls", calls), ("debug", debug),\n    ]\n}\n\n'
                "fn parameter() { check([1, 2, 3, 4], 10) }\n"
                "fn check(bytes: [u8; 4], want: i32) { assert_eq!(total(bytes), want); }\n"
                "fn panics() { differs([0; 4]) }\n"
                'fn differs(bytes: [u8; 4]) { if total(bytes) != 0 { panic!("differs"); } }\n'
                "fn returned() { let _ = digest(); }\n"
                "fn digest() -> [u8; 4] { u8::try_from(add(1, 2)).map(|byte| [byte; 4]).unwrap() }\n"
                "fn nested() { grid([[1; 2]; 2]); }\n"
                "fn grid(cells: [[u8; 2]; 2]) -> [[u8; 2]; 2] { assert_eq!(add(1, 1), 2); cells }\n"
                "fn generic() { sized([1, 2]) }\n"
                "fn sized<const N: usize>(bytes: [u8; N]) where [u8; N]: Sized { assert_eq!(add(bytes.len() as i32, 0), 2); }\n"
                "fn through() { passes_on([1, 2, 3, 4]) }\n"
                "fn passes_on(bytes: [u8; 4]) { check(bytes, 10) }\n"
                "fn calls() { quiet([1, 2, 3, 4]) }\n"
                "fn quiet(bytes: [u8; 4]) { total(bytes); }\n"
                "fn debug() { soft([1, 2, 3, 4]) }\n"
                "fn soft(bytes: [u8; 4]) { debug_assert!(total(bytes) == 10); }\n"
                "fn total(bytes: [u8; 4]) -> i32 { bytes.iter().fold(0, |sum, byte| add(sum, *byte as i32)) }\n")
        self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [])
        # The cases whose function of the file only calls, or holds a debug_assert! alone, are refused as before.
        self.assertEqual(unchecked("rust", rust), ["test_calls", "test_debug"])
        # The gate's own answer for the smallest such file, and for the same file without its failing line.
        folder = "tests/nanolize_contracts/"
        helper = RUST_TEST.replace("fn add_zero() {\n    assert_eq!(add(0, 0), 0);\n}",
                                   "fn add_zero() {\n    zero([0; 4]);\n}\n\nfn zero(bytes: [u8; 4]) {\n    assert_eq!(add(bytes[0].into(), 0), 0);\n}")
        self.assertNotEqual(helper, RUST_TEST)
        self.assertEqual(self.reasons(folder + "add/test_add.rs", helper, "rust"), [])
        quiet = helper.replace("    assert_eq!(add(bytes[0].into(), 0), 0);\n", "    add(bytes[0].into(), 0);\n")
        self.assertNotEqual(quiet, helper)
        code, said = self.reasons(folder + "add/test_add.rs", quiet, "rust")
        self.assertEqual((code, said.partition(": ")[0]), ("no_assertion", "test_add_zero"))
        # Only a ";" between brackets that close before the block's brace is passed over: the one that ends a
        # statement still begins the head of the block after it, in Rust and in the other languages alike.
        start = leaf_test_design._head_start
        for language, code, head in (
                ("rust", "let a = [0u8; 4]; fn check(bytes: [[u8; 2]; 2]) -> [u8; 4] {", " fn check(bytes: [[u8; 2]; 2]) -> [u8; 4] "),
                ("rust", "each!(let first = 1; let holds = |x| {", " let holds = |x| "),
                ("cpp", "int n = 3; for (int i = 0; i < n; i++) {", " i++) "),
                ("go", "n := 3; for i := 0; i < len(a[1]); i++ {", " i++ ")):
            self.assertEqual(code[start(language, code, len(code) - 1):-1], head, code)

    def test_a_rust_function_keeps_its_name_whatever_its_parameters_are_called(self):
        # The name of a Rust function is what follows the word fn. Read as what follows the letters fn, a
        # parameter named fname gave its function the name ame, and a case whose failing line stands in that
        # function was refused as one that nothing can fail, though it has that line in a function it calls.
        unchecked, named = leaf_test_design._unchecked_cases, leaf_test_design._block_name
        rust = ("use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n"
                '        ("named", named), ("pointer", pointer), ("matched", matched), ("calls", calls), ("typed", typed),\n    ]\n}\n\n'
                'fn named() { check("two") }\n'
                "fn check(fname: &str) { assert_eq!(add(fname.len() as i32, 0), 3); }\n"
                "fn pointer() { applies(add_one) }\n"
                "fn applies(fn_ptr: fn(i32) -> i32) { assert_eq!(fn_ptr(1), 2); }\n"
                "fn add_one(value: i32) -> i32 { add(value, 1) }\n"
                "fn matched() { holds(1) }\n"
                "fn holds(fnmatch: i32) -> fn(i32) -> i32 { assert!(add(fnmatch, 1) == 2); add_one }\n"
                "fn calls() { quiet(1) }\n"
                "fn quiet(fnord: i32) { add(fnord, 1); }\n"
                "fn typed() { let _run: fn(i32) -> i32 = add_one; }\n")
        self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [])
        # The cases whose function only calls, or only names the type of a function, are refused as before.
        self.assertEqual(unchecked("rust", rust), ["test_calls", "test_typed"])
        # The gate's own answer for the smallest such file.
        helper = RUST_TEST.replace("fn add_zero() {\n    assert_eq!(add(0, 0), 0);\n}",
                                   "fn add_zero() {\n    zero(0);\n}\n\nfn zero(fnumber: i32) {\n    assert_eq!(add(fnumber, 0), 0);\n}")
        self.assertNotEqual(helper, RUST_TEST)
        self.assertEqual(self.reasons("tests/nanolize_contracts/add/test_add.rs", helper, "rust"), [])
        # What names a block, and what does not: the type of a function, a word that begins with fn. A macro is
        # named with or without white space around its mark, a function after a tab or a line break too.
        for head, name in ((" fn check(fname: &str) ", "check"), (" fn applies(fn_ptr: fn(i32) -> i32) ", "applies"),
                           (" let run: fn(i32) -> i32 = ", None), (" if fnmatch(1) ", None), (" fn\tcheck() ", "check"),
                           (" pub fn\n    check<T>(value: T) ", "check"), (" macro_rules! holds ", "holds"),
                           (" macro_rules!holds ", "holds"), (" macro_rules ! holds ", "holds"),
                           (" let holds = |fnumber: i32| ", "holds")):
            self.assertEqual(named("rust", head), name, head)

    def test_a_go_function_keeps_its_name_whatever_stands_between_the_block_before_it_and_itself(self):
        # No ";" ends a Go statement, so the head of a function's block holds what stands between the block before
        # it and itself. The name of a Go function is what follows the word func. Read as what follows the letters
        # func, a call of funcLimit above a function gave that function the name Limit, and a case whose failing
        # line stands in that function was refused as one that nothing can fail, though it has that line in a
        # function of the file that it calls.
        unchecked, named = leaf_test_design._unchecked_cases, leaf_test_design._block_name
        opening = GO_TEST.partition("// Two small numbers.")[0]
        expect = 'func expect(got, want int) {\n\tif got != want {\n\t\tpanic("wrong sum")\n\t}\n}\n\n'
        case = "func TestAdd(t *testing.T) {\n\texpect(calc.Add(1, 2), limit)\n}\n\n"
        go = opening + "var limit = funcLimit(3)\n\n" + expect + case + "func funcLimit(most int) int {\n\treturn most\n}\n"
        self.assertNotIn("{", opening)  # no block stands before the first function: its head begins with the file
        self.assertEqual(compiled.toolkit("go").check_file("test", go), [])
        self.assertEqual(unchecked("go", go), [])
        self.assertEqual(self.reasons("tests/nanolize_contracts/add/add_test.go", go, "go"), [])
        # The same file without the call above the function passed before, and passes.
        self.assertEqual(unchecked("go", opening + "var limit = 3\n\n" + expect + case), [])
        # A file whose function only calls is refused as before.
        quiet = go.replace('\tif got != want {\n\t\tpanic("wrong sum")\n\t}\n', "\t_ = got + want\n")
        self.assertNotEqual(quiet, go)
        code, said = self.reasons("tests/nanolize_contracts/add/add_test.go", quiet, "go")
        self.assertEqual((code, said.partition(": ")[0]), ("no_assertion", "TestAdd"))
        # The other way: the block of an if that calls funcs had the name s, so a case that only holds a variable s
        # passed for one that uses it, though nothing can fail that case.
        held = (opening + "func TestAdd(t *testing.T) {\n\ts := calc.Add(1, 2)\n\t_ = s\n}\n\n"
                'func positive(x int) {\n\tif funcs(x) {\n\t\tpanic("positive")\n\t}\n}\n\n'
                "func funcs(x int) bool {\n\treturn x > 0\n}\n")
        self.assertEqual(compiled.toolkit("go").check_file("test", held), [])
        self.assertEqual(unchecked("go", held), ["TestAdd"])
        # What names a block, and what does not. A function, a method and a function with type parameters are
        # named by the word after func, also after a line break or a comment (which the reader gets as blanks),
        # and whatever function types their parameters have; a function value by what it is assigned to; a
        # function literal that is handed on, started or deferred by nothing; a word that begins with func by
        # nothing, before a bracket or not.
        for head, name in (("\nfunc expect(got, want int) ", "expect"),
                           ("\nvar limit = funcLimit(3)\n\nfunc expect(got, want int) ", "expect"),
                           ("\nvar limit = funcLimit(3)\n\nvar holds = func(x int) ", "holds"),
                           ("\nfunc funcLimit(most int) int ", "funcLimit"), (" funcs := func(x int) ", "funcs"),
                           (" if funcs(x) ", None), (" switch funcKind(x) ", None), (" for funcIndex := range items ", None),
                           (" if x > funcName ", None),
                           ("\nfunc (r *Stack) Push(x int) ", "Push"), ("\nfunc(r *Stack) Push(x int) ", "Push"),
                           ("\nfunc (s *Stack[T]) Push(x T) ", "Push"), ("\nfunc Map[T any](items []T) []T ", "Map"),
                           ("\nfunc apply(f func(int) int) int ", "apply"), ("\nfunc\n\tapply(x int) ", "apply"),
                           (leaf_test_design._code_view("go", "\nfunc /* its name */ apply(x int) "), "apply"),
                           (leaf_test_design._code_view("go", "\nfunc // its name\n\tapply(x int) "), "apply"),
                           ("\nvar hook func(int) int\n\nfunc expect(got int) ", "expect"),
                           ("\ntype Op func(int) int\n\nfunc (op Op) expect(got int) ", "expect"),
                           (" holds := func(x int) ", "holds"), (" var holds = func(x int) bool ", "holds"),
                           (" holds = func (x int) ", "holds"), (" t.Run(name, func(t *testing.T) ", None),
                           (" go func() ", None), (" defer func() ", None)):
            self.assertEqual(named("go", head), name, head)

    def test_a_rust_function_named_by_a_raw_identifier_keeps_its_whole_name(self):
        # A raw identifier (r#try) is one name. Read as the word before its mark, a function named by one had the
        # name r, and a case that only holds a word r of its own (a variable, the mark of a raw string) passed for
        # one that uses that function, though nothing can fail that case.
        unchecked, named = leaf_test_design._unchecked_cases, leaf_test_design._block_name
        opening = "use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![%s]\n}\n\n"
        checks = "fn r#try(fname: &str) { assert_eq!(add(fname.len() as i32, 0), 3); }\n"
        for case, refused in (
                ("fn a() { let r = add(1, 2); let _ = r; }\n", ["test_a"]),              # a variable r
                ('fn a() { let _ = add(1, 2); let _said = r#"two"#; }\n', ["test_a"]),  # the mark of a raw string
                ('fn a() { r#try("two") }\n', []),                                       # the function, by its name
                ('fn a() { through() }\nfn through() { r#try("two") }\n', [])):          # and through another one
            rust = opening % '("a", a)' + case + checks
            self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [], case)
            self.assertEqual(unchecked("rust", rust), refused, case)
        # A case that calls such a function is refused where that function only calls, as before.
        quiet = opening % '("a", a)' + 'fn a() { r#try("two") }\nfn r#try(fname: &str) { add(fname.len() as i32, 0); }\n'
        self.assertEqual(unchecked("rust", quiet), ["test_a"])
        # An entry of the list that names its function by a raw identifier is read as before, by what the function
        # holds: where the function has that name, and where it has the plain one, which is the same name.
        for entry, function in (("r#try", "r#try"), ("r#check", "check")):
            for body, refused in (("assert_eq!(add(1, 2), 3);", []), ("add(1, 2);", ["test_run"])):
                rust = opening % ('("run", %s)' % entry) + "fn %s() { %s }\n" % (function, body)
                self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [], rust)
                self.assertEqual(unchecked("rust", rust), refused, rust)
        # The gate's own answer for the smallest file whose case only holds a word r.
        held = RUST_TEST.replace("fn add_zero() {\n    assert_eq!(add(0, 0), 0);\n}",
                                 "fn add_zero() {\n    let r = add(0, 0);\n    let _ = r;\n}\n\n" + checks.rstrip("\n"))
        self.assertNotEqual(held, RUST_TEST)
        code, said = self.reasons("tests/nanolize_contracts/add/test_add.rs", held, "rust")
        self.assertEqual((code, said.partition(": ")[0]), ("no_assertion", "test_add_zero"))
        # What names a block: the raw identifier whole after the word fn or the mark of a macro, whatever word it
        # holds; a plain name as before, r too.
        for head, name in ((" fn r#try(fname: &str) ", "r#try"), (" pub fn\n    r#match<T>(value: T) ", "r#match"),
                           (" fn r#fn_x() ", "r#fn_x"), (" fn r#fn() ", "r#fn"), (" macro_rules! r#holds ", "r#holds"),
                           (" macro_rules!r#holds ", "r#holds"), (" fn r() ", "r"), (" fn check(r#fn: u8) ", "check"),
                           (" fn check(fname: &str) ", "check"), (" let run: fn(i32) -> i32 = ", None)):
            self.assertEqual(named("rust", head), name, head)

    def test_the_head_of_a_rust_block_is_read_once_however_many_semicolons_stand_in_its_brackets(self):
        # Every ";" in brackets is passed over. Read again from each of them to the brace, a head with thousands of
        # them (the rows of a macro's call: if rows!(1, 2; 3, 4; ...) {) took the square of its length: seconds
        # for twelve thousand characters, minutes for a file of the size a designed file may have.
        class Counted(str):
            """A text that counts the characters taken from it by their place."""
            read = 0

            def __getitem__(self, place):
                Counted.read += len(range(*place.indices(len(self)))) if isinstance(place, slice) else 1
                return str.__getitem__(self, place)
        before, head = "fn first() { one(); }", "\nif rows!(" + "1, 2; " * 2000 + ") "
        text = Counted(before + head + "{")
        self.assertEqual(leaf_test_design._head_start("rust", text, len(text) - 1), len(before))
        self.assertLessEqual(Counted.read, len(head) + 1)  # each character of the head once, and the brace before it
        # The gate's answer for a file with such a head is what it is for a file with a short one.
        rust = ("use calc::add;\n\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"rows\", rows), (\"calls\", calls)]\n}\n\n"
                "fn rows() { check() }\nfn check() {" + head + '{ panic!("differs"); } }\nfn calls() { add(1, 2); }\n')
        self.assertEqual(compiled.toolkit("rust").check_file("test", rust), [])
        self.assertEqual(leaf_test_design._unchecked_cases("rust", rust), ["test_calls"])

    def test_a_file_that_names_what_is_the_verifier_s_own_in_a_tree_is_refused(self):
        # A case runs with the tree as its working directory. A file that opens the verifier's directory there, or
        # the marks beside the tree, could tell that its leaf is knocked out, and fail without entering it.
        folder = "tests/nanolize_contracts/"
        self.assertEqual(leaf_test_design.VERIFIER_NAMES, (compiled.RUNTIME, compiled.MARKS))
        reads = CPP_TEST.replace("NANOLIZE_CHECK(sum(2, 3) == 5);",
                                 'NANOLIZE_CHECK(sum(2, 3) == 5); NANOLIZE_CHECK(fopen("%s", "r") == nullptr);')
        self.assertNotEqual(reads, CPP_TEST)
        for name in leaf_test_design.VERIFIER_NAMES:
            code, said = self.reasons(folder + "sum/test_sum.cpp", reads % (name + "/x"), "cpp")
            self.assertEqual(code, leaf_test_design.REFUSED_BEFORE_BUILD, name)
            self.assertIn("the verifier's own (" + name + ")", said)
        self.assertEqual(self.reasons(folder + "sum/test_sum.cpp", reads % "lib/sum.h", "cpp"), [])
        # In a comment too, and in a scenario file; said with what the toolkit refuses.
        code, said = self.reasons(folder + "add/scenario_add.go", GO_SCENARIO + "// reads .nanolize-compiled\n", "go", "scenario")
        self.assertEqual(code, leaf_test_design.REFUSED_BEFORE_BUILD)
        code, said = self.reasons(folder + "add/test_add.rs", RUST_TEST + 'fn main() {}\nconst MARKS: &str = "../.nanolize-marks";\n', "rust")
        self.assertEqual(code, leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertIn("fn main", said)
        self.assertIn("the verifier's own (.nanolize-marks)", said)
        # A file of the project that is named like the file in the verifier's directory is the project's.
        self.assertEqual(self.reasons(folder + "sum/test_sum.cpp", reads % compiled.UNITS, "cpp"), [])
        # Both roles are told, in the one entry that the builders of both prompts join for a compiled language.
        for language in leaf_test_design.COMPILED_PROBES:
            for told in (leaf_test_design._designer_prompt(60, kind=language), leaf_test_design._reviewer_prompt(language=language)):
                self.assertIn(compiled.RUNTIME, told)
                self.assertIn("may read nothing of the verifier's", told)
        self.assertIn(compiled.RUNTIME, prompts.text("shared.test_grounds.compiled"))

    def test_the_file_of_the_run_before_the_sessions_is_a_designed_test_file_of_its_language(self):
        for language, probe in leaf_test_design.COMPILED_PROBES.items():
            self.assertEqual(languages.generator(language, "test"), "compiled")
            kit = compiled.toolkit(language)
            self.assertEqual(kit.check_file("test", probe), [], language)
            self.assertEqual(len(kit.cases("test", probe)), 1, language)
            name = languages.get(language).designed_name("test", "nanolize_probe")
            self.assertEqual(languages.designed(name), (language, "test"))
        # A Go build compiles only what a file imports: the Go file imports the packages of the asked leaves.
        record = leaf_test_design.compiled_designs(self.plan(), self.root)["add"]
        (self.root / "cmd").mkdir()
        (self.root / "cmd/main.go").write_text("package main\n\nfunc main() {}\n")
        (self.root / "calc/internal").mkdir()
        (self.root / "calc/internal/deep.go").write_text("package internal\n")
        text = leaf_test_design._probe_text(record, self.root, ["calc/add.go", "calc/mul.go", "calc/add_test.go", "cmd/main.go",
                                                               "calc/internal/deep.go", "lib/sum.c", "gone/x.go"])
        self.assertIn('import (\n\t"testing"\n\n\t_ "example.test/calc/calc"\n)\n', text)
        self.assertEqual((compiled.toolkit("go").check_file("test", text), len(compiled.toolkit("go").cases("test", text))), ([], 1))
        self.assertEqual(leaf_test_design._probe_text(record, self.root), leaf_test_design.COMPILED_PROBES["go"])
        cpp = leaf_test_design.compiled_designs(self.plan(), self.root)["sum"]
        self.assertEqual(leaf_test_design._probe_text(cpp, self.root, ["lib/sum.c"]), leaf_test_design.COMPILED_PROBES["cpp"])
        # Every language with a compiled generator of test files has one.
        self.assertEqual(set(leaf_test_design.COMPILED_PROBES),
                         {name for name in languages.LANGUAGES if languages.generator(name, "test") == "compiled"})


class ReadingTests(Fixture):
    """How the harness reads a file of a compiled leaf: its cases, its place in a workspace, its earlier refusals."""

    def test_the_cases_of_a_file_are_the_ones_its_toolkit_reads_in_its_text(self):
        folder = "tests/nanolize_contracts/"
        named = leaf_test_design._content_tests
        self.assertEqual(named(GO_TEST, folder + "add/add_test.go"), ["TestAdd", "TestAddZero"])  # Go's own names
        self.assertEqual(named(CPP_TEST, folder + "sum/test_sum.cpp"), ["test_sum_of_two"])
        self.assertEqual(leaf_test_design._named({"path": folder + "sum/test_sum.cpp", "content": CPP_TEST})["names"],
                         ["test_sum_of_two"])
        # A pytest file and a vitest file are read as they were.
        self.assertEqual(named(PY_TEST, folder + "gen/test_gen.py"), ["test_make"])
        self.assertIsNone(named(CPP_TEST, folder + "sum/test_sum.py"))

    def test_a_scenario_file_s_recorded_cases_are_its_registrations(self):
        path = "tests/nanolize_contracts/sum/scenario_sum.cpp"
        test = {"path": path, "content": CPP_SCENARIO, "scenario": True, "language": "cpp"}
        recorded = {"scenario": {"cases": {path + "::scenario_sum_of_negatives": {"sha256": "0" * 64}}}}
        leaf_test_design._record_scenario(test, recorded)
        self.assertEqual((test["cases"], "strays" in test), (["scenario_sum_of_negatives"], False))
        # A case the text does not register (a name that is computed) is a stray, and the file is refused for it.
        recorded["scenario"]["cases"][path + "::scenario_other"] = {"sha256": "1" * 64}
        leaf_test_design._record_scenario(test, recorded)
        self.assertEqual((test["cases"], test["strays"]), (["scenario_sum_of_negatives"], 1))
        # Without the file's language its text is read as a Python file's: every case would be a stray.
        plain = {"path": path, "content": CPP_SCENARIO, "scenario": True}
        leaf_test_design._record_scenario(plain, recorded)
        self.assertEqual((plain["cases"], plain["strays"]), ([], 2))

    def test_only_a_file_of_the_leaf_s_language_is_read_from_a_workspace(self):
        workspace = self.root.parent / "workspace"
        folder = "tests/nanolize_contracts/add/"
        for name in ("add_test.go", "scenario_add.go", "test_add.py", "bench_add.go", "notes.txt"):
            (workspace / folder).mkdir(parents=True, exist_ok=True)
            (workspace / folder / name).write_text("text of " + name)
        read = leaf_test_design._written
        self.assertEqual(read(workspace, folder + "add_test.go", "add", language="go"), "text of add_test.go")
        self.assertEqual(read(workspace, folder + "scenario_add.go", "add", language="go"), "text of scenario_add.go")
        self.assertIsNone(read(workspace, folder + "test_add.py", "add", language="go"))   # a pytest file's name
        self.assertIsNone(read(workspace, folder + "bench_add.go", "add", language="go"))
        self.assertIsNone(read(workspace, folder + "add_test.go", "add"))                  # a leaf of the one command
        # A link a session left at its file's path is not followed: what it leads to is no file of the session's.
        secret = self.root.parent / "secret.txt"
        secret.write_text("what the session's sandbox hides")
        (workspace / folder / "link_test.go").symlink_to(secret)
        self.assertIsNone(read(workspace, folder + "link_test.go", "add", language="go"))
        (workspace / "tests/nanolize_contracts/mul").symlink_to(workspace / folder, target_is_directory=True)
        self.assertIsNone(read(workspace, "tests/nanolize_contracts/mul/add_test.go", "mul", language="go"))
        self.assertEqual(read(workspace, folder + "test_add.py", "add"), "text of test_add.py")
        self.assertEqual(sorted(leaf_test_design._drafts(workspace, "add", self.root, language="go")),
                         [folder + "add_test.go", folder + "scenario_add.go"])
        self.assertEqual(leaf_test_design._listed_files(
            {"tests": [{"path": folder + "add_test.go"}, {"path": folder + "test_add.py"}]}, workspace, "add", language="go"),
            {folder + "add_test.go": "text of add_test.go"})

    def test_a_session_that_is_asked_again_starts_from_the_refused_files_of_its_language(self):
        folder = "tests/nanolize_contracts/add/"
        refused = {folder + "add_test.go": (1, "a"), folder + "scenario_add.go": (1, "b"), folder + "test_add.py": (1, "c")}
        earlier = leaf_test_design._earlier_files
        self.assertEqual(sorted(earlier(self.root, "add", refused, set(refused), ["test", "scenario"], language="go")),
                         [folder + "add_test.go", folder + "scenario_add.go"])
        self.assertEqual(sorted(earlier(self.root, "add", refused, set(refused), ["test"], language="go")), [folder + "add_test.go"])
        # A leaf of the one command starts from its pytest files, as it did.
        self.assertEqual(sorted(earlier(self.root, "add", refused, set(refused), ["test", "scenario"])), [folder + "test_add.py"])

    def test_a_compiled_file_that_is_run_alone_after_a_trial_runs_where_the_job_s_checks_run(self):
        # After a trial that left the tree changed each file runs once more, alone. A pytest file runs in this
        # process, as it always did; a file of a compiled language is built first, so it goes where the checks run.
        folder = "tests/nanolize_contracts/"
        tests = [{"path": folder + "sum/test_sum.cpp", "language": "cpp", "check": {"name": "contract-sum"}},
                 {"path": folder + "gen/test_gen.py", "check": {"name": "contract-gen"}}]
        checks = [{"name": "contract-sum", "timeout": 30, "argv": ["x"]}, {"name": "contract-gen", "timeout": 30, "argv": ["y"]}]
        changed, here, there = iter([["stray.txt"], [], []]), [], []
        with patch.object(leaf_test_design, "_changed", lambda before, tree: next(changed)), \
                patch.object(leaf_test_design, "_restore", lambda tree, before: None), \
                patch.object(leaf_test_design.scoped, "_all_checks", lambda plan: checks), \
                patch.object(core, "_run_check", lambda tree, check: here.append(check["name"])), \
                patch.object(core, "_run_checks", lambda tree, batch, inputs: there.append([check["name"] for check in batch])):
            left = leaf_test_design._leaving(self.root, {}, {}, tests, time.time() + 600)
        self.assertEqual((here, there), (["contract-gen"], [["contract-sum"]]))
        self.assertEqual(left, {tests[0]["path"]: ["stray.txt"], tests[1]["path"]: ["stray.txt"]})

    def test_a_leaf_with_a_source_file_is_none_a_knockout_has_nothing_to_replace_in(self):
        plan = self.plan()
        records = leaf_test_design.compiled_designs(plan, self.root)
        every = ["add", "mul", "sum", "table", "gen"]
        # The header-only leaf has no file a knockout changes; the others have.
        self.assertEqual(leaf_test_design._nothing_to_knock_out(self.root, plan, every, records), {"table"})
        # Read without the records, as before there were any: no leaf of C or Go source has a Python function.
        self.assertEqual(leaf_test_design._nothing_to_knock_out(self.root, plan, every), {"add", "mul", "sum", "table"})


class WordsTests(unittest.TestCase):
    """What a designer of a compiled leaf's files, and their reviewer, is told."""

    def test_what_a_refusal_says_of_a_knockout_is_said_in_the_words_of_compiled_code(self):
        notes = leaf_test_design._knockout_notes
        survived = notes("no_behavioral_knockout_failure", {"outcome": "survived"}, language="cpp")
        self.assertEqual(survived, leaf_test_design.COMPILED_KNOCKOUT_NOTES["no_behavioral_knockout_failure"])
        self.assertIn("ends the running case when it is entered", survived[0])
        unrun = notes(leaf_test_design.NOT_RUN, {"outcome": "error", "reason": "knocked_build_failed"}, language="go")
        self.assertIn("(knocked_build_failed)", unrun[0])
        self.assertIn("has to build with the leaf knocked out", unrun[0])
        for code in ("no_behavioral_knockout_failure", "import_only_knockout_failure", "knockout_breaks_import",
                     leaf_test_design.NOT_RUN):
            said = " ".join(notes(code, {"reason": "heavy_check"}, language="rust"))
            self.assertTrue(said)
            for word in ("import", "module", "Python", "pytest"):
                self.assertNotIn(word, said, code)
        # A file of the one command reads what it always read.
        self.assertEqual(notes("import_only_knockout_failure", {}), leaf_test_design.KNOCKOUT_NOTES["import_only_knockout_failure"])
        self.assertIn("importing", " ".join(notes("knockout_breaks_import", {})))

    def test_a_file_that_leaves_something_or_does_not_repeat_is_told_where_such_a_file_writes(self):
        self.assertIn("NANOLIZE_TMP", leaf_test_design._left_note(["out.txt"], language="cpp")[1])
        self.assertIn("tmp_path", leaf_test_design._left_note(["out.txt"])[1])
        test = {"path": "t", "language": "go", "scenario": True}
        result = {"stability": {"unstable_cases": ["f::scenario_one"], "hash_seeds": [1, 2]}}
        said = leaf_test_design._unstable_note("not_repeated_identically", test, result)
        self.assertIn("scenario_one", said[0])
        self.assertEqual(said[1], leaf_test_design.COMPILED_VARIED_NOTE)
        self.assertNotIn("PYTHONHASHSEED", " ".join(said))
        plain = leaf_test_design._unstable_note("not_repeated_identically", {"path": "t"}, result)
        self.assertEqual(plain, (leaf_test_design.VARIED_NOTE,))
        # A test file whose repeated run ended otherwise is told the same, and one that was never repeated is not:
        # a file that did not pass on the original carries the code too, and nothing of it varied.
        compiled_test = {"path": "t", "language": "cpp"}
        unstable = leaf_test_design._unstable_note
        self.assertEqual(unstable("not_repeated_identically", compiled_test, {"stability": {"exit_stable": False}}),
                         (leaf_test_design.COMPILED_VARIED_NOTE,))
        self.assertEqual(unstable("not_repeated_identically", compiled_test, {"stability": {"exit_stable": True, "output_stable": False}}),
                         (leaf_test_design.COMPILED_VARIED_NOTE,))
        for never_repeated in (None, {}, {"status": "failed"}, {"stability": {"runs": 1, "exit_stable": True, "output_stable": True}}):
            self.assertEqual(unstable("not_repeated_identically", compiled_test, never_repeated), (), never_repeated)

    def test_a_build_that_gave_no_program_is_told_with_the_compiler_s_places(self):
        path = "tests/nanolize_contracts/sum/test_sum.cpp"
        places = [{"file": "lib/sum.c", "line": 3, "word": "expected ';'"},
                  {"file": path, "line": 7, "word": "'total' was not declared in this scope"},
                  {"file": path, "line": 9, "word": "too many arguments to function 'sum'"}]
        result = {"status": "failed", "exit_code": 2, "build": {"status": "failed", "places": places}}
        code, said = leaf_test_design._unbuilt({"path": path}, result)
        self.assertEqual(code, leaf_test_design.BUILD_FAILED)
        # The places in the file itself, and how many lie elsewhere.
        self.assertIn(path + ":7: 'total' was not declared in this scope; " + path + ":9: too many arguments", said)
        self.assertIn("and 1 more places in other files", said)
        self.assertNotIn("lib/sum.c:3", said)
        # Without a place in the file: the places there are. Without any, and for a build that ran out of time, that.
        self.assertEqual(leaf_test_design._build_note({"build": {"places": places[:1]}}, path), "lib/sum.c:3: expected ';'")
        self.assertEqual(leaf_test_design._build_note({"build": {"status": "failed", "places": []}}), "the compiler named no place")
        # Where no compiler named a place, what the toolkit itself said of the build, on one line.
        self.assertEqual(leaf_test_design._build_note({"build": {"status": "failed", "places": [], "error": "the shell's\n  subdirectory build/cmake is not there"}}),
                         "the compiler named no place: the shell's subdirectory build/cmake is not there")
        # A file whose build names places in the project alone is not told to correct them "in the file".
        code, said = leaf_test_design._unbuilt({"path": path}, {"build": {"status": "failed", "places": places[:1]}})
        self.assertEqual(code, leaf_test_design.BUILD_FAILED)
        self.assertIn("the compiler names no place in the file itself, only in files of the project that it includes or is "
                      "built with: lib/sum.c:3: expected ';'", said)
        self.assertNotIn("Correct what the compiler names in the file", said)
        self.assertEqual(leaf_test_design._build_note({"build": {"status": "timed_out", "limit": 1800}}),
                         "the build took longer than its limit of 1800 seconds")
        # A build that ran out of its time is not told to correct what a compiler named.
        code, said = leaf_test_design._unbuilt({"path": path}, {"build": {"status": "timed_out", "limit": 600}})
        self.assertEqual(code, leaf_test_design.BUILD_FAILED)
        self.assertIn("the build took longer than its limit of 600 seconds", said)
        self.assertNotIn("Correct what the compiler names", said)
        # A toolchain that was not there for the file is no fault of the file, and nothing a rework could meet.
        self.assertIn(leaf_test_design.TOOLCHAIN_MISSING, leaf_test_design.UNREWORKED)
        self.assertNotIn(leaf_test_design.BUILD_FAILED, leaf_test_design.UNREWORKED)
        code, said = leaf_test_design._unbuilt({"path": path}, {"build": {"status": "unavailable", "missing": ["g++"]}})
        self.assertEqual(code, leaf_test_design.TOOLCHAIN_MISSING)
        self.assertIn("(missing: g++)", said)

    def test_a_file_that_fails_on_the_original_is_told_which_of_its_cases_did_not_pass(self):
        path = "tests/nanolize_contracts/sum/test_sum.cpp"
        result = {"case_status": {path + "::test_sum_of_two": "passed", path + "::test_sum_is_wrong": "failed",
                                  path + "::test_ends_badly": "errors", path + "::test_left": "skipped"}}
        said, = leaf_test_design._failed_cases_note(result)
        self.assertIn("did not pass: test_sum_is_wrong, test_ends_badly; 1 other cases passed.", said)
        self.assertIn("a file that only a checkout holds", said)  # where a case fails for a file that is not there
        self.assertEqual(leaf_test_design._failed_cases_note({"case_status": {path + "::test_sum_of_two": "passed"}}), ())
        self.assertEqual(leaf_test_design._failed_cases_note({"status": "failed"}), ())

    def test_the_designer_of_a_compiled_leaf_reads_its_language_s_instructions(self):
        # What a Python scenario file is, with the two numbers the builder puts into it for a session that reads it.
        scenarios = prompts.render("test_designer.scenarios", max_tests=str(leaf_test_design.MAX_TESTS),
                                   max_scenario_functions=str(design_static.MAX_SCENARIO_FUNCTIONS))
        for language, entry in (("cpp", "test_designer.cpp"), ("rust", "test_designer.rust"), ("go", "test_designer.go")):
            told = leaf_test_design._designer_prompt(45, kind=language, scenarios=True, earlier=True)
            first = prompts.render("test_designer.prompt", light_seconds=45,
                                   forbidden_imports=leaf_test_design.COMPILED_FORBIDDEN_IMPORTS,
                                   forbidden_calls=leaf_test_design.COMPILED_FORBIDDEN_CALLS, external_contract="",
                                   max_gpus=str(leaf_test_design.MAX_DESIGNED_GPUS))
            # After the instructions the grounds of a refusal, which they say follow them, and those of a file of
            # a compiled language; then the language's own: how a file is written, and what the harness refuses
            # of one before it runs it, which the reviewer of the files reads in the same words.
            self.assertEqual(told, "\n\n".join([first, prompts.text("shared.test_grounds"),
                                                prompts.text("shared.test_grounds.compiled"), prompts.text(entry),
                                                prompts.text("shared.test_refusals." + language),
                                                prompts.text("test_designer.compiled"),
                                                prompts.text("test_designer.compiled.scenarios"),
                                                prompts.text("test_designer.earlier")]))
            # Neither the modules a pytest file may not import nor what a Python scenario file is.
            self.assertNotIn("unittest.mock", told)
            self.assertNotIn(scenarios, told)
            self.assertNotIn(prompts.text("test_designer.vitest"), told)
            plain = leaf_test_design._designer_prompt(45, kind=language)
            self.assertNotIn(prompts.text("test_designer.compiled.scenarios"), plain)
            # A graph-contract manifest's names are of modules: such a session reads nothing of them.
            self.assertEqual(leaf_test_design._designer_prompt(45, True, kind=language), plain)
        # The designers of pytest and of vitest files read what they read.
        self.assertNotIn(prompts.text("test_designer.compiled"), leaf_test_design._designer_prompt(45))
        self.assertNotIn(prompts.text("test_designer.compiled"), leaf_test_design._designer_prompt(45, kind="node"))
        self.assertIn(prompts.text("test_designer.vitest"), leaf_test_design._designer_prompt(45, kind="node"))

    def test_the_instructions_say_what_a_designer_of_each_language_must_know(self):
        every = prompts.text("test_designer.compiled")
        self.assertIn("sh " + leaf_test_design.COMPILED_SCRIPT + " test", every)       # how a draft is built and run
        for word in (leaf_test_design.REFUSED_BEFORE_BUILD, leaf_test_design.BUILD_FAILED, "knocked out"):
            self.assertIn(word, every)
        self.assertIn("test_<name>.cpp", prompts.text("test_designer.cpp"))
        self.assertIn("NANOLIZE_TEST", prompts.text("test_designer.cpp"))
        self.assertIn("test_<name>.rs", prompts.text("test_designer.rust"))
        self.assertIn("<name>_test.go", prompts.text("test_designer.go"))
        self.assertIn("//go:build nanolize", prompts.text("test_designer.go"))        # a file without it is refused

    def test_what_the_instructions_name_as_refused_before_a_build_is_what_the_toolkit_refuses(self):
        # The instructions of a language say what its toolkit refuses in a file's text (the toolkit's rule, said to a
        # designer in words of mine): each thing they name is in them, and makes a valid file one the toolkit refuses.
        # (The list is an entry of its own, which the designer and the reviewer of a language's files both read.)
        valid = {"cpp": CPP_TEST, "rust": RUST_TEST, "go": GO_TEST}
        self.assertEqual(set(NAMED_AS_REFUSED), set(leaf_test_design.COMPILED_PROBES))
        for language, named in NAMED_AS_REFUSED.items():
            kit, told = compiled.toolkit(language), prompts.text("shared.test_refusals." + language)
            self.assertIn(told, leaf_test_design._designer_prompt(60, kind=language))
            self.assertIn(told, leaf_test_design._reviewer_prompt(language=language))
            self.assertEqual(kit.check_file("test", valid[language]), [], language)
            for word, line in named.items():
                self.assertIn(word, told, language)
                old, arrow, new = line.partition("=>")
                text = valid[language].replace(old, new) if arrow else valid[language] + line
                self.assertNotEqual(text, valid[language], (language, word))
                self.assertTrue(kit.check_file("test", text), (language, word))
        # The knockout's switch of the Rust runner by the toolkit's own name for it.
        self.assertIn("(%s)" % compiled.toolkit("rust").SWITCH, prompts.text("shared.test_refusals.rust"))
        refused = compiled.toolkit("rust").check_file("test", RUST_TEST + "fn run() { %s(); }\n" % compiled.toolkit("rust").SWITCH)
        self.assertTrue(refused)

    def test_the_reviewer_of_a_compiled_language_s_files_is_told_how_they_are_read(self):
        told = leaf_test_design._reviewer_prompt(True, language="cpp", earlier=True)
        # After the instructions what every review reads: the words a veto's ground is named with (those of a
        # review of C++ files with a scenario file and a file that answers a veto) and the grounds of a refusal
        # themselves, with those of a file of a compiled language, which the designer of the files read too.
        ground = prompts.render("test_reviewer.ground", words=(
            "tautological, implementation_detail, not_public, identity_or_type, machine, device, packaging, "
            "not_deterministic, earlier_reason, other"))
        self.assertEqual(told, "\n\n".join([prompts.text("test_reviewer.prompt"), ground, prompts.text("shared.test_grounds"),
                                            prompts.text("shared.test_grounds.compiled"),
                                            prompts.text("test_reviewer.scenarios"),
                                            prompts.text("test_reviewer.compiled"), prompts.text("shared.test_refusals.cpp"),
                                            prompts.text("test_reviewer.earlier"),
                                            prompts.text("test_reviewer.compiled.earlier")]))
        self.assertNotIn(prompts.text("test_reviewer.compiled"), leaf_test_design._reviewer_prompt(True))

    def test_the_reviewer_of_a_corrected_file_of_a_compiled_language_is_told_that_unchanged_names_nothing(self):
        # The entry of a corrected file has ``unchanged``; of a file of a compiled language the list is empty
        # whatever was corrected (no reader of this module reads which of its cases stayed), and the paragraph
        # every review reads after a veto says that every function the list does not name was written or
        # changed since. So such a review is told, last, that the list names nothing there: a case may be as
        # the first reviewer read it.
        entry = prompts.text("test_reviewer.compiled.earlier")
        self.assertIn("unchanged names nothing", entry)
        self.assertIn("take every case as written or changed after that review", entry)
        for language in ("cpp", "rust", "go"):
            for more in ({}, {"scenarios": True}, {"performance": True}, {"performance": True, "declared": True}):
                told = leaf_test_design._reviewer_prompt(language=language, earlier=True, **more)
                self.assertTrue(told.endswith(prompts.text("test_reviewer.earlier") + "\n\n" + entry), (language, more))
                self.assertEqual(told.count(entry), 1)
                self.assertNotIn(prompts.text("test_reviewer.node.earlier"), told)
                # Beside any one command: the paragraph is of the files' language, not of the design's.
                self.assertTrue(leaf_test_design._reviewer_prompt(language=language, earlier=True, kind="node",
                                                                  runner="jest", **more).endswith(entry))
            self.assertNotIn(entry, leaf_test_design._reviewer_prompt(language=language))
        # A review of pytest, vitest or Jest files does not read it: their lists name what did not change.
        for more in ({}, {"kind": "node", "runner": "vitest"}, {"kind": "node", "runner": "jest"}):
            self.assertNotIn(entry, leaf_test_design._reviewer_prompt(earlier=True, **more))
        # What the sentence says is what the code does: of a file of each language, a test file, a scenario
        # file and a benchmark file (by its path), corrected or as it was, the list is empty.
        for path, text in (("tests/nanolize_contracts/sum/test_sum.cpp", CPP_TEST),
                           ("tests/nanolize_contracts/sum/scenario_sum.cpp", CPP_SCENARIO),
                           ("tests/nanolize_contracts/sum/bench_sum.cpp", CPP_TEST),
                           ("tests/nanolize_contracts/sum/test_sum.rs", RUST_TEST),
                           ("tests/nanolize_contracts/sum/scenario_sum.rs", RUST_SCENARIO),
                           ("tests/nanolize_contracts/sum/bench_sum.rs", RUST_TEST),
                           ("tests/nanolize_contracts/add/add_test.go", GO_TEST),
                           ("tests/nanolize_contracts/add/scenario_add_test.go", GO_SCENARIO),
                           ("tests/nanolize_contracts/add/bench_add_test.go", GO_TEST)):
            self.assertEqual(leaf_test_design._unchanged(text, text, path), [], path)
            self.assertEqual(leaf_test_design._unchanged(text, text + "\n", path), [], path)


class DispatchTests(Fixture):
    """design_tests: each leaf is asked of its own language's generator inside the one design."""

    def test_each_leaf_is_asked_for_files_of_its_own_language_in_one_design(self):
        accepted, rejected, failures, _ = self.design(["add", "sum", "gen"])
        self.assertEqual((rejected, failures), ([], []))
        by_leaf = {test["capability"]: test for test in accepted}
        folder = "tests/nanolize_contracts/"
        self.assertEqual({leaf: (test["path"], test["names"], test.get("language")) for leaf, test in by_leaf.items()},
                         {"add": (folder + "add/add_test.go", ["TestAdd", "TestAddZero"], "go"),
                          "sum": (folder + "sum/test_sum.cpp", ["test_sum_of_two"], "cpp"),
                          "gen": (folder + "gen/test_gen.py", ["test_make"], None)})
        # The check of a compiled leaf's file is the words of a compiled check with the file, the environment and
        # the time limit of the language's own check; the Python leaf's is the one command's.
        records = leaf_test_design.compiled_designs(self.plan(), self.root)
        go = by_leaf["add"]["check"]
        self.assertEqual(go["argv"], compiled.command("go", "test", records["add"]["shell"], [folder + "add/add_test.go"],
                                                      "{junit_path}"))
        self.assertEqual((go["env"], go["timeout"], go["test_nodes"], go["inputs"], go["role"], go["compare"], go["capabilities"]),
                         ({"GOFLAGS": "-mod=mod", "GOMODCACHE": "/cache/go mod"}, 77, [folder + "add/add_test.go"],
                          [folder + "add/add_test.go"], "contract", "exit", ["add"]))
        self.assertEqual(by_leaf["sum"]["check"]["argv"][:6], [compiled.MARKER, "run", "--language", "cpp", "--kind", "test"])
        self.assertEqual(by_leaf["gen"]["check"]["argv"],
                         [sys.executable, "-B", "tests/run_one.py", folder + "gen/test_gen.py", "{junit_path}"])
        # One run before the sessions a language, and one session a leaf, each in the leaf's own directory.
        self.assertEqual(sorted(self.probed), ["cpp", "go"])
        self.assertEqual(sorted(path.name for path in (self.directory / "round-1").iterdir()), ["add", "gen", "sum"])
        told = self.sessions()
        for leaf, language in (("add", "go"), ("sum", "cpp")):
            environment = told[leaf]["payload"]["test_environment"]
            self.assertEqual((environment["argv"], environment["env"], environment["language"], environment["build_shell"]),
                             (records[leaf]["test"]["argv"], records[leaf]["test"].get("env", {}), language, records[leaf]["shell"]))
            self.assertEqual(environment["draft_command"], ["sh", leaf_test_design.COMPILED_SCRIPT, "test", "<file>"])
            # Its workspace holds the command that builds and runs a draft, and no program of a pytest file's rules.
            self.assertEqual(told[leaf]["held"], {leaf_test_design.COMPILED_SCRIPT: True, ".nanolize/check_design.py": False,
                                                  compiled.RUNTIME: False, leaf_test_design.EXTERNAL_NAMES_FILE: False})
            self.assertIn(prompts.text("test_designer.compiled"), "\n".join(told[leaf]["prompt"]))
        self.assertIn(prompts.text("test_designer.go"), "\n".join(told["add"]["prompt"]))
        self.assertIn(prompts.text("test_designer.cpp"), "\n".join(told["sum"]["prompt"]))
        # The Python leaf's session is what it was.
        self.assertEqual(told["gen"]["payload"]["test_environment"]["argv"], self.template["argv"])
        self.assertNotIn("language", told["gen"]["payload"]["test_environment"])
        self.assertEqual((told["gen"]["held"][".nanolize/check_design.py"], told["gen"]["held"][leaf_test_design.COMPILED_SCRIPT]),
                         (True, False))
        self.assertNotIn(prompts.text("test_designer.compiled"), "\n".join(told["gen"]["prompt"]))

    def test_no_designer_of_pytest_files_is_asked_for_a_leaf_of_c_sources_with_a_python_script(self):
        # The real run: C++ capabilities and a Python script made every one of them Python's, and each got a
        # designer of pytest files. The leaf's language is its own: a tenth of its source is not Python.
        plan = self.plan()
        self.assertTrue(leaf_test_design.asked(plan["capabilities"][3]["files"], "python"))  # by the one command: asked
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST, "test_sum.py": PY_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual([test["path"] for test in accepted], ["tests/nanolize_contracts/sum/test_sum.cpp"])
        # A pytest file that such a session lists all the same is no file of the leaf: its name is what is wrong.
        self.assertEqual([(item["path"], item["reasons"][0]) for item in rejected],
                         [("tests/nanolize_contracts/sum/test_sum.py", "invalid_or_taken_path")])
        told = self.sessions()["sum"]
        self.assertEqual((told["held"][".nanolize/check_design.py"], told["payload"]["test_environment"]["language"]),
                         (False, "cpp"))
        self.assertEqual(failures, [])

    def test_a_leaf_the_tree_has_no_build_shell_for_is_asked_as_before(self):
        # C sources in a manifest that names no build shell: the leaf is no leaf of the toolkit, and the one
        # command asks it as it always did (a pytest designer, with the program of a pytest file's rules).
        self.wrote({"sum": {"test_sum.py": PY_TEST.replace("gen", "os").replace("os.make() == 1", "os.sep")}})
        accepted, rejected, failures, _ = self.design(["sum"], shell=None)
        self.assertEqual(([test["path"] for test in accepted], rejected, failures),
                         (["tests/nanolize_contracts/sum/test_sum.py"], [], []))
        self.assertEqual(self.sessions()["sum"]["held"][".nanolize/check_design.py"], True)
        self.assertEqual(self.probed, [])

    def test_a_design_of_compiled_leaves_alone_needs_no_command_for_a_pytest_file(self):
        accepted, rejected, failures, _ = self.design(["add"], template=None)
        self.assertEqual(([test["path"] for test in accepted], rejected, failures),
                         (["tests/nanolize_contracts/add/add_test.go"], [], []))
        # A leaf that is none of them cannot be asked without the command: said, not passed over.
        with self.assertRaisesRegex(ValueError, "needs the command for one designed test file"):
            self.design(["add", "gen"], template=None)

    def test_a_compiled_leaf_is_asked_whatever_the_one_command_runs(self):
        # A command that runs vitest files asks no leaf of Go source (leaf_test_design.asked): such a leaf was a
        # runner failure of the status other_ecosystem. It is asked by its own language's command all the same.
        vitest = {"argv": ["node", "node_modules/vitest/vitest.mjs", "run", "{test_file}", "--reporter=junit",
                           "--outputFile={junit_path}"]}
        self.assertFalse(leaf_test_design.asked(["calc/add.go"], leaf_test_design.designed_for(vitest)))
        accepted, rejected, failures, _ = self.design(["add"], template=vitest)
        self.assertEqual(([test["path"] for test in accepted], rejected, failures),
                         (["tests/nanolize_contracts/add/add_test.go"], [], []))
        # The Python leaf beside it is what it always was under such a command: asked by nobody.
        accepted, rejected, failures, _ = self.design(["add", "gen"], template=vitest)
        self.assertEqual(([test["capability"] for test in accepted], [(item["capability"], item["status"]) for item in failures]),
                         (["add"], [("gen", leaf_test_design.OTHER_ECOSYSTEM)]))

    def test_scenario_files_of_a_compiled_leaf_are_started_with_its_language_s_command(self):
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST, "scenario_sum.cpp": CPP_SCENARIO},
                    "add": {"scenario_add.go": GO_SCENARIO}})
        # The stand-in's command starts no Python interpreter through -m pytest: the one command offers no
        # scenario file, and a compiled leaf is offered its own all the same.
        accepted, rejected, failures, _ = self.design(["sum", "add"])
        self.assertEqual((rejected, failures), ([], []))
        shown = {test["path"]: test for test in accepted if test.get("scenario")}
        folder = "tests/nanolize_contracts/"
        self.assertEqual(sorted(shown), [folder + "add/scenario_add.go", folder + "sum/scenario_sum.cpp"])
        check = shown[folder + "sum/scenario_sum.cpp"]["check"]
        self.assertEqual((check["argv"][-2:], check["compare"], check["scenario"], check["test_nodes"], check["name"][:13]),
                         (["--", folder + "sum/scenario_sum.cpp"], "output", True, [folder + "sum/scenario_sum.cpp"],
                          "scenario-sum-"))
        self.assertEqual(check["argv"][check["argv"].index("--report") + 1], leaf_test_design.SCENARIO_REPORT)
        self.assertEqual(shown[folder + "sum/scenario_sum.cpp"]["language"], "cpp")
        told = self.sessions()
        self.assertEqual(told["sum"]["payload"]["wanted"], "tests_and_scenarios")
        self.assertIn(prompts.text("test_designer.compiled.scenarios"), "\n".join(told["sum"]["prompt"]))

    def test_what_the_gate_refuses_of_a_compiled_leaf_s_files_goes_back_with_its_reasons(self):
        self.wrote({"sum": {"test_main.cpp": CPP_TEST + "int main() { return 1; }\n",
                            "scenario_long.cpp": CPP_SCENARIO.replace("sum_of_negatives", "b" * 90)},
                    "add": {"add_test.go": GO_TEST.replace("//go:build nanolize\n\n", "")}})
        accepted, rejected, failures, _ = self.design(["sum", "add"])
        self.assertEqual((accepted, failures), ([], []))
        codes = {item["path"].rpartition("/")[2]: (item["reasons"][0], item.get("scenario", False)) for item in rejected}
        self.assertEqual(codes, {"test_main.cpp": (leaf_test_design.REFUSED_BEFORE_BUILD, False),
                                 "scenario_long.cpp": ("invalid_scenario_function", True),
                                 "add_test.go": (leaf_test_design.REFUSED_BEFORE_BUILD, False)})

    def test_where_the_run_before_the_sessions_fails_the_language_s_leaves_are_asked_as_they_always_were(self):
        said = "No test is designed for the capabilities of go source: the programs are not there."
        reads = "def test_reads():\n    assert 'func' in open('calc/%s.go').read()\n"
        self.wrote({"add": {"test_add.py": reads % "add"}, "mul": {"test_mul.py": reads % "mul"}, "sum": {"test_sum.cpp": CPP_TEST}})
        failing = lambda record: (leaf_test_design.TOOLCHAIN_MISSING, said) if record["language"] == "go" else (None, None)
        fallen = {}
        accepted, rejected, failures, _ = self.design(["add", "mul", "sum"], probe=failing, fallen=fallen)
        # No Go file can be built where the checks run, so the Go leaves are what they were before a job designed
        # for Go: beside a pytest command each is asked for pytest files, as it always was (a package with an
        # extension is tested through its binding). The C leaf is designed for in its own language.
        self.assertEqual((sorted(test["path"].rpartition("/")[2] for test in accepted), rejected, failures),
                         (["test_add.py", "test_mul.py", "test_sum.cpp"], [], []))
        self.assertEqual(sorted(self.probed), ["cpp", "go"])  # once a language, not once a leaf
        told = self.sessions()
        self.assertEqual((told["add"]["payload"]["test_environment"]["argv"], told["add"]["held"][".nanolize/check_design.py"],
                          told["add"]["held"][leaf_test_design.COMPILED_SCRIPT], "language" in told["add"]["payload"]["test_environment"]),
                         (self.template["argv"], True, False, False))
        self.assertEqual(told["sum"]["payload"]["test_environment"]["language"], "cpp")
        # What the caller records of it: why, and what became of the language's leaves.
        self.assertEqual(fallen, {"go": {"status": leaf_test_design.TOOLCHAIN_MISSING, "detail": said, "leaves": ["add", "mul"],
                                         "asked_with_the_one_command": ["add", "mul"]}})
        # A leaf that was a target only for want of knockout evidence is none any more: it has its valid tests.
        self.log.unlink()
        fallen = {}
        accepted, rejected, failures, _ = self.design(["add", "mul", "sum"], probe=failing, fallen=fallen, evidence=["mul"])
        self.assertEqual((sorted(self.sessions()), failures, fallen["go"]["asked_with_the_one_command"]), (["add", "sum"], [], ["add"]))
        # Without a command for one designed test file nothing asks them: each one's failure says why.
        self.log.unlink()
        fallen = {}
        accepted, rejected, failures, _ = self.design(["add", "mul", "sum"], template=None, probe=failing, fallen=fallen)
        self.assertEqual([(item["round"], item["capability"], item["status"], item["detail"]) for item in failures],
                         [(1, "add", leaf_test_design.TOOLCHAIN_MISSING, said), (1, "mul", leaf_test_design.TOOLCHAIN_MISSING, said)])
        self.assertEqual((sorted(self.sessions()), fallen["go"]["asked_with_the_one_command"]), (["sum"], []))

    def test_a_session_s_workspace_never_holds_what_was_built_in_the_tree(self):
        def built(tree):
            (tree / compiled.RUNTIME / "go-test").mkdir(parents=True)
            (tree / compiled.RUNTIME / "go-test" / "program").write_text("built")
        self.design(["add", "gen"], before=built)
        told = self.sessions()
        self.assertEqual((told["add"]["held"][compiled.RUNTIME], told["gen"]["held"][compiled.RUNTIME]), (False, False))
        self.assertTrue((self.tree / compiled.RUNTIME / "go-test" / "program").is_file())

    def test_the_files_of_a_compiled_language_are_reviewed_apart_with_what_holds_for_them(self):
        self.wrote({"add": {"add_test.go": GO_TEST}, "sum": {"test_sum.cpp": CPP_TEST, "scenario_sum.cpp": CPP_SCENARIO},
                    "gen": {"test_gen.py": PY_TEST}})
        accepted, rejected, failures, _ = self.design(["add", "sum", "gen"], reviewer=True, gpu=False)
        self.assertEqual((len(accepted), rejected, failures), (4, [], []))
        reviews = [entry for entry in self.told() if "leaf" not in entry["payload"]]
        kinds = {entry["payload"]["test_environment"].get("language"): (
            sorted(test["path"].rpartition("/")[2] for test in entry["payload"]["tests"]),
            sorted({test.get("language") for test in entry["payload"]["tests"]}, key=str)) for entry in reviews}
        # One kind of file to a reviewer: the pytest file, the C++ files, the Go file.
        self.assertEqual((len(reviews), kinds), (3, {None: (["test_gen.py"], [None]), "go": (["add_test.go"], ["go"]),
                                                     "cpp": (["scenario_sum.cpp", "test_sum.cpp"], ["cpp"])}))
        records = leaf_test_design.compiled_designs(self.plan(), self.root)
        for entry in reviews:
            environment, told = entry["payload"]["test_environment"], "\n".join(entry["prompt"])
            language = environment.get("language")
            self.assertEqual(prompts.text("test_reviewer.compiled") in told, language is not None)
            if language is None:
                self.assertEqual(environment["argv"], self.template["argv"])
            else:
                leaf = "sum" if language == "cpp" else "add"
                self.assertEqual((environment["argv"], environment["build_shell"], "packages" in environment, environment["gpu"]),
                                 (records[leaf]["test"]["argv"], records[leaf]["shell"], False, False))
        # What each review was told of a file's knockout: the leaf has a source file a knockout changes.
        self.assertEqual({test["path"].rpartition("/")[2]: test["knockout"] for entry in reviews for test in entry["payload"]["tests"]},
                         {"add_test.go": "failed", "test_sum.cpp": "failed", "scenario_sum.cpp": "failed", "test_gen.py": "failed"})

    def test_a_leaf_that_is_a_header_alone_is_told_that_its_knockout_is_skipped(self):
        self.wrote({"table": {"test_table.cpp": CPP_TEST}, "sum": {"test_sum.cpp": CPP_TEST}})
        accepted, _, _, _ = self.design(["table", "sum"])
        told = self.sessions()
        self.assertEqual((told["table"]["payload"].get("knockout"), told["sum"]["payload"].get("knockout")), ("none", None))
        # And what was accepted for it says that no knockout made it a test of the leaf: it counts for the leaf
        # without dynamic evidence, as the project's own checks of it do. A file of a leaf that is knocked out says nothing.
        self.assertEqual({test["capability"]: test.get("knockout_skipped") for test in accepted}, {"table": True, "sum": None})

    def test_a_session_that_is_asked_again_about_a_compiled_leaf_starts_from_its_refused_file(self):
        folder = "tests/nanolize_contracts/sum/"
        refused = CPP_TEST + "int main() { return 1; }\n"
        self.wrote({"sum": {"test_sum.cpp": refused}, "sum@again": {"test_sum.cpp": CPP_TEST}})
        accepted, rejected, failures, _ = self.design(["sum"], rounds=2)
        self.assertEqual(([test["path"] for test in accepted], [(item["round"], item["reasons"][0]) for item in rejected], failures),
                         ([folder + "test_sum.cpp"], [(1, leaf_test_design.REFUSED_BEFORE_BUILD)], []))
        first, second = [entry for entry in self.told() if "leaf" in entry["payload"]]
        self.assertNotIn("earlier_files", first["payload"])
        # The second session reads why the file was refused, is told that the file is in its workspace, and finds it
        # there as it was: it corrects it and does not write it again from nothing.
        self.assertEqual((second["payload"]["earlier_files"], second["earlier"], second["payload"]["feedback"][0]["path"]),
                         ([folder + "test_sum.cpp"], {folder + "test_sum.cpp": refused}, folder + "test_sum.cpp"))
        self.assertIn(prompts.text("test_designer.earlier"), "\n".join(second["prompt"]))

    def test_a_compiled_leaf_with_an_accepted_and_a_refused_file_is_asked_to_correct_the_refused_one(self):
        folder = "tests/nanolize_contracts/sum/"
        refused = CPP_TEST.replace("sum_of_two", "with_a_main") + "int main() { return 1; }\n"
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST, "test_main.cpp": refused},
                    "sum@again": {"test_main.cpp": CPP_TEST.replace("sum_of_two", "with_a_main")}})
        accepted, rejected, failures, _ = self.design(["sum"], rounds=2)
        self.assertEqual((sorted(test["path"].rpartition("/")[2] for test in accepted), failures),
                         (["test_main.cpp", "test_sum.cpp"], []))
        first, second = [entry["payload"] for entry in self.told() if "leaf" in entry["payload"]]
        # The leaf lacks nothing after the first round; it is asked again only for the file that round refused.
        self.assertEqual((second["wanted"], second["earlier_files"], second["existing_paths"]),
                         ("rework", [folder + "test_main.cpp"], [folder + "test_sum.cpp"]))

    def test_the_files_a_compiled_leaf_s_session_left_without_its_answer_are_taken_over(self):
        folder = "tests/nanolize_contracts/sum/"
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST, "@silent": True}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual(([test["path"] for test in accepted], rejected), ([folder + "test_sum.cpp"], []))
        self.assertEqual([(item["status"], item.get("drafts")) for item in failures], [("failed", 1)])
        first, finishing = [entry["payload"] for entry in self.told() if "leaf" in entry["payload"]]
        self.assertEqual((first["drafts"], finishing["drafts"]), ([], [folder + "test_sum.cpp"]))

    def test_scenario_files_that_the_owner_turned_off_are_off_for_a_compiled_leaf(self):
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST, "scenario_sum.cpp": CPP_SCENARIO}})
        accepted, rejected, failures, _ = self.design(["sum"], policy={"scenarios": False})
        told = self.sessions()
        self.assertNotIn("wanted", told["sum"]["payload"])
        self.assertNotIn(prompts.text("test_designer.compiled.scenarios"), "\n".join(told["sum"]["prompt"]))
        # A scenario file that the session lists all the same is one refusal, and the design goes on.
        self.assertEqual(([test["path"].rpartition("/")[2] for test in accepted], failures), (["test_sum.cpp"], []))
        self.assertEqual([(item["path"].rpartition("/")[2], item["reasons"], item["scenario"]) for item in rejected],
                         [("scenario_sum.cpp", ["scenarios_not_offered"], True)])

    def test_the_run_before_the_sessions_ends_with_the_time_rounds_may_start_in_and_says_what_it_found(self):
        record = leaf_test_design.compiled_designs(self.plan(), self.root)["sum"]
        ran = []

        def run(result):
            def checks(tree, batch, inputs):
                ran.append(batch[0])
                return [result]
            return patch.object(core, "_run_checks", checks)
        passed = {"status": "passed", "exit_code": 0, "case_status": {"t::test_a_designed_file_is_built": "passed"}}
        # With the design's window: the build and the run end with it. Without one they have the check's own limit.
        until = time.time() + 600
        with run(passed):
            self.assertEqual(leaf_test_design._probe_once(self.root, record, until), (None, None))
            self.assertEqual(leaf_test_design._probe_once(self.root, record), (None, None))
        self.assertTrue(time.monotonic() + 500 < ran[0]["_until"] <= time.monotonic() + 600, ran[0])
        self.assertNotIn("_until", ran[1])
        self.assertFalse((self.root / "tests/nanolize_contracts").exists())  # the file is gone again, with its directories
        # A build that the window cut short says nothing: the job ran out of time, the project is not said not to build.
        late = {"status": "failed", "exit_code": 2, "build": {"status": "timed_out", "limit": 5}}
        with run(late):
            self.assertEqual(leaf_test_design._probe_once(self.root, record, time.time() - 1), (None, None))
            status, said = leaf_test_design._probe_once(self.root, record, time.time() + 600)
        self.assertEqual(status, leaf_test_design.BUILD_FAILED)
        self.assertIn("the build took longer than its limit of 5 seconds", said)
        with run({"status": "timed_out", "exit_code": None}):
            self.assertEqual(leaf_test_design._probe_once(self.root, record, time.time() - 1), (None, None))
        # A program that was built and whose one case did not pass, or was not reported: no designer is asked.
        with run({"status": "failed", "exit_code": 1, "case_status": {"t::test_a_designed_file_is_built": "failed"}}):
            status, said = leaf_test_design._probe_once(self.root, record, time.time() + 600)
        self.assertEqual(status, leaf_test_design.NOT_COLLECTED)
        self.assertIn("was built with the project's build shell, and its test did not pass (exit status 1)", said)
        with run({"status": "passed", "exit_code": 0}):
            self.assertEqual(leaf_test_design._probe_once(self.root, record)[0], leaf_test_design.NOT_COLLECTED)
        # The toolchain is not there: said with the programs that are missing.
        with run({"status": "failed", "build": {"status": "unavailable", "missing": ["g++"]}}):
            status, said = leaf_test_design._probe_once(self.root, record)
        self.assertEqual(status, leaf_test_design.TOOLCHAIN_MISSING)
        self.assertIn("(missing: g++)", said)

    def test_the_go_file_of_that_run_imports_by_the_module_s_own_directory(self):
        # A module that is not at the tree's top (the one case a host names build_shells.go for): the import paths
        # are the module's, counted from its directory, and a file outside it names no package.
        for name, text in {"services/api/go.mod": "module example.test/api\n\ngo 1.21\n",
                           "services/api/handlers/list.go": "package handlers\n\nfunc List() int { return 1 }\n",
                           "services/api/top.go": "package api\n\nfunc Top() int { return 1 }\n",
                           "services/api/handlers/only_test.go": "package handlers\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        record = {"language": "go", "shell": {"module": "example.test/api", "path": "services/api"}}
        text = leaf_test_design._probe_text(record, self.root, ["services/api/handlers/list.go", "services/api/top.go",
                                                               "services/api/handlers/only_test.go", "calc/add.go"])
        self.assertIn('import (\n\t"testing"\n\n\t_ "example.test/api/handlers"\n\t_ "example.test/api"\n)\n', text)
        # A directory that holds test files alone has no package another module could import.
        (self.root / "services/api/cases").mkdir()
        (self.root / "services/api/cases/all_test.go").write_text("package cases\n")
        self.assertEqual(leaf_test_design._probe_text(record, self.root, ["services/api/cases/all_test.go"]),
                         leaf_test_design.COMPILED_PROBES["go"])
        # At most so many packages, the first ones.
        many = []
        for number in range(leaf_test_design.MAX_PROBE_PACKAGES + 3):
            (self.root / ("services/api/p%d" % number)).mkdir()
            (self.root / ("services/api/p%d/code.go" % number)).write_text("package p%d\n" % number)
            many.append("services/api/p%d/code.go" % number)
        self.assertEqual(leaf_test_design._probe_text(record, self.root, many).count('\t_ "'), leaf_test_design.MAX_PROBE_PACKAGES)

    def test_the_tool_that_designs_by_hand_asks_a_compiled_leaf_for_files_of_its_language(self):
        seen = {}

        def designed(tree, base, plan, targets, *arguments, **options):
            seen.update(targets=list(targets), compiled=sorted(options.get("compiled") or ()))
            return [], [], [], base
        self.manifest["build_shells"] = {"cpp": SHELL}
        coverage = {"why_missing": {"sum": ["no_check"], "add": ["no_check"], "gen": ["no_check"], "mul": ["knockout_not_assessed"]}}
        with patch.object(leaf_test_design, "_assess", lambda *arguments, **options: {}), \
                patch.object(leaf_test_design, "leaf_coverage", lambda plan, baseline: coverage), \
                patch.object(leaf_test_design, "design_tests", designed):
            report = leaf_test_design.design_leaf_tests(
                self.root, self.manifest, test_template=self.template, state_root=self.state,
                designer_argv=[sys.executable, "-B", "runner.py", "{result_path}"], allow_execution=True)
        # Every leaf of a compiled language that the tree can be built for is handed on with its language's
        # command: such a leaf was asked for pytest files with the owner's one command before.
        self.assertEqual((seen["targets"], seen["compiled"]), (["sum", "add", "gen"], ["add", "mul", "sum", "table"]))
        self.assertEqual(report["status"], "blocked")

    def test_the_scope_trial_is_told_what_the_run_before_the_sessions_found_in_a_candidate_s_tree(self):
        handed = []

        def scope(tests, oracles, beside=(), **more):
            handed.append((sorted(test["path"].rpartition("/")[2] for test in tests), more))
            return {}

        def tried(tree, plan, tests, policy, output, label, deadline, oracles=None, prepared=None):
            oracles.update({test["check"]["name"]: "baseline.json" for test in tests})
            return list(tests), [], []
        # With a file of a compiled language among the accepted ones: whether its language's one-case file built
        # in a tree that holds what a candidate holds, so that the trial need not build it once more to know
        # whether a designed file's own build is the file's.
        self.design(["sum", "gen"], trial=tried, scope=scope, built=True)
        self.assertEqual(handed, [(["test_gen.py", "test_sum.cpp"], {"editions": {"cpp": True}})])
        # A trial of files of the one command alone is called as it always was, also where the design asked a
        # compiled leaf whose file the gate refused.
        del handed[:]
        self.design(["gen"], trial=tried, scope=scope, built=True)
        self.assertEqual(handed, [(["test_gen.py"], {})])
        del handed[:]
        self.wrote({"sum": {"test_sum.cpp": CPP_TEST + "int main() { return 1; }\n"}, "gen": {"test_gen.py": PY_TEST}})
        self.design(["sum", "gen"], trial=tried, scope=scope, built=True)
        self.assertEqual(handed, [(["test_gen.py"], {})])

    def test_a_file_that_a_compiled_leaf_s_session_names_as_a_pytest_file_is_told_its_name(self):
        # The session wrote the file and listed it under a pytest file's name: the workspace holds it, and what is
        # wrong is the name. (It was refused as "the workspace holds no test file of this leaf there".)
        self.wrote({"sum": {"test_sum.py": PY_TEST, "scenario_sum.py": "def scenario_one():\n    return 1\n"}})
        accepted, rejected, failures, _ = self.design(["sum"])
        self.assertEqual((accepted, failures), ([], []))
        by_name = {item["path"].rpartition("/")[2]: item["reasons"] for item in rejected}
        self.assertEqual(by_name["test_sum.py"], ["invalid_or_taken_path", "a test file of this leaf is named test_<name>.cpp, "
                                                  "directly in tests/nanolize_contracts/sum/ (lowercase letters, digits and "
                                                  "underscores in <name>)"])
        self.assertEqual(by_name["scenario_sum.py"][0], "invalid_or_taken_path")
        self.assertIn("scenario_<name>.cpp", by_name["scenario_sum.py"][1])
        # A file of the right name that the workspace does not hold is what it was.
        self.assertEqual(leaf_test_design.NO_CONTENT[0], "no_content")

    def test_a_compiled_leaf_is_given_no_original_test_to_migrate(self):
        # An original test that could not stay as written is a pytest test. The designer of a compiled leaf writes
        # files of another language and reads no word of migration: given such tests, it answered without them,
        # they stayed open, and the leaf was asked again in every round though it had its file.
        old = lambda name: {"test": "tests/test_old.py::" + name, "reason": "It imports a module the job leaves out.", "names": []}
        given = []
        accepted, rejected, failures, _ = self.design(["sum", "gen"], rounds=2, migrate={"sum": [old("test_sum")], "gen": [old("test_gen")]},
                                                      given=given)
        self.assertEqual((sorted(test["capability"] for test in accepted), failures), (["gen", "sum"], []))
        self.assertEqual({item["capability"] for item in rejected}, {"gen"})  # the stand-in's second answer for the Python leaf
        asked = [entry["payload"] for entry in self.told() if "leaf" in entry["payload"]]
        by_leaf = {payload["leaf"]["id"]: payload for payload in asked}
        self.assertNotIn("migration", by_leaf["sum"])
        self.assertEqual([item["test"] for item in by_leaf["gen"]["migration"]], ["tests/test_old.py::test_gen"])
        # One session for the compiled leaf: it lacks nothing once its file is accepted. (The Python leaf, whose
        # stand-in designer says nothing of its original test, is asked again for it, as it always was.)
        self.assertEqual([payload["leaf"]["id"] for payload in asked].count("sum"), 1)
        self.assertEqual(given, ["tests/test_old.py::test_gen"])

    def test_the_command_in_a_workspace_keeps_what_the_toolchain_reads_and_not_where_a_build_writes(self):
        # The check's environment names Go's module cache, which a build reads, and a build cache and a temporary
        # directory of the job's, which a session cannot write: the script sets the first and unsets the others,
        # whoever set them, so that the toolkit builds below the draft's own directory.
        record = leaf_test_design.compiled_designs(self.plan(), self.root)["add"]
        record = {**record, "test": {**record["test"], "env": {**record["test"]["env"], "GOCACHE": "/job/cache/go",
                                                               "TMPDIR": "/job/tmp", "GOPROXY": "off"}}}
        script = leaf_test_design._draft_script(record)
        start = next(line for line in script.splitlines() if line.startswith("exec env "))
        self.assertTrue(start.startswith("exec env -u TMPDIR -u GOCACHE -u GOTMPDIR GOFLAGS=-mod=mod "), start)
        self.assertIn("'GOMODCACHE=/cache/go mod' GOPROXY=off ", start)
        self.assertNotIn("/job/", start)
        # Every language of the toolkit has its list, and no list holds what a toolchain reads.
        self.assertEqual(set(leaf_test_design.BUILD_WRITES), set(leaf_test_design.COMPILED_PROBES))
        for names in leaf_test_design.BUILD_WRITES.values():
            self.assertFalse({"PATH", "GOPATH", "GOMODCACHE", "GOROOT", "CARGO_HOME", "RUSTUP_HOME", "CC", "CXX"} & set(names))

    def test_the_command_in_a_workspace_starts_the_verifier_s_own_command_with_the_leaf_s_environment(self):
        self.design(["add"], template=None)
        script = self.sessions()["add"]["script"]
        start = compiled.runnable([compiled.MARKER, "run"])
        self.assertEqual(start[:2], [sys.executable, "-I"])
        self.assertTrue(Path(start[2]).is_file())
        self.assertIn(" ".join(start[:3]), script)
        # The environment of the language's own check, quoted for a shell; the leaf's language and shell.
        self.assertIn("exec env -u TMPDIR -u GOCACHE -u GOTMPDIR GOFLAGS=-mod=mod 'GOMODCACHE=/cache/go mod' ", script)
        self.assertIn(""" --language go --kind "$kind" --shell '{"module": "example.test/calc", "path": "."}'""", script)
        self.assertIn(' --report ".nanolize/report-$kind" "$@" -- "$file"', script)
        # The words it starts are the command's own: its parser takes them.
        ran = subprocess.run(["sh", "-n", "-c", script], capture_output=True, text=True)
        self.assertEqual((ran.returncode, ran.stderr), (0, ""))


class GraphTests(Fixture):
    """In a graph-contract manifest: what is said of names and what is kept as pinned is for the files of the one command."""

    def graph(self):
        # Each of the two leaves has a Python program in the contract: gen's own file, and the script beside sum's C.
        capabilities = [{**node, **({"interface": ["Public callable gen.make", "Program gen.py: it takes no argument"]}
                                    if node["id"] == "gen" else
                                    {"interface": ["The function sum of lib/sum.h adds two integers.",
                                                   "Program lib/table_gen.py: it takes no argument"]} if node["id"] == "sum"
                                    else {"surface": "internal"})} for node in self.raw["capabilities"]]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": capabilities})["manifest"]

    def test_a_compiled_leaf_s_session_is_given_no_list_of_module_names(self):
        self.graph()
        accepted, rejected, failures, _ = self.design(["sum", "gen"])
        self.assertEqual((sorted(test["capability"] for test in accepted), failures), (["gen", "sum"], []))
        told = self.sessions()
        self.assertIn("leaf_external_names", told["gen"]["payload"])
        self.assertEqual(told["gen"]["payload"]["leaf_programs"], ["gen.py"])
        self.assertTrue(told["gen"]["held"][leaf_test_design.EXTERNAL_NAMES_FILE])
        # The leaf of C sources has a Python program in the contract too, which a pytest file would run: its
        # designer writes none, and is not told of it.
        for key in ("leaf_external_names", "external_names", "external_names_file", "leaf_programs"):
            self.assertNotIn(key, told["sum"]["payload"])
        self.assertFalse(told["sum"]["held"][leaf_test_design.EXTERNAL_NAMES_FILE])

    def test_the_reviewer_of_a_compiled_leaf_s_files_is_given_no_list_of_module_names_either(self):
        self.graph()
        accepted, rejected, failures, _ = self.design(["sum", "gen"], reviewer=True, gpu=False)
        self.assertEqual((sorted(test["capability"] for test in accepted), rejected, failures), (["gen", "sum"], [], []))
        reviews = {entry["payload"]["tests"][0]["path"].rpartition("/")[2]: entry for entry in self.told()
                   if "leaf" not in entry["payload"]}
        # The pytest file's reviewer has the contract's names, as before; the C++ file's has none, and is not told
        # that a name off a list is not public.
        self.assertEqual((reviews["test_gen.py"]["payload"]["external_names_file"],
                          reviews["test_gen.py"]["held"][leaf_test_design.EXTERNAL_NAMES_FILE]),
                         (leaf_test_design.EXTERNAL_NAMES_FILE, True))
        self.assertNotIn("external_names_file", reviews["test_sum.cpp"]["payload"])
        self.assertFalse(reviews["test_sum.cpp"]["held"][leaf_test_design.EXTERNAL_NAMES_FILE])
        self.assertNotIn(prompts.text("test_reviewer.external_contract"), "\n".join(reviews["test_sum.cpp"]["prompt"]))
        self.assertIn(prompts.text("test_reviewer.external_contract"), "\n".join(reviews["test_gen.py"]["prompt"]))

    def test_a_file_of_a_compiled_leaf_that_only_survived_its_knockout_is_never_kept_as_pinned(self):
        self.graph()

        def surviving(tree, plan, tests, policy, output, label, deadline, oracles=None, prepared=None):
            failed = [leaf_test_design._rejection(label, test, ["no_behavioral_knockout_failure"]) for test in tests]
            return [], failed, list(tests)
        accepted, rejected, failures, _ = self.design(["sum", "gen"], trial=surviving, reviewer=True)
        # The pytest file passed the gate of the contract's names and is kept as a pinned check; the C++ file,
        # which no such gate read, is a refusal.
        self.assertEqual([(test["path"].rpartition("/")[2], test.get("pinned")) for test in accepted], [("test_gen.py", True)])
        self.assertEqual([(item["path"].rpartition("/")[2], item["reasons"][0]) for item in rejected],
                         [("test_sum.cpp", "no_behavioral_knockout_failure")])


class JobRuleTests(Fixture):
    """What a job asks of its plan before and while it designs: its targets, what its Submit refuses, its notes."""

    def config(self, **policy):
        return {"check_validation": validate_policy({**POLICY, **policy}), "runner_argv": ["codex", "exec"]}

    def baseline(self, missing=(), unassessed=(), valid=()):
        finding = [{"code": "selected_leaf_knockout_not_assessable", "capabilities": list(unassessed), "detail": "."}]
        return {"leaf_coverage": {"missing": list(missing), "why_missing": {leaf: ["no_check"] for leaf in missing},
                                  "valid": sorted({*valid, *unassessed}), "warnings": finding if unassessed else []}}

    def test_a_compiled_leaf_whose_tests_have_no_knockout_evidence_is_a_target(self):
        job, plan = self.root.parent / "job", self.plan()
        job.mkdir()
        targets = execution.design_targets(self.config(), job, plan, self.baseline(["gen"], ["add", "mul", "sum", "gen"]))
        # The leaves the baseline leaves without a valid test, and the leaves of a compiled language whose tests
        # are valid only without dynamic evidence. A Python leaf in that state is none, as before.
        self.assertEqual((targets["missing"], targets["unassessed"]), (["add", "gen", "mul", "sum"], ["add", "mul", "sum"]))
        # Without a build shell for the C sources the C leaf is what it was.
        plain = execution.design_targets(self.config(), job, self.plan(shell=None), self.baseline(["gen"], ["add", "sum"]))
        self.assertEqual((plain["missing"], plain["unassessed"]), (["add", "gen"], ["add"]))
        # Once: a leaf an earlier call gave a designer is not asked again for this.
        (job / "designed-tests.json").write_text(json.dumps({"schema_version": 1, "leaves": ["add"], "accepted": [],
                                                             "rejected": [], "runner_failures": []}))
        again = execution.design_targets(self.config(), job, plan, self.baseline(["gen"], ["add", "mul"]))
        self.assertEqual((again["missing"], again["unassessed"]), (["gen", "mul"], ["mul"]))
        # With scenarios "all" such a leaf is asked for tests and scenario files, not for scenario files alone.
        both = execution.design_targets(self.config(scenarios="all"), job, plan, self.baseline([], ["mul"], valid=["gen"]))
        self.assertEqual((both["missing"], both["covered"]), (["mul"], ["gen"]))
        (job / "designed-tests.json").unlink()
        # Nor a leaf its owner exempted from having a test: nobody is asked one of it.
        exempting = self.config(coverage_exemptions=[{"capability": "mul", "reason": "Generated code."}])
        self.assertEqual(execution.design_targets(exempting, job, plan, self.baseline([], ["add", "mul"]))["unassessed"], ["add"])
        # A leaf that is among the leaves without a valid test is there once.
        once = execution.design_targets(self.config(), job, plan, self.baseline(["mul"], ["mul", "sum"]))
        self.assertEqual((once["missing"], once["unassessed"]), (["mul", "sum"], ["sum"]))
        # Not a leaf a design since that baseline committed a test for: only the next capture says what came of it.
        (job / execution.PENDING_DESIGNS).write_text(json.dumps({"schema_version": 1, "designs": [
            {"accepted": [{"capability": "sum", "path": "tests/nanolize_contracts/sum/test_sum.cpp"}]}]}))
        waiting = execution.design_targets(self.config(), job, plan, self.baseline([], ["mul", "sum"]))
        self.assertEqual((waiting["missing"], waiting["unassessed"], waiting["pending"]), (["mul"], ["mul"], {"sum"}))
        (job / execution.PENDING_DESIGNS).unlink()
        # Not a leaf that is kept whole as the original's: no author writes it, so no rewrite of it needs the evidence.
        kept = self.plan(carry=["calc/mul.go"])
        whole = execution.design_targets(self.config(), job, kept, self.baseline([], ["mul", "sum"]))
        self.assertEqual((whole["missing"], whole["unassessed"]), (["sum"], ["sum"]))
        # Nor one the manifest carries for want of a test.
        carried = self.plan(carry=["calc/mul.go"], carried_capabilities=[{"capability": "mul", "reason": "not_importable"}])
        self.assertEqual(execution.design_targets(self.config(), job, carried, self.baseline([], ["mul", "sum"]))["unassessed"], ["sum"])

    def test_a_compiled_leaf_that_is_valid_by_the_withheld_product_alone_is_a_target_too(self):
        # A check of the leaf fails once what a preparation built from its files is withheld: that shows that it
        # needs the built product, not that it would notice a wrong result. No knockout of the leaf's code made its
        # tests valid, so a test of its own language is designed for it as for a leaf with no evidence at all.
        job, plan = self.root.parent / "job", self.plan()
        job.mkdir()
        baseline = {"leaf_coverage": {"missing": [], "why_missing": {}, "valid": ["add", "gen", "mul", "sum"], "warnings": [
            {"code": "selected_leaf_knockout_not_assessable", "capabilities": ["add"], "detail": "."},
            {"code": "selected_leaf_validated_by_withheld_product", "capabilities": ["gen", "sum"], "detail": "."}]}}
        targets = execution.design_targets(self.config(), job, plan, baseline)
        self.assertEqual((targets["missing"], targets["unassessed"]), (["add", "sum"], ["add", "sum"]))  # not the Python leaf
        self.assertEqual(set(execution.UNEVIDENCED_FINDINGS), {"selected_leaf_knockout_not_assessable",
                                                               "selected_leaf_validated_by_withheld_product"})

    def test_what_is_asked_of_the_plan_is_asked_with_the_tree_where_the_caller_has_it(self):
        # The plan lists a go.mod at the project's top, and the file names no module (as a Cargo.toml that is a
        # workspace without a package names no crate): read from the plan alone the Go leaves are leaves a job
        # designs for, and the tree gives their language no build shell, so no designer is ever asked for one.
        import shutil
        job, plan = self.root.parent / "job", self.plan()
        job.mkdir()
        (self.root / "go.mod").write_text("// no module here\n")
        self.assertEqual(sorted(leaf_test_design.compiled_served(plan)), ["add", "mul", "sum", "table"])
        self.assertEqual(sorted(leaf_test_design.compiled_served(plan, self.root)), ["sum", "table"])
        # Whoever has the tree gives it, and then says what the design step says.
        self.assertEqual(execution._apart(plan), frozenset({"add", "mul", "sum", "table"}))
        self.assertEqual(execution._apart(plan, None, self.root), frozenset({"sum", "table"}))
        policy = {"test_template": self.template}
        self.assertEqual(execution._asked_by_design(plan, None, self.root), frozenset({"sum", "table"}))
        self.assertEqual(execution._asked_by_design(plan, policy, self.root), frozenset({"add", "mul", "sum", "table", "gen"}))
        baseline = self.baseline(["gen"], ["add", "mul", "sum"])
        self.assertEqual(execution.design_targets(self.config(), job, plan, baseline)["unassessed"], ["add", "mul", "sum"])
        self.assertEqual(execution.design_targets(self.config(), job, plan, baseline, self.root)["unassessed"], ["sum"])
        # What a controller is told is left to design for: the job's original worktree is read where there is one.
        self.assertEqual(freeze.undesigned(self.config(), job, plan, baseline)[0], ["add", "gen", "mul", "sum"])
        shutil.copytree(self.root, job / freeze.ORIGINAL, ignore=shutil.ignore_patterns(".git"))
        self.assertEqual(freeze.undesigned(self.config(), job, plan, baseline)[0], ["gen", "sum"])
        # The note of what no design writes for is about those leaves again, beside the note that says what they lack.
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": [
            node for node in self.raw["capabilities"] if node["id"] in ("app", "add", "mul")], "checks": [self.raw["checks"][1]]})["manifest"]
        go = self.plan(shell=None)
        self.assertEqual(execution_readiness._undesigned(go, None), [])
        note, = execution_readiness._undesigned(go, None, self.root)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["add", "mul"]))
        # It says which of them a build shell would change that for: "no test is designed" is no word on their language.
        self.assertIn("Of these capabilities, add, mul are of C, C++, Rust or Go source: a job designs test files of that "
                      "language for such a capability once it has a build shell for it", note["detail"])
        self.assertEqual(execution_readiness._unshelled(go, self.root)[0]["capabilities"], ["add", "mul"])
        # And a Submit is not refused for a runner that no designer of these leaves would be started with.
        other = {**self.config(), "runner_argv": ["claude", "-p"]}
        capabilities = [{**node, **({} if node["id"] == "app" else {"interface": ["Does what " + node["id"] + " does."]})}
                        for node in self.raw["capabilities"] if node["id"] in ("app", "add", "mul")]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": capabilities,
                                                          "checks": [self.raw["checks"][1]]})["manifest"]
        graph, checked = self.plan(shell=None), self.config()["check_validation"]
        self.assertIn("the test designers have no runner", execution._unconfigured_leaf_steps(other, graph, checked))
        self.assertIsNone(execution._unconfigured_leaf_steps(other, graph, checked, self.root))
        self.assertIn("the test designers have no runner", " ".join(execution.submission_refusals(other, graph)))
        self.assertNotIn("the test designers have no runner", " ".join(execution.submission_refusals(other, graph, self.root)))

    def test_a_submit_is_refused_for_the_designers_runner_only_where_a_designer_of_a_compiled_leaf_would_start(self):
        # A Go module on a manifest with an external contract, and no runner for the designers. Before a job
        # designed for Go, its Submit was accepted (nothing is designed for such source). It is refused now where a
        # designer of Go files would really be started: the tree gives the module, and go is there for this job.
        other = {**self.config(), "runner_argv": ["claude", "-p"]}
        capabilities = [{**node, **({} if node["id"] == "app" else {"interface": ["Does what " + node["id"] + " does."]})}
                        for node in self.raw["capabilities"] if node["id"] in ("app", "add", "mul")]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": capabilities,
                                                          "checks": [self.raw["checks"][1]]})["manifest"]
        plan, policy = self.plan(shell=None), self.config()["check_validation"]
        refusal, = execution.submission_refusals(other, plan, self.root)
        self.assertIn("the test designers have no runner", refusal)
        # The sentence names the language, the capabilities and what to configure.
        self.assertIn("give check_validation runner_argv (the command of those sessions)", refusal)
        self.assertIn("The designers are needed for the selection's 2 capabilities of Go source (add, mul): the job has a "
                      "build shell for that language and its toolchain is on this job's PATH", refusal)
        self.assertEqual(execution_readiness._undesigned(plan, policy, self.root), [])
        # Where go is not there, no designer could start: the Submit is accepted, as it was before a job designed
        # for Go, and the note says that nothing is designed for these capabilities, and what would change that.
        self.tools = {"go": ["go"]}
        self.assertEqual(execution.submission_refusals(other, plan, self.root), [])
        self.assertIsNone(execution._unconfigured_leaf_steps(other, plan, policy, self.root))
        note, = execution_readiness._undesigned(plan, policy, self.root)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["add", "mul"]))
        self.assertIn("For add, mul the job has a build shell, and the programs that build their language are not there "
                      "for this job (missing: go)", note["detail"])
        self.assertEqual(execution._asked_by_design(plan, policy, self.root), frozenset())
        # So where the tree gives the language no build shell (a go.mod without a module, a Cargo.toml that is a
        # workspace without a package), whatever is on the PATH.
        self.tools = {}
        (self.root / "go.mod").write_text("// no module here\n")
        self.assertEqual(execution.submission_refusals(other, plan, self.root), [])
        # Asked of the plan alone, where nobody has the tree, the answer is the plan's, as before.
        self.assertIn("the test designers have no runner", " ".join(execution.submission_refusals(other, plan)))

    def test_a_leaf_whose_toolchain_is_not_there_is_no_target_for_want_of_knockout_evidence(self):
        # The plan and the tree give Go a build shell, and go is not there for this job: no designer of Go files
        # could build one. Such a leaf is no target, and is not offered to a controller as a leaf to design for.
        import shutil
        job, plan = self.root.parent / "job", self.plan()
        job.mkdir()
        shutil.copytree(self.root, job / freeze.ORIGINAL, ignore=shutil.ignore_patterns(".git"))
        baseline = self.baseline(["gen"], ["add", "mul", "sum"])
        self.assertEqual(execution.design_targets(self.config(), job, plan, baseline, self.root)["unassessed"], ["add", "mul", "sum"])
        self.assertEqual(freeze.undesigned(self.config(), job, plan, baseline)[0], ["add", "gen", "mul", "sum"])
        self.tools = {"go": ["go"]}
        untooled = leaf_test_design.compiled_untooled(plan, self.root)
        self.assertEqual({leaf: (entry["language"], entry["reason"], entry["missing"]) for leaf, entry in untooled.items()},
                         {"add": ("go", "toolchain_not_available", ["go"]), "mul": ("go", "toolchain_not_available", ["go"])})
        self.assertEqual(sorted(leaf_test_design.compiled_started(plan, self.root)), ["sum", "table"])
        self.assertEqual(sorted(leaf_test_design.compiled_started(plan)), ["add", "mul", "sum", "table"])  # the plan alone
        # The records of a design are what they were: a design that is asked for such a leaf still makes the run
        # before its sessions, which says where the checks run that the toolchain is missing.
        self.assertEqual(sorted(leaf_test_design.compiled_designs(plan, self.root)), ["add", "mul", "sum", "table"])
        targets = execution.design_targets(self.config(), job, plan, baseline, self.root)
        self.assertEqual((targets["missing"], targets["unassessed"]), (["gen", "sum"], ["sum"]))
        self.assertEqual(freeze.undesigned(self.config(), job, plan, baseline)[0], ["gen", "sum"])
        # Nor is such a leaf offered for scenario files alone where its tests are valid: nobody could build one.
        every, valid = self.config(scenarios="all"), self.baseline(valid=["add", "mul", "sum"])
        self.assertEqual(freeze.undesigned(every, job, plan, valid)[2], ["sum"])
        self.tools = {}
        self.assertEqual(freeze.undesigned(every, job, plan, valid)[2], ["add", "mul", "sum"])
        self.tools = {"go": ["go"]}
        # What an earlier call of the job found holds for the calls after it: a language whose first file did not
        # build is not a language the job designs for, whatever the plan and the PATH say.
        self.tools = {}
        (job / "designed-tests.json").write_text(json.dumps({
            "schema_version": 1, "leaves": ["add"], "accepted": [], "rejected": [], "runner_failures": [],
            "languages_not_designed": {"go": {"status": "shell_fails_in_edition", "detail": ".", "leaves": ["add"],
                                              "asked_with_the_one_command": []}}}))
        self.assertEqual(execution._fallen_before(job), ({"go": "shell_fails_in_edition"}, {"add": "shell_fails_in_edition"}))
        for tree in (None, self.root):
            again = execution.design_targets(self.config(), job, plan, baseline, tree)
            self.assertEqual((again["missing"], again["unassessed"]), (["gen", "sum"], ["sum"]), tree)
        # What an earlier call's record keeps of the leaves no knockout reaches is read whole only where it says
        # the leaf's language and reason (a later call makes the leaf's entry from it again).
        kept = {"sum": {"language": "cpp", "reason": "knockout_units_missing", "files": ["lib/sum.c"]}}
        (job / "designed-tests.json").write_text(json.dumps({
            "schema_version": 1, "leaves": ["sum"], "accepted": [], "rejected": [], "runner_failures": [],
            "leaves_without_knockout": {**kept, "odd": "not a record", "bare": {"reason": "knockout_units_missing"}}}))
        self.assertEqual((execution._unreached_before(job), execution._fallen_before(job)),
                         (kept, ({}, {"sum": "knockout_units_missing", "bare": "knockout_units_missing"})))

    def test_a_leaf_whose_own_source_no_knockout_reaches_is_asked_for_no_file_of_its_language(self):
        # The build shell compiles one file that is no leaf's, and not lib/sum.c: the leaf `sum` owns source that
        # no knockout reaches. A file designed for it could never be shown to enter it (its designer would be told
        # that the knockout is skipped, and the capture gives the file's check an error pair), so none is.
        (self.root / "lib/extra.c").write_text("int extra(void) { return 1; }\n")
        job, plan = self.root.parent / "job", self.plan(shell={**SHELL, "sources": ["lib/extra.c"]})
        job.mkdir()
        unreached = leaf_test_design.compiled_unreached(plan, self.root)
        self.assertEqual(sorted(unreached), ["sum"])
        self.assertEqual((unreached["sum"]["language"], unreached["sum"]["reason"], unreached["sum"]["files"]),
                         ("cpp", "knockout_units_missing", ["lib/sum.c"]))
        self.assertIn("it owns source of cpp (lib/sum.c), and the job's build shell builds none of those files by itself",
                      unreached["sum"]["detail"])
        # The leaf has a build shell, and is not asked with it; the leaf of a header alone has nothing a knockout
        # could change and is asked as before.
        self.assertEqual(sorted(leaf_test_design.compiled_served(plan, self.root)), ["add", "mul", "sum", "table"])
        self.assertEqual(sorted(leaf_test_design.compiled_asked(plan, self.root)), ["add", "mul", "table"])
        self.assertEqual(sorted(leaf_test_design.compiled_designs(plan, self.root)), ["add", "mul", "table"])
        self.assertEqual(sorted(leaf_test_design.compiled_asked(plan)), ["add", "mul", "sum", "table"])  # the plan alone
        self.assertEqual(leaf_test_design.compiled_unreached(self.plan(), self.root), {})
        self.assertEqual(execution._apart(plan, None, self.root), frozenset({"add", "mul", "table"}))
        targets = execution.design_targets(self.config(), job, plan, self.baseline(["gen"], ["add", "sum"]), self.root)
        self.assertEqual((targets["missing"], targets["unassessed"]), (["add", "gen"], ["add"]))
        # A toolkit that cannot say a leaf's units: the same, with the toolkit's word.
        with patch.object(compiled.toolkit("go"), "units", side_effect=ValueError("the module cannot be read")):
            failing = leaf_test_design.compiled_unreached(self.plan(), self.root)
        self.assertEqual({leaf: entry["reason"] for leaf, entry in failing.items()},
                         {"add": "knockout_units_unavailable", "mul": "knockout_units_unavailable"})
        self.assertIn("ValueError: the module cannot be read", failing["add"]["detail"])
        # A call that names such a leaf says why it gives it no designer, in the reason's own word.
        found = execution._untargeted({"sum", "table", "gen"}, {"valid": ["sum", "table", "gen"]}, POLICY, set(), True,
                                      unbuilt={"sum": "knockout_units_missing", "table": "no_build_shell"})
        self.assertEqual(found, {"knockout_units_missing": ["sum"], "no_build_shell": ["table"], "has_valid_test": ["gen"]})
        self.assertEqual(execution._untargeted({"sum"}, {"valid": ["sum"]}, POLICY, set(), True, unbuilt=["sum"]),
                         {"no_build_shell": ["sum"]})
        # The audit of a job says it before Submit, beside its other notes.
        note, = execution_readiness._unreached(plan, self.root)
        self.assertEqual((note["code"], note["capabilities"], note["languages"]), ("knockout_units_missing", ["sum"], ["cpp"]))
        self.assertIn("sum: it owns source of cpp (lib/sum.c)", note["detail"])
        self.assertEqual(execution_readiness._unreached(self.plan(), self.root), [])
        self.assertEqual(execution_readiness._unreached(plan), [])  # without the tree nothing is known
        audit = execution_readiness.audit_execution_readiness(self.root, plan, policy=self.config()["check_validation"])
        self.assertIn("knockout_units_missing", [item["code"] for item in audit["notes"]])
        # A leaf that is kept whole as the original's is no author's work: it is not named.
        self.assertEqual(execution_readiness._unreached(
            self.plan(shell={**SHELL, "sources": ["lib/extra.c"]}, carry=["lib/sum.c", "lib/sum.h", "lib/table_gen.py"]), self.root), [])
        # And a trial before Submit says it of the language's leaves that are not designed for.
        design = leaf_test_design.trial_probes(plan, self.root)
        self.assertEqual(sorted(design["compiled"]["unreached"]), ["sum"])
        self.assertEqual(design["compiled"]["languages"], {"cpp": ["table"], "go": ["add", "mul"]})
        answer = leaf_test_design.trial_answer(design)["compiled"]
        entry, = [item for item in answer if item.get("reason") == "knockout_units_missing"]
        self.assertEqual((entry["language"], entry["leaves"], entry["designed"]), ("cpp", ["sum"], False))
        self.assertEqual(entry["remedy"], unreached["sum"]["detail"])

    def test_the_tool_that_starts_a_review_tells_of_each_note_of_the_audit_that_names_no_check(self):
        # The audit of a job has three notes of the selection itself, and the receipt of a review holds them
        # (check_notes). The description of the tool that returns the receipt spoke of two and named two: a host
        # that met the note of leaves no knockout reaches had been told of none such. The notes are read here as
        # the receipt reads them. (What the description says of the third note, design_not_available, is held to
        # the receipt of a selection that has it in tests/test_vitest_design.py.)
        import re

        from nanolize import mcp_server
        (self.root / "lib/extra.c").write_text("int extra(void) { return 1; }\n")
        notes = [*execution_readiness.check_notes(self.root, self.plan(shell={**SHELL, "sources": ["lib/extra.c"]})),
                 *execution_readiness.check_notes(self.root, self.plan(shell=None))]
        codes = {note["code"] for note in notes}
        self.assertLessEqual({"knockout_units_missing", "build_shell_missing"}, codes)
        self.assertLessEqual(codes, {"knockout_units_missing", "build_shell_missing", "design_not_available"})
        self.assertFalse([note["code"] for note in notes if "check" in note])
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        passage = described[described.index("check_notes also holds"):]
        passage = passage[:passage.index("Where the review's checks go to a compute")]
        self.assertIn("three notes that name no check", passage)
        self.assertEqual(sorted(re.findall(r"\b([a-z]+(?:_[a-z]+)+) \(", passage)),
                         ["build_shell_missing", "design_not_available", "knockout_units_missing"])

    def test_a_plan_without_a_compiled_leaf_has_the_targets_it_always_had(self):
        (self.root / "go.mod").unlink()
        job, plan = self.root.parent / "job", self.plan(shell=None)
        job.mkdir()
        targets = execution.design_targets(self.config(), job, plan, self.baseline(["gen"], ["add", "sum"]))
        self.assertEqual((targets["missing"], targets["unassessed"]), (["gen"], []))

    def test_the_design_asks_the_compiled_leaves_with_the_one_command_and_without_it(self):
        plan = self.plan()
        self.assertEqual(execution._asked_by_design(plan, None), frozenset({"add", "mul", "sum", "table"}))
        self.assertIsNone(execution._test_template(plan, None))
        # With a command for pytest files: the Python leaf beside them, and no compiled leaf through it.
        policy = {"test_template": self.template}
        self.assertEqual(execution._asked_by_design(plan, policy), frozenset({"add", "mul", "sum", "table", "gen"}))
        # Without a build shell and a module file the selection is read as before: a pytest command asks every leaf.
        (self.root / "go.mod").unlink()
        plain = self.plan(shell=None)
        self.assertEqual(execution._asked_by_design(plain, None), frozenset())
        self.assertEqual(execution._asked_by_design(plain, policy), frozenset({"add", "mul", "sum", "table", "gen"}))

    def graph_plan(self, drop=()):
        capabilities = [{**node, **({} if node["id"] == "app" else {"interface": ["Does what " + node["id"] + " does."]})}
                        for node in self.raw["capabilities"] if node["id"] not in drop]
        checks = [check for check in self.raw["checks"] if not set(check["capabilities"]) & set(drop)]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": capabilities, "checks": checks})["manifest"]
        return self.plan()

    def test_a_submit_is_refused_for_a_missing_runner_and_not_for_a_pytest_command_no_leaf_needs(self):
        other = {**self.config(), "runner_argv": ["claude", "-p"]}
        # Compiled leaves and a Python leaf, no pytest check: the Python leaf needs the command, as it always did.
        plan = self.graph_plan()
        policy = self.config()["check_validation"]
        self.assertIn("nothing says how to run one designed test file", execution._unconfigured_leaf_steps(self.config(), plan, policy))
        # Compiled leaves alone (one of them holds a Python script): no command for a pytest file is missing,
        self.assertIsNone(execution._unconfigured_leaf_steps(self.config(), self.graph_plan(drop=["gen"]), policy))
        # but the designers need their runner like any designer.
        self.assertIn("the test designers have no runner", execution._unconfigured_leaf_steps(other, self.graph_plan(drop=["gen"]), policy))
        # Before there was a build shell for it, the same selection was held to a pytest command for the script.
        (self.root / "go.mod").unlink()
        self.assertIn("nothing says how to run one designed test file",
                      execution._unconfigured_leaf_steps(self.config(), self.plan(shell=None), policy))

    @staticmethod
    def owned(plan, leaf):
        """The files ``leaf`` owns in ``plan``."""
        return next(node["files"] for node in plan["capabilities"] if node["id"] == leaf)

    def selected(self, excluded=(), shell=SHELL):
        """The plan of the fixture's graph-contract manifest (graph_plan) for a selection that leaves ``excluded`` out."""
        plan = plan_capabilities(self.root, self.manifest, excluded=list(excluded))
        if shell is not None:
            plan["manifest"]["build_shells"] = {"cpp": shell}
        return plan

    def test_a_pytest_command_is_asked_for_the_selected_leaves_that_are_python_s_and_for_no_other(self):
        # One review of a selection of C++ leaves, each with its build shell, refused the Submit for a pytest
        # command. What is asked is asked of the selected leaves, each by its own language, never of the files.
        other = {**self.config(), "runner_argv": ["claude", "-p"]}
        policy = self.config()["check_validation"]
        self.graph_plan()
        # C and Go leaves in a repository that also holds Python: a capability the selection leaves out (gen) and
        # a script inside a C leaf (sum). No pytest check is retained, and none is asked for.
        plan = self.selected(["gen"])
        self.assertEqual(leaf_languages(plan), {"add": "go", "mul": "go", "sum": "cpp", "table": "cpp"})
        for tree in (None, self.root):
            self.assertEqual(execution.submission_refusals(self.config(), plan, tree), [])
        self.assertEqual(execution._pytest_asked(plan), ({}, {"add", "mul", "sum", "table"}))
        # The trial before Submit of that selection asks what a job will do for these leaves: each language's file
        # with one case is built, and no test runner's question arises. A trial that got no node for that run
        # knows nothing of it and says so, with nothing to do before Submit: the job's design step builds the
        # same file (one trial of such a selection said this, truly: its batch never left the queue).
        design = leaf_test_design.trial_probes(plan, self.root)
        self.assertEqual((design["runner"], design["command"], design["compiled"]),
                         (None, None, {"languages": {"cpp": ["sum", "table"], "go": ["add", "mul"]}, "without_shell": {}}))
        passed = [{"name": probe["check"]["name"], "status": "passed", "exit_code": 0, "cases": {"executed": 1}}
                  for probe in design["probes"]]
        self.assertEqual([(entry["language"], entry["leaves"], entry["designed"])
                          for entry in leaf_test_design.trial_answer(design, passed)["compiled"]],
                         [("cpp", ["sum", "table"], True), ("go", ["add", "mul"], True)])
        nowhere = leaf_test_design.trial_answer(design, None, {"reason": "no_node", "message": "busy"})["compiled"]
        self.assertEqual([(entry["designed"], entry["reason"], entry["next_step"]) for entry in nowhere],
                         [(None, "no_node", leaf_test_design.COMPILED_TRIAL_UNKNOWN)] * 2)
        # So where no designer of C files would start (cc is not there for this job): the C leaf with the script
        # is still a C leaf, and no pytest file is designed for it. Before, its script made the Submit ask for a
        # pytest command, and the note of what no design writes was left out for a refusal that is none.
        self.tools = {"cpp": ["cc"]}
        self.assertEqual(execution.submission_refusals(self.config(), plan, self.root), [])
        note, = execution_readiness._undesigned(plan, policy, self.root)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["sum", "table"]))
        self.assertIn("none of its 2 capabilities with source (sum, table) holds source of an ecosystem a job designs "
                      "tests for", note["detail"])
        self.assertIn("For sum, table the job has a build shell, and the programs that build their language are not "
                      "there for this job (missing: cc)", note["detail"])
        # With no toolchain at all nobody is started, so no runner for the designers is missing either.
        self.tools = {"cpp": ["cc"], "go": ["go"]}
        self.assertEqual(execution.submission_refusals(other, plan, self.root), [])
        # The same selection with the Python leaf: its designed tests are pytest files, so the command is
        # missing, and the sentence names the leaf and the file that makes it Python's, and no C leaf.
        self.tools = {}
        refusal, = execution.submission_refusals(self.config(), self.selected(), self.root)
        self.assertTrue(refusal.startswith(
            "The leaf test policy keeps design on, and nothing says how to run one designed test file: the selection "
            "retains no pytest check, so give check_validation test_template, as in " + execution.TEMPLATE_FORM), refusal)
        self.assertIn("The command is for the selection's 1 capability whose designed tests are pytest files, named "
                      "here with its Python source: gen (gen.py). Such a capability holds Python source, is no leaf "
                      "of C, C++, Rust or Go source and is given no test runner's command by a retained check; a leaf "
                      "with Python source is of another language only where less than a tenth of what nanolize reads "
                      "as source among the files it alone owns is Python and the rest is TypeScript or JavaScript, or "
                      "C, C++, Rust or Go that the manifest names a build shell for (build_shells). The selection's "
                      "leaves of C, C++, Rust "
                      "or Go source that the job designs files of their own language for need no such command; any "
                      "other leaf of such source that holds no TypeScript or JavaScript source is asked for pytest "
                      "files once the job has that command", refusal)
        self.assertNotIn("sum", refusal)
        self.assertEqual(execution._pytest_asked(self.selected())[0], {"gen": ["gen.py"]})
        # The refusal ended "The selection's capabilities of C, C++, Rust or Go source are asked for files of their
        # own language and need no such command". That is so of the leaves a designer of their language is
        # started for (here all four, each with its build shell). A C leaf of a manifest that names no build
        # shell is a leaf of such source too, and no file of its language is designed for it: with the pytest
        # command the refusal asks for, the design asks it for pytest files.
        self.assertEqual(execution._apart(self.selected(), policy, self.root), frozenset({"add", "mul", "sum", "table"}))
        bare = self.selected(shell=None)
        command = self.config(test_template={"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                      "--junitxml={junit_path}"]})["check_validation"]
        self.assertEqual(leaf_languages(bare)["table"], "cpp")
        self.assertIn("table", execution._pytest_asked(bare)[1])
        self.assertEqual((leaf_test_design.kind_of(self.owned(bare, "table")),
                          leaf_test_design.asked(self.owned(bare, "table"), ecosystems.PYTHON)), (None, True))
        self.assertEqual(["table" in found for found in (
            execution._apart(bare, command, self.root), execution._asked_by_design(bare, command, self.root),
            execution._asked_by_design(bare, policy, self.root))], [False, True, False])
        # A leaf that is Python's by its own source although most of its files are something else: source of no
        # language of the table (as the CUDA files of one project's back end were), and one script. The command
        # is asked for it, by name, so that its owner sees which capability and which file it is about.
        for name, text in {"kern/a.bash": "echo 1\n" * 40, "kern/b.bash": "echo 2\n" * 40, "kern/make.py": "print(2)\n",
                           "web/view.ts": "export function view(): number { return 1; }\n",
                           "cuda/op.cu": "int op(int a) { return a; }\n" * 60, "cuda/op.cuh": "int op(int a);\n" * 20,
                           "cuda/generate.py": "print(3)\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "tables"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.raw = {**self.raw, "capabilities": [*self.raw["capabilities"], {
            "id": "kern", "label": "Kern", "parent": "app", "paths": ["kern/a.bash", "kern/b.bash", "kern/make.py"]}, {
            "id": "cuda", "label": "Cuda", "parent": "app", "paths": ["cuda/op.cu", "cuda/op.cuh", "cuda/generate.py"]}, {
            "id": "view", "label": "View", "parent": "app", "paths": ["web/view.ts"]}]}
        self.graph_plan()
        tables = self.selected(["gen"])
        self.assertEqual(leaf_languages(tables)["kern"], "python")
        refusal, = execution.submission_refusals(self.config(), tables, self.root)
        self.assertIn("named here with its Python source: kern (kern/make.py).", refusal)
        # A back end of CUDA files with a generator script is a C++ leaf (the table reads .cu and .cuh as C++):
        # no pytest command is asked for it. Before, the script was all of its source that the table knew, the
        # leaf was Python's, and one project's review refused the Submit for it.
        device = self.selected(["gen", "kern"])
        self.assertEqual((leaf_languages(device)["cuda"], execution._pytest_asked(device)[0]), ("cpp", {}))
        for tree in (None, self.root):
            self.assertEqual(execution.submission_refusals(self.config(), device, tree), [])
        # This build shell lists its sources and compiles none of the leaf's: no knockout reaches them, so no
        # designer is asked for the leaf, and a call that names it says that, which is what is true of it.
        unreached = leaf_test_design.compiled_unreached(device, self.root)
        self.assertEqual({leaf: (entry["reason"], entry["files"]) for leaf, entry in unreached.items()},
                         {"cuda": ("knockout_units_missing", ["cuda/op.cu"])})
        self.assertNotIn("cuda", leaf_test_design.compiled_started(device, self.root))
        self.assertEqual([(note["code"], note["capabilities"]) for note in execution_readiness._unreached(device, self.root)],
                         [("knockout_units_missing", ["cuda"])])
        # Beside a leaf of TypeScript source that nothing gives a runner's command, with cc not there: nothing is
        # designed for any of these, the Submit is not refused (no selected capability is asked for pytest files),
        # and the note that says so stands: the scripts inside the C leaves do not make it a refusal's business.
        self.tools = {"cpp": ["cc"]}
        self.assertEqual(execution.submission_refusals(self.config(), device, self.root), [])
        note, = execution_readiness._undesigned(device, policy, self.root)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["cuda", "sum", "table", "view"]))
        self.tools = {}
        # A selection without a leaf of a compiled language is told what it always was, and no more.
        (self.root / "go.mod").unlink()
        self.raw = {**self.raw, "capabilities": [node for node in self.raw["capabilities"] if node["id"] in ("app", "gen")],
                    "checks": self.raw["checks"][:1]}
        self.graph_plan()
        refusal, = execution.submission_refusals(self.config(), self.selected(shell=None), self.root)
        self.assertTrue(refusal.endswith("or turn the design off with check_validation design false"), refusal)

    def test_a_pytest_command_is_asked_for_a_leaf_of_modules_with_a_script_and_says_what_such_a_leaf_is(self):
        # Beside leaves of a compiled language the refusal for a missing pytest command names the capabilities the
        # command is for and says what makes each one such a capability. It said that such a capability "is
        # Python's by the source it alone owns: a tenth or more of what nanolize reads as source there is Python,
        # or the manifest names no build shell (build_shells) for the language of the rest". A leaf of TypeScript
        # modules with a script under a tenth of its source, for which no retained check starts a test runner, is
        # neither: it is a leaf of modules, and the command is asked for it all the same.
        for name, text in {"web/view.ts": "export function view(): number { return 1; }\n" * 60,
                           "web/gen.py": "print(3)\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        commit = ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "modules"]
        for argv in (["add", "."], commit):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.raw = {**self.raw, "capabilities": [*self.raw["capabilities"], {
            "id": "view", "label": "View", "parent": "app", "paths": ["web/view.ts", "web/gen.py"]}]}
        self.graph_plan()
        plan = self.selected(["gen"])
        self.assertEqual(leaf_languages(plan)["view"], "node")
        self.assertEqual(execution._pytest_asked(plan), ({"view": ["web/gen.py"]}, {"add", "mul", "sum", "table"}))
        refusal, = execution.submission_refusals(self.config(), plan, self.root)
        self.assertIn("named here with its Python source: view (web/gen.py). Such a capability holds Python source, "
                      "is no leaf of C, C++, Rust or Go source and is given no test runner's command by a retained "
                      "check; a leaf with Python source is of another language only where less than a tenth of what "
                      "nanolize reads as source among the files it alone owns is Python and the rest is TypeScript or "
                      "JavaScript, or C, C++, Rust or Go that the manifest names a build shell for (build_shells).",
                      refusal)
        self.assertNotIn("is Python's by the source it alone owns", refusal)
        # The tenth is of the files the leaf alone owns (the sentence said "of what nanolize reads as source there",
        # where the words it replaced had "by the source it alone owns" before them): the leaf's language is read
        # from those files and from no others, so with the script alone the same leaf is Python's.
        from nanolize import leaf_test_validity
        self.assertEqual(sorted(leaf_test_validity.own_sources(plan)["view"]), ["web/gen.py", "web/view.ts"])
        with patch("nanolize.leaf_test_validity.own_sources", return_value={"view": ["web/gen.py"]}):
            self.assertEqual(leaf_languages(plan), {"view": "python"})
        self.assertNotIn("reads as source there is Python", refusal)

    def test_the_sentence_of_a_design_without_the_one_command_is_about_the_other_capabilities(self):
        self.assertEqual(execution._no_test_template(self.plan()),
                         execution._NO_TEMPLATE_BESIDE % "No retained pytest check shows how to run one test file")
        (self.root / "go.mod").unlink()
        self.assertEqual(execution._no_test_template(self.plan(shell=None)), "No retained pytest check shows how to run one test file")

    def test_the_note_of_what_no_design_writes_leaves_the_compiled_leaves_out(self):
        # Compiled leaves alone: nothing is left that no design writes for.
        self.assertEqual(execution_readiness._undesigned(self.graph_plan(drop=["gen"]), None), [])
        # A leaf of a language without designed tests beside them: the note is about that leaf alone.
        (self.root / "tool.rb").write_text("puts 1\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "ruby"], cwd=self.root,
                       check=True, capture_output=True)
        self.raw = {**self.raw, "capabilities": [*self.raw["capabilities"],
                                                 {"id": "ruby", "label": "Ruby", "parent": "app", "paths": ["tool.rb"]}]}
        note, = execution_readiness._undesigned(self.graph_plan(drop=["gen"]), None)
        self.assertEqual((note["code"], note["capabilities"]), ("design_not_available", ["ruby"]))
        self.assertIn("none of its 1 capabilities with source (ruby)", note["detail"])
        self.assertIn("4 leaves that have a command of their own language", note["detail"])
        # Without the build shells the selection is read as before: its Python script makes it one that is refused
        # at the Submit for the want of a pytest command, and no note stands beside a refusal.
        (self.root / "go.mod").unlink()
        self.assertEqual(execution_readiness._undesigned(self.plan(shell=None), None), [])
        self.assertIn("nothing says how to run one designed test file", execution._unconfigured_leaf_steps(
            self.config(), self.plan(shell=None), self.config()["check_validation"]))

    def test_a_selection_with_compiled_leaves_and_no_build_shell_is_told_what_it_does_not_get(self):
        # With a shell for each language nothing is said, and nothing of a plan that names no selection.
        self.assertEqual(execution_readiness._unshelled(self.plan()), [])
        self.assertEqual(execution_readiness._unshelled({}), [])
        # C sources and no build_shells.cpp: the leaf of C source is named, with the word of the manifest and its
        # page. Not the Go leaves (their go.mod stands at the top), not the Python leaf, and not the leaf that
        # holds a Python script beside its C files: without the shell it is a Python leaf, asked as it always was.
        plan = self.plan(shell=None)
        note, = execution_readiness._unshelled(plan)
        self.assertEqual((note["code"], note["capabilities"], note["languages"]), ("build_shell_missing", ["table"], ["cpp"]))
        self.assertIn("No test file and no benchmark of their own language is designed for the selection's 1 capability "
                      "of C or C++ source (table)", note["detail"])
        self.assertIn("build_shells.cpp: skills/nanolize-run/references/build-shells.md", note["detail"])
        self.assertNotIn("build_shells.go", note["detail"])
        # It is a note of the audit of a job, beside the others.
        audit = execution_readiness.audit_execution_readiness(self.root, plan, policy=self.config()["check_validation"])
        self.assertIn("build_shell_missing", [item["code"] for item in audit["notes"]])
        # A leaf that is kept whole as the original's is no author's work: it is not named.
        self.assertEqual(execution_readiness._unshelled(self.plan(shell=None, carry=["lib/table.h"])), [])
        # Read with the tree, a leaf that the plan alone takes for one the job designs for is named: the plan lists
        # a go.mod at the top, and the tree has none that names a module.
        (self.root / "go.mod").write_text("// no module here\n")
        self.assertEqual(execution_readiness._unshelled(plan)[0]["capabilities"], ["table"])
        self.assertEqual(execution_readiness._unshelled(plan, self.root)[0]["capabilities"], ["add", "mul", "table"])
        # Without a go.mod at the top the Go leaves are named too, each language with its own word.
        (self.root / "go.mod").unlink()
        both, = execution_readiness._unshelled(self.plan(shell=None))
        self.assertEqual((both["capabilities"], both["languages"]), (["add", "mul", "table"], ["cpp", "go"]))
        self.assertIn("2 capabilities of Go source (add, mul)", both["detail"])
        self.assertIn("build_shells.go", both["detail"])

    def test_scenario_files_are_left_to_design_for_the_leaves_a_command_can_run_them_for(self):
        job, plan = self.root.parent / "job", self.plan()
        job.mkdir()
        config = self.config(scenarios="all")
        baseline = self.baseline(["sum"], [], valid=["add", "gen"])
        # No command for a pytest file: the Python leaf's scenario files have no command, the Go leaf's have.
        self.assertEqual(freeze.undesigned(config, job, plan, baseline), (["sum"], {}, ["add"]))
        launched = self.config(scenarios="all", test_template={"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                                         "--junitxml={junit_path}"]})
        self.assertEqual(freeze.undesigned(launched, job, plan, baseline), (["sum"], {}, ["add", "gen"]))
        # A leaf of a compiled language whose tests have no knockout evidence is among the leaves to design for.
        self.assertEqual(freeze.undesigned(config, job, plan, self.baseline([], ["mul"], valid=["add"])), (["mul"], {}, ["add"]))


class TrialTests(Fixture):
    """The trial before a job is submitted: which leaves of a compiled language a job will design for."""

    def test_a_trial_builds_for_each_compiled_language_the_file_the_design_step_builds_first(self):
        design = leaf_test_design.trial_probes(self.plan(), self.root)
        # No test runner's question arises here (the one command would be pytest's); the compiled leaves' does.
        self.assertEqual((design["runner"], design["command"], design["leaves"]), (None, None, {}))
        self.assertEqual(design["compiled"], {"languages": {"cpp": ["sum", "table"], "go": ["add", "mul"]}, "without_shell": {}})
        cpp, go = design["probes"]
        self.assertEqual([(probe["language"], probe["check"]["name"], probe["path"]) for probe in (cpp, go)],
                         [("cpp", "designed-file-probe-cpp", "tests/nanolize_contracts/nanolize_probe/test_nanolize_probe.cpp"),
                          ("go", "designed-file-probe-go", "tests/nanolize_contracts/nanolize_probe/nanolize_probe_test.go")])
        # The leaf's own command with that file, and the file the design step writes: Go's imports the leaves' package.
        records = leaf_test_design.compiled_designs(self.plan(), self.root)
        self.assertEqual(go["check"]["argv"], [word.replace("{test_file}", go["path"]) for word in records["add"]["test"]["argv"]])
        self.assertEqual(go["check"]["env"], records["add"]["test"]["env"])
        self.assertEqual((cpp["text"], '_ "example.test/calc/calc"' in go["text"]), (leaf_test_design.COMPILED_PROBES["cpp"], True))
        # A trial ends an item with its check's limit, and the first build of a tree is the project's own.
        self.assertGreaterEqual(min(probe["check"]["timeout"] for probe in (cpp, go)), core.BUILD_TIMEOUT)
        # Without a build shell for the C sources: no run for them, and the leaf is listed as one without a shell.
        bare = leaf_test_design.trial_probes(self.plan(shell=None), self.root)
        self.assertEqual((bare["compiled"], [probe["language"] for probe in bare["probes"]]),
                         ({"languages": {"go": ["add", "mul"]}, "without_shell": {"cpp": ["table"]}}, ["go"]))
        # A leaf the manifest carries for want of a test is asked by nobody, and is in neither.
        carried = self.plan(carry=["calc/mul.go"], carried_capabilities=[{"capability": "mul", "reason": "not_importable"}])
        self.assertEqual(leaf_test_design.trial_probes(carried, self.root)["compiled"]["languages"]["go"], ["add"])
        # A selection without a leaf of a compiled language has the trial it had: none here.
        (self.root / "go.mod").unlink()
        self.raw = {**self.raw, "capabilities": [node for node in self.raw["capabilities"] if node["id"] in ("app", "gen")],
                    "checks": self.raw["checks"][:1]}
        self.manifest = build_agent_knowledge(self.root, self.raw)["manifest"]
        self.assertIsNone(leaf_test_design.trial_probes(self.plan(shell=None), self.root))

    def test_the_trial_s_answer_says_which_leaves_are_designed_for_and_why_the_others_are_not(self):
        design = leaf_test_design.trial_probes(self.plan(), self.root)
        passed = {"name": "designed-file-probe-cpp", "status": "passed", "exit_code": 0, "cases": {"executed": 1}}
        answer = leaf_test_design.trial_answer(design, [passed, {"name": "designed-file-probe-go", "status": "failed",
                                                                 "exit_code": compiled.BUILD_FAILED,
                                                                 "output_tail": ["calc/add.go:4: undefined: missing_name"]}])
        # Nothing of a test runner's places: that question did not arise.
        self.assertEqual(list(answer), ["compiled"])
        cpp, go = answer["compiled"]
        self.assertEqual(cpp, {"language": "cpp", "leaves": ["sum", "table"], "designed": True})
        self.assertEqual((go["language"], go["leaves"], go["designed"], go["reason"], go["shown"]),
                         ("go", ["add", "mul"], False, leaf_test_design.BUILD_FAILED, ["calc/add.go:4: undefined: missing_name"]))
        self.assertIn("build_shells", go["remedy"])
        self.assertIn("designs no test, no scenario file and no benchmark", go["remedy"])

        def said(result):
            return leaf_test_design.trial_answer(design, [passed, result])["compiled"][1]
        # A toolchain that is not there where the checks run, in the verifier's own sentence.
        missing = said({"status": "execution_failed", "exit_code": None, "error": "nanolize: the toolchain of go is not there: go"})
        self.assertEqual((missing["designed"], missing["reason"], missing["shown"]),
                         (False, leaf_test_design.TOOLCHAIN_MISSING, ["nanolize: the toolchain of go is not there: go"]))
        self.assertIn("env", missing["remedy"])
        # A file that was built and whose case did not pass.
        self.assertEqual(said({"status": "failed", "exit_code": 1, "cases": {"executed": 1}, "output_tail": ["x"]})["reason"],
                         leaf_test_design.NOT_COLLECTED)
        # A run that was not made, or that the trial's time ended: not known, and nothing to do before Submit.
        late = said({"status": "not_run", "exit_code": None, "reason": "trial_time_ended"})
        self.assertEqual((late["designed"], late["reason"], late["next_step"]),
                         (None, "trial_time_ended", leaf_test_design.COMPILED_TRIAL_UNKNOWN))
        nowhere = leaf_test_design.trial_answer(design, None, {"reason": "no_node", "message": "busy"})["compiled"]
        self.assertEqual([(entry["designed"], entry["reason"], entry["message"]) for entry in nowhere], [(None, "no_node", "busy")] * 2)
        # A language the job has no build shell for: no run, and what a host writes.
        bare = leaf_test_design.trial_probes(self.plan(shell=None), self.root)
        cpp, go = leaf_test_design.trial_answer(bare, [passed])["compiled"]
        self.assertEqual((cpp["leaves"], cpp["designed"], cpp["reason"], go["designed"]), (["table"], False, "no_build_shell", True))
        self.assertIn("build_shells.cpp: skills/nanolize-run/references/build-shells.md", cpp["remedy"])
        # Beside a test runner's question (a selection that also holds leaves of that runner): its runs first, and
        # the file of a compiled language is no place of the runner's.
        place = leaf_test_design.DESIGNED_TESTS
        both = {**design, "runner": "vitest", "command": ["node", "vitest.mjs", "run", "{test_file}"], "leaves": {"web": []},
                "probes": [{"place": place, "path": place + "probe.test.ts", "text": "", "check": {"name": "designed-file-probe"}},
                           *design["probes"]]}
        answer = leaf_test_design.trial_answer(both, [{"status": "passed", "exit_code": 0, "cases": {"executed": 1}}, passed,
                                                      {"status": "not_run", "exit_code": None, "reason": "trial_time_ended"}])
        self.assertEqual((answer["collected"], answer["leaves"], answer["tried"]),
                         (True, {"web": place}, [{"place": place, "outcome": "collected"}]))
        self.assertEqual([(entry["language"], entry["designed"]) for entry in answer["compiled"]], [("cpp", True), ("go", None)])


class ScopeTrialTests(unittest.TestCase):
    """The trial of accepted files in the tree without the capabilities a job leaves out, for a file of a compiled
    language whose own build gave no program there: when that is the file's fault, and what is built to know it."""
    PATH = "tests/nanolize_contracts/sum/test_needs.cpp"
    IN_THE_FILE = [{"file": PATH, "line": 4, "word": "twice.h: No such file or directory"}]
    IN_THE_PROJECT = [{"file": "lib/sum.h", "line": 2, "word": "twice.h: No such file or directory"}]

    def tried(self, editions, places, probe=(None, None), paths=(PATH,)):
        """(The refusals of the trial, by path; the languages whose file of one passing case was built in the
        tree.) ``editions``: what the design's run before the sessions found in a tree that holds what a candidate
        holds (None: the trial is told nothing). ``places``: where the compiler said the designed files failed.
        ``probe``: what the build of the one-case file in the tree says."""
        from nanolize import scope_baseline as scoping
        tests = [{"path": path, "language": "cpp", "capability": "sum", "check": {"name": "contract-sum-%d" % number}}
                 for number, path in enumerate(paths)]
        failed = {"status": "failed", "exit_code": 2, "build": {"status": "failed", "places": places}}
        probed = []

        def designed(tree, tests, shown, beside=(), passed=None, unbuilt=None):
            if unbuilt is not None:  # in the tree without the removed capabilities: none of them builds
                unbuilt.update({test["path"]: failed for test in tests})
            if passed is not None:   # once more on the unchanged original: each builds and passes
                passed.update(test["path"] for test in tests)
            return {}

        def built(tree, record):
            probed.append(record["language"])
            return probe
        with tempfile.TemporaryDirectory() as base:
            job = Path(base)
            (job / scoping.TREE).mkdir()
            record = {"runs": [{"status": "passed", "commit": "0" * 40, "attributed": True}], "removed": {"source": {}, "resources": {}}}
            listed = type("Listed", (), {"stdout": b"", "returncode": 0})()
            with patch.object(scoping, "load", return_value=record), patch.object(scoping, "designed", designed), \
                    patch.object(scoping, "missing", return_value=None), patch.object(execution, "_scope_control_left"), \
                    patch.object(execution, "_save"), patch.object(execution, "_event"), \
                    patch.object(execution, "_git", return_value=listed), \
                    patch.object(leaf_test_design, "compiled_designs", return_value={"sum": {"language": "cpp"}}), \
                    patch.object(leaf_test_design, "_compiled_probe", built):
                trial = execution._scope_trial(job, {"git_head": "0" * 40}, job)
                refused = trial(tests, {}, (), **({} if editions is None else {"editions": editions}))
        return refused, probed

    def test_a_file_that_names_its_own_line_is_refused_without_another_build_where_a_candidate_s_tree_builds(self):
        # The design built its one-case file in a tree that holds what a candidate holds, and it built: the build
        # shell works without what the job leaves out. A designed file whose compiler names a place in the file
        # itself needs a removed capability, and nothing is built again to know it.
        refused, probed = self.tried({"cpp": True}, self.IN_THE_FILE)
        self.assertEqual((sorted(refused), probed), ([self.PATH], []))
        self.assertEqual(refused[self.PATH][0], leaf_test_design.OUT_OF_SCOPE)
        self.assertIn(self.PATH + ":4: twice.h: No such file or directory", refused[self.PATH][1])

    def test_where_the_compiler_names_no_place_in_the_file_the_tree_itself_is_asked(self):
        # A symbol that does not link, or a header of the project that needs a removed one: whether that is the
        # file's fault is asked of this tree, which holds more than a candidate does, with the one-case file.
        refused, probed = self.tried({"cpp": True}, self.IN_THE_PROJECT)
        self.assertEqual((sorted(refused), probed), ([self.PATH], ["cpp"]))
        # Where that file does not build there either, the tree says nothing of the designed files.
        refused, probed = self.tried({"cpp": True}, self.IN_THE_PROJECT, probe=(leaf_test_design.BUILD_FAILED, "It does not build."))
        self.assertEqual((refused, probed), ({}, ["cpp"]))
        # Once a language, however many files of it gave no program.
        other = self.PATH.replace("test_needs", "test_more")
        refused, probed = self.tried({"cpp": True}, self.IN_THE_PROJECT, paths=(self.PATH, other))
        self.assertEqual((sorted(refused), probed), (sorted([self.PATH, other]), ["cpp"]))

    def test_what_is_not_known_of_a_candidate_s_tree_is_asked_of_this_tree_and_a_shell_that_fails_there_refuses_nothing(self):
        # Nothing is known of the tree that holds what a candidate holds (no such tree could be made, the trial was
        # told nothing): the tree without the removed capabilities is asked, as before.
        for editions in (None, {}, {"cpp": None}):
            refused, probed = self.tried(editions, self.IN_THE_FILE)
            self.assertEqual((sorted(refused), probed), ([self.PATH], ["cpp"]), editions)
        # The one-case file did not build in a candidate's tree: no designed file is refused for its build, and
        # nothing is built.
        self.assertEqual(self.tried({"cpp": False}, self.IN_THE_FILE), ({}, []))


class StepTests(unittest.TestCase):
    """The job's design step where leaves of a compiled language are among its targets, with a stand-in for the
    design itself: what the step hands it, what it says, and what it leaves alone."""
    NODE_CHECK = {"name": "vitest", "argv": ["/env/bin/node", "node_modules/vitest/vitest.mjs", "run", "src"],
                  "compare": "exit", "capabilities": ["ts"]}
    LAUNCHED = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}

    def step(self, leaves, coverage, checks=(), module=True, performance=None, named=None, fall=None, measure=None,
             missing_files=(), migrate=None, shells=None, accepts=(), spoken=None, tools=None, earlier=None, settle=None,
             **policy):
        """(What the design was handed, or None where it was not called; the call's record; the events' texts
        and codes; whether the job has a performance contract after it.) ``module``: whether the tree holds the
        go.mod the plan lists. ``named``: the leaves the call names (None: a call that names none). ``measure``:
        the leaves that are benchmark targets (every leaf unless given). ``self.leaves`` is then what the
        contract says of the leaves it holds no file for.
        ``missing_files``: the leaves' files that the tree does not hold. ``migrate``: what the plan's original
        tests to migrate are ({leaf: [...]}; None: none). ``shells``: the manifest's build_shells. ``accepts``: the
        files the design accepts. ``spoken``: the languages of the benchmark targets, where the test says them.
        ``tools``: the programs of a language's toolchain that are not there ({language: [programs]}; every
        toolchain is there unless it says so). ``earlier``: the record of an earlier design call of the job.
        ``settle``: what the design says of the leaves that the first build of its tree showed no knockout to reach."""
        files = {name: path for name, path in leaves}
        plan = {"selection": {"kept": ["app", *files]}, "checks": {"retained": [{"name": check["name"]} for check in checks]},
                "capabilities": [{"id": "app", "files": []}, *({"id": name, "parent": "app", "files": [path]}
                                                              for name, path in leaves)],
                "inventory": {"go.mod": {"lines": 3}, **{path: {"lines": 10} for path in files.values()}},
                "manifest": {"checks": list(checks), "knowledge": {}, **({"original_checks": {"schema_version": 1}} if migrate else {}),
                             **({"build_shells": shells} if shells else {})},
                "git_head": "0" * 40}
        seen, call = {}, {}

        def designed(*arguments, **options):
            seen.update(targets=list(arguments[3]), template=arguments[5], **{key: options.get(key) for key in (
                "compiled", "covered", "performance", "measure", "evidence", "migrate")})
            if fall:  # ``fall``: what the design says of a language no file of which could be built
                options["fallen"].update(fall)
            if settle:
                options["unreached"].update(settle)
            return list(accepts), [], [], None
        from nanolize import performance as acceptance
        with tempfile.TemporaryDirectory() as base:
            (Path(base) / "node_modules/vitest").mkdir(parents=True)
            (Path(base) / "node_modules/vitest/vitest.mjs").write_text("")
            if module:
                (Path(base) / "go.mod").write_text("module example.test/calc\n\ngo 1.21\n")
            if earlier is not None:
                (Path(base) / "designed-tests.json").write_text(json.dumps(earlier))
            for path in files.values():  # the tree holds the leaves' files, as a job's worktree does
                if path not in missing_files:
                    (Path(base) / path).parent.mkdir(parents=True, exist_ok=True)
                    (Path(base) / path).write_text("package calc\n\nfunc Run() int { return 1 }\n" if path.endswith(".go") else "")
            config = {"check_validation": validate_policy({"budget_seconds": 60, **policy}), "runner_argv": ["codex"],
                      "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000,
                      **({"performance": performance} if performance else {})}
            with patch.object(execution, "_event") as said, patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_validity._lend_built"), \
                    patch("nanolize.leaf_test_design.performance_targets", return_value=(
                        (list(files) if measure is None else list(measure), {}) if spoken is None else
                        leaf_test_design.Targets((list(files) if measure is None else list(measure), {}), spoken))), \
                    patch("nanolize.leaf_test_design.migration_targets", return_value=(migrate or {}, [])), \
                    patch("nanolize.leaf_test_design.unassigned_migrations", return_value=[]), \
                    patch.object(execution, "_migration_targets", create=True), \
                    patch.object(leaf_test_design, "_toolchain_missing",
                                 lambda language, command: list((tools or {}).get(language, ()))), \
                    patch("nanolize.leaf_test_design.design_tests", side_effect=designed):
                try:
                    execution._freeze_designed_tests(config, plan, {"leaf_coverage": coverage}, Path(base), Path(base), call=call,
                                                     **({"leaves": named} if named is not None else {}))
                except Exception:  # what follows the design with a stand-in tree is not what is shown here
                    pass
            contract = (Path(base) / acceptance.CONTRACT).exists()
            self.leaves = json.loads((Path(base) / acceptance.CONTRACT).read_text())["leaves"] if contract else None
        events = [(item.args[2], tuple(item.kwargs.get("event_codes") or ())) for item in said.call_args_list]
        return (seen or None), call, events, contract

    def unevidenced(self, *leaves, valid=()):
        return {"missing": [], "valid": sorted({*leaves, *valid}), "warnings": [
            {"code": "selected_leaf_knockout_not_assessable", "capabilities": list(leaves), "detail": "."}]}

    def test_a_leaf_whose_tests_have_no_knockout_evidence_is_handed_to_the_design_with_its_language_s_command(self):
        seen, call, events, _ = self.step([("add", "calc/add.go")], self.unevidenced("add"))
        self.assertEqual((seen["targets"], seen["template"], sorted(seen["compiled"]), seen["compiled"]["add"]["language"]),
                         (["add"], None, ["add"], "go"))
        said, = [text for text, _ in events if text.startswith("Designing tests for 1 selected leaves without a valid test")]
        self.assertIn("1 of those leaves are of a compiled language and have tests that are valid only without knockout "
                      "evidence", said)
        self.assertIn("or one of them fails only without what a preparation built from the leaf's files", said)
        self.assertEqual([text for text, _ in events if "test_template" in text], [])  # no command for a pytest file is missed

    def test_a_language_that_cannot_be_built_is_said_once_with_what_became_of_its_leaves(self):
        # The design is handed the leaves that are targets only for want of knockout evidence, and what it says of
        # a language whose first build failed is one event of the step, with the reason's code.
        fall = {"go": {"status": "toolchain_not_available", "detail": "The programs are not there.", "leaves": ["add", "mul"],
                       "asked_with_the_one_command": ["mul"]}}
        seen, call, events, _ = self.step([("add", "calc/add.go"), ("mul", "calc/mul.go")],
                                          {**self.unevidenced("add"), "missing": ["mul"], "why_missing": {"mul": ["no_check"]}},
                                          fall=fall)
        self.assertEqual((seen["targets"], seen["evidence"]), (["add", "mul"], ["add"]))
        said, = [text for text, codes in events if codes == ("toolchain_not_available",)]
        self.assertIn("No file of go source could be built where the job's checks run", said)
        self.assertIn("Its 2 capabilities are what they were before a job designed for that language: 1 asked with the "
                      "command for one designed test file (mul). The programs are not there.", said)

    def test_a_leaf_whose_own_source_no_knockout_reaches_is_what_it_was_and_the_call_says_why(self):
        # The tree holds no file of the leaf that its toolkit builds changed. A file of its language could never be
        # shown to enter the leaf, so none is designed for it. A leaf that was a target only for want of knockout
        # evidence is then a leaf that has its valid tests, and the call says why it gets nothing.
        leaves = [("add", "calc/add.go"), ("mul", "calc/mul.go")]
        seen, call, events, _ = self.step(leaves[:1], self.unevidenced("add"), missing_files=["calc/add.go"])
        self.assertEqual((seen, call["reason"]), (None, "no_target"))
        said, = [text for text, codes in events if codes == ("knockout_units_missing",)]
        self.assertIn("No file of their own language is designed for 1 selected capabilities of a compiled language (add)", said)
        self.assertIn("it owns source of go (calc/add.go)", said)
        self.assertEqual(call["leaves_without_knockout"],
                         {"add": {"language": "go", "reason": "knockout_units_missing", "files": ["calc/add.go"]}})
        seen, call, events, _ = self.step(leaves[:1], self.unevidenced("add"), missing_files=["calc/add.go"], named=["add"])
        self.assertEqual((seen, call["not_targeted"]), (None, {"knockout_units_missing": ["add"]}))
        # The leaf beside it, which a knockout reaches, is designed for; and a call that names that one alone says
        # nothing of the other.
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"), missing_files=["calc/add.go"])
        self.assertEqual((seen["targets"], sorted(seen["compiled"])), (["mul"], ["mul"]))
        self.assertEqual(call["record"]["leaves_without_knockout"], call["leaves_without_knockout"])
        self.assertEqual(sorted(call["leaves_without_knockout"]), ["add"])
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"), missing_files=["calc/add.go"], named=["mul"])
        self.assertEqual((seen["targets"], "leaves_without_knockout" in call,
                          [codes for _, codes in events if codes == ("knockout_units_missing",)]), (["mul"], False, []))
        # A leaf without a valid test is asked with the command for one designed test file where that asks it, as
        # before a job designed for its language, and with no command of its language.
        lacking = {"missing": ["add"], "why_missing": {"add": ["no_check"]}}
        seen, call, events, _ = self.step(leaves[:1], lacking, missing_files=["calc/add.go"], test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], seen["compiled"], seen["template"]["argv"]), (["add"], None, self.LAUNCHED["argv"]))
        self.assertEqual(len([codes for _, codes in events if codes == ("knockout_units_missing",)]), 1)

    def test_what_is_accepted_for_a_leaf_of_headers_alone_is_said_to_count_without_a_knockout(self):
        # A leaf whose code is all in headers has nothing a knockout could change: a file is designed and accepted
        # for it without one. The step does not let that read as a test with knockout evidence: it says so where it
        # names its targets, where it counts what was accepted, and in the record of each such file.
        shell = {"cpp": {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"]}}
        folder = "tests/nanolize_contracts/"
        accepted = [{"path": folder + "table/test_table.cpp", "capability": "table", "language": "cpp", "names": ["test_first"],
                     "check": {"name": "contract-table-1"}, "knockout_skipped": True},
                    {"path": folder + "sum/test_sum.cpp", "capability": "sum", "language": "cpp", "names": ["test_sum"],
                     "check": {"name": "contract-sum-2"}}]
        leaves = [("table", "lib/table.h"), ("sum", "lib/sum.c")]
        seen, call, events, _ = self.step(leaves, self.unevidenced("sum", "table"), shells=shell, accepts=accepted)
        self.assertEqual((seen["targets"], sorted(seen["compiled"])), (["sum", "table"], ["sum", "table"]))
        begun, = [text for text, _ in events if text.startswith("Designing tests for 2 selected leaves without a valid test")]
        self.assertIn("In 1 of them (table) nothing can be knocked out under a designed file either (their code is all in "
                      "headers)", begun)
        ended, = [text for text, _ in events if text.startswith("Accepted 2 designed tests for 2 leaves")]
        self.assertIn("1 of the accepted files, of 1 capabilities of a compiled language in which nothing can be knocked out",
                      ended)
        self.assertIn("count for those capabilities without dynamic evidence", ended)
        self.assertEqual([(item["capability"], item.get("knockout_skipped")) for item in call["record"]["accepted"]],
                         [("table", True), ("sum", None)])
        # A design without such a leaf says neither.
        seen, call, events, _ = self.step(leaves[1:], self.unevidenced("sum"), shells=shell, accepts=accepted[1:])
        self.assertEqual([text for text, _ in events if "under a designed file either" in text
                          or "accepted without a knockout" in text], [])
        self.assertTrue(any(text.startswith("Accepted 1 designed tests for 1 leaves") for text, _ in events), events)

    def test_a_target_for_want_of_evidence_whose_language_cannot_be_built_is_dropped_with_the_true_reason(self):
        # go is not there for this job: the leaf, a target only for want of knockout evidence, is none (no run
        # before the sessions, no record: the call ends as it did before a job designed for Go), and a call that
        # names it says why, not that it simply has its valid tests.
        leaves = [("add", "calc/add.go"), ("mul", "calc/mul.go")]
        seen, call, events, _ = self.step(leaves[:1], self.unevidenced("add"), tools={"go": ["go"]})
        self.assertEqual((seen, call["reason"], [codes for _, codes in events if codes]), (None, "no_target", []))
        seen, call, events, _ = self.step(leaves[:1], self.unevidenced("add"), tools={"go": ["go"]}, named=["add"])
        self.assertEqual((seen, call["not_targeted"]), (None, {"toolchain_not_available": ["add"]}))
        # A leaf of that language without a valid test is still handed to the design with its language's command:
        # the run before its sessions says, where the checks run, what is missing, and the leaf is asked as before.
        lacking = {"missing": ["add"], "why_missing": {"add": ["no_check"]}}
        seen, call, events, _ = self.step(leaves[:1], lacking, tools={"go": ["go"]}, test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], sorted(seen["compiled"])), (["add"], ["add"]))
        # What an earlier call of the job found is not asked again: the language's leaves are no compiled leaves
        # of a later call (no second run before the sessions), a target for want of evidence is none, and a call
        # that names one says the reason that call found.
        earlier = {"schema_version": 1, "leaves": ["add"], "accepted": [], "rejected": [], "runner_failures": [],
                   "languages_not_designed": {"go": {"status": "build_failed_on_original", "detail": ".", "leaves": ["add"],
                                                     "asked_with_the_one_command": []}}}
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"), earlier=earlier)
        self.assertEqual((seen, call["reason"]), (None, "no_target"))
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"), earlier=earlier, named=["add", "mul"])
        self.assertEqual((seen, call["not_targeted"]), (None, {"build_failed_on_original": ["add", "mul"]}))
        seen, call, events, _ = self.step(leaves, {**self.unevidenced("add"), "missing": ["mul"], "why_missing": {"mul": ["no_check"]}},
                                          earlier=earlier, test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], seen["compiled"]), (["mul"], None))

    def test_what_the_designs_first_build_settles_of_a_leaf_is_said_once_and_holds_for_the_calls_after_it(self):
        # Under a CMake shell only the configured build says which source files it compiles: the worktree, which
        # is not built, names both leaves, and the design, after the first build of its tree, hands back the one
        # that no knockout reaches (its ``unreached``). The step says it once, with what became of the leaf, and
        # its record keeps it as it keeps the leaves it knew of before any build.
        leaves = [("add", "calc/add.go"), ("mul", "calc/mul.go")]
        entry = leaf_test_design.unreached_entry("go", "knockout_units_missing", files=["calc/add.go"])
        self.assertEqual(sorted(entry), ["detail", "files", "language", "reason"])
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"),
                                          settle={"add": {**entry, "asked_with_the_one_command": False}})
        self.assertEqual((seen["targets"], sorted(seen["compiled"]), seen["evidence"]), (["add", "mul"], ["add", "mul"], ["add", "mul"]))
        said, = [text for text, codes in events if codes == ("knockout_units_missing",)]
        self.assertIn("No file of their own language is designed for 1 selected capabilities of a compiled language (add): "
                      "the first build of the project where the job's checks run compiles none of their own source files", said)
        self.assertIn("none is asked with the command for one designed test file. No file of its own language is designed "
                      "for this capability: it owns source of go (calc/add.go)", said)
        kept = {"add": {"language": "go", "reason": "knockout_units_missing", "files": ["calc/add.go"]}}
        self.assertEqual((call["leaves_without_knockout"], call["record"]["leaves_without_knockout"]), (kept, kept))
        # One that the one command asks is said as that.
        seen, call, events, _ = self.step(leaves, {"missing": ["add", "mul"], "why_missing": {"add": ["no_check"], "mul": ["no_check"]}},
                                          settle={"add": {**entry, "asked_with_the_one_command": True}}, test_template=self.LAUNCHED)
        said, = [text for text, codes in events if codes == ("knockout_units_missing",)]
        self.assertIn("1 asked with the command for one designed test file (add). ", said)
        # The calls after it ask in a worktree that is still not built: the job's record says it. The leaf is no
        # compiled leaf of theirs (no designer of its language, no second build to find it out), one that was a
        # target only for want of knockout evidence is none, and a call that names it says the reason.
        earlier = {"schema_version": 1, "leaves": ["add"], "accepted": [], "rejected": [], "runner_failures": [],
                   "leaves_without_knockout": kept}
        seen, call, events, _ = self.step(leaves, self.unevidenced("add", "mul"), earlier=earlier)
        self.assertEqual((seen["targets"], sorted(seen["compiled"]), seen["evidence"]), (["mul"], ["mul"], ["mul"]))
        # (The call that found it said it: a later call that does not name the leaf says nothing of it again.)
        self.assertEqual([codes for _, codes in events if codes == ("knockout_units_missing",)], [])
        seen, call, events, _ = self.step(leaves[:1], self.unevidenced("add"), earlier=earlier, named=["add"])
        self.assertEqual((seen, call["not_targeted"]), (None, {"knockout_units_missing": ["add"]}))
        # A leaf without a valid test is asked with the one command where that asks it, as before a job designed
        # for its language.
        seen, call, events, _ = self.step(leaves[:1], {"missing": ["add"], "why_missing": {"add": ["no_check"]}},
                                          earlier=earlier, test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], seen["compiled"], seen["template"]["argv"]), (["add"], None, self.LAUNCHED["argv"]))

    def test_a_benchmark_target_whose_own_source_no_knockout_reaches_is_said_to_own_no_unit(self):
        # Such a leaf has a build shell, and no file a build could compile changed alone: it is asked for no
        # benchmark file, and the contract says that it owns no unit, not that the job has no build shell.
        timed = {"scope": "leaves", "tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
        leaves = [("add", "calc/add.go"), ("mul", "calc/mul.go")]
        seen, call, events, contract = self.step(leaves, {"missing": [], "valid": ["add", "mul"]}, performance=timed,
                                                 missing_files=["calc/add.go"], spoken={"add": "go", "mul": "go"})
        self.assertEqual((seen["measure"], contract, self.leaves["add"]["reason"]), (["mul"], True, "no_own_compile_unit"))
        # A leaf whose language the tree gives no build shell says that, as before.
        seen, call, events, contract = self.step(leaves[:1], {"missing": [], "valid": ["add"]}, performance=timed, module=False,
                                                 spoken={"add": "go"})
        self.assertEqual((seen, self.leaves["add"]["reason"]), (None, "no_build_shell"))

    def test_the_original_tests_of_a_compiled_leaf_are_said_to_be_given_to_nobody(self):
        old = lambda name: {"test": "tests/test_old.py::" + name, "reason": "It imports what the job leaves out.", "names": []}
        leaves = [("add", "calc/add.go"), ("py", "pkg/a.py")]
        coverage = {"missing": ["py"], "why_missing": {"py": ["no_check"]}, "valid": ["add"]}
        migrate = {"add": [old("test_add"), old("test_more")], "py": [old("test_py")]}
        seen, call, events, _ = self.step(leaves, coverage, migrate=migrate, test_template=self.LAUNCHED)
        self.assertEqual(sorted(seen["migrate"]), ["add", "py"])
        said, = [text for text, codes in events if codes == ("original_tests_not_offered",)]
        self.assertTrue(said.startswith("2 original tests that could not stay as written belong to 1 capabilities whose own "
                                        "source is of a compiled language (add)"), said)
        self.assertEqual(call["record"]["original_tests_not_offered"], {"add": 2})
        # Not where the leaf's language could not be built and the leaf was asked as before: its tests were given.
        fall = {"go": {"status": "toolchain_not_available", "detail": "The programs are not there.", "leaves": ["add"],
                       "asked_with_the_one_command": ["add"]}}
        seen, call, events, _ = self.step(leaves, coverage, migrate=migrate, test_template=self.LAUNCHED, fall=fall)
        self.assertEqual([codes for _, codes in events if codes == ("original_tests_not_offered",)], [])

    def test_a_leaf_whose_language_the_tree_gives_no_shell_is_what_it_was(self):
        # The plan lists a go.mod that the tree does not hold: read from the plan the leaf is one the toolkit
        # serves, and the tree says otherwise. It is then a leaf that has its valid tests, as it always was:
        seen, call, events, _ = self.step([("add", "calc/add.go")], self.unevidenced("add"), module=False)
        self.assertEqual((seen, call["reason"]), (None, "no_target"))
        # asked for scenario files where its owner wants them for every leaf, and by the one command.
        seen, call, events, _ = self.step([("add", "calc/add.go")], self.unevidenced("add"), module=False, scenarios="all",
                                          test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], seen["covered"], seen["compiled"], seen["template"]["argv"]),
                         (["add"], ["add"], None, self.LAUNCHED["argv"]))
        # The step says what the leaf does not get, and what a host writes: nothing in the job said it before.
        said, = [text for text, codes in events if codes == ("no_build_shell",)]
        self.assertIn("1 of this call's target leaves are of C, C++, Rust or Go source that the job has no build shell for "
                      "(add): no file of their own language is designed for them", said)
        self.assertIn("They are asked for pytest files with the command for one designed test file", said)
        self.assertIn("build_shells.go", said)
        # A call that names the leaf says why it gets no designer: not that it simply has its valid tests.
        seen, call, events, _ = self.step([("add", "calc/add.go")], self.unevidenced("add"), module=False, named=["add"])
        self.assertEqual((seen, call["not_targeted"]), (None, {"no_build_shell": ["add"]}))

    def test_a_call_that_goes_on_without_the_one_command_asks_compiled_leaves_alone_for_benchmark_files(self):
        # A Go leaf and a Python leaf without a valid test, nothing that says how to run a pytest file, and
        # performance acceptance on: the call designs for the Go leaf, and asks it for its benchmark files too,
        # which its toolkit builds and runs. The Python leaf's would be started through the command that is
        # missing: it gets none, and the job's contract says so of it.
        timed = {"scope": "leaves", "tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
        coverage = {"missing": ["add", "py"], "why_missing": {"add": ["no_check"], "py": ["no_check"]}}
        seen, call, events, contract = self.step([("add", "calc/add.go"), ("py", "pkg/a.py")], coverage, performance=timed)
        self.assertEqual((seen["targets"], seen["template"], seen["performance"]["tolerance_percent"], seen["measure"], contract),
                         (["add"], None, 20, ["add"], True))
        self.assertEqual((self.leaves["py"]["reason"], sorted(self.leaves)), ("design_not_run", ["add", "py"]))
        self.assertNotIn("reason", call)
        # Where the leaves that are asked for benchmark files are all the one command's, the call that goes on
        # for the Go leaf's tests is none that writes the job's contract, as a call that ended there wrote none.
        seen, call, events, contract = self.step([("add", "calc/add.go"), ("py", "pkg/a.py")], coverage, performance=timed,
                                                 measure=["py"])
        self.assertEqual((seen["targets"], seen["template"], seen["performance"], seen["measure"], contract),
                         (["add"], None, None, None, False))
        self.assertNotIn("reason", call)
        # A Go leaf that has its valid tests and is asked for benchmark files alone keeps the call going, also
        # where no other leaf waits for a designer (the design is handed it for a session of benchmark files).
        for coverage in ({"missing": ["py"], "why_missing": {"py": ["no_check"]}, "valid": ["add"]},
                         {"missing": [], "valid": ["add", "py"]}):
            seen, call, events, contract = self.step([("add", "calc/add.go"), ("py", "pkg/a.py")], coverage, performance=timed)
            self.assertEqual((seen["targets"], seen["measure"], contract, self.leaves["py"]["reason"]),
                             (["add"], ["add"], True, "design_not_run"))
            self.assertNotIn("reason", call)
        # With the command the same job's first call writes them, as before.
        seen, call, events, contract = self.step([("add", "calc/add.go"), ("py", "pkg/a.py")], coverage, performance=timed,
                                                 test_template=self.LAUNCHED)
        self.assertEqual((seen["targets"], seen["performance"]["tolerance_percent"], seen["measure"]), (["add", "py"], 20, ["add", "py"]))

    def test_scenario_files_are_designed_for_the_leaves_whose_command_runs_one(self):
        # The policy asks scenario files of every leaf that has its valid tests. The one command starts vitest,
        # which runs none; the Go leaf's own language has them.
        seen, call, events, _ = self.step([("ts", "src/a.ts"), ("add", "calc/add.go")], {"missing": [], "valid": ["add", "ts"]},
                                          checks=[self.NODE_CHECK], scenarios="all")
        self.assertEqual((seen["targets"], seen["covered"], sorted(seen["compiled"])), (["add"], ["add"], ["add"]))
        said, = [text for text, codes in events if codes == ("scenarios_not_offered",)]
        self.assertTrue(said.startswith("No scenario files are designed for 1 of the 2 leaves that have their valid tests"), said)
        # Without the Go leaf the step says what it always said, and ends.
        seen, call, events, _ = self.step([("ts", "src/a.ts")], {"missing": [], "valid": ["ts"]}, checks=[self.NODE_CHECK],
                                          scenarios="all")
        said, = [text for text, codes in events if codes == ("scenarios_not_offered",)]
        self.assertTrue(said.startswith("No scenario files are designed: the command that runs one test file does not"), said)
        self.assertEqual((seen, call["reason"]), (None, "no_target"))

    def test_the_event_of_leaves_without_scenario_files_asks_for_no_command_that_helps_none_of_them(self):
        # The event ended "Give check_validation test_template in that form" (python -m pytest ...) whatever the
        # leaves it spoke of, and then asked for the template "for the leaves whose designed tests are pytest
        # files" and for none "for" a leaf of TypeScript or JavaScript source. The template is the job's one
        # command: it cannot be given for some leaves and withheld for another. The event says that now, when the
        # form helps, and what a pytest command in the place of a vitest or Jest one costs. Read here for a leaf of
        # modules beside a Go leaf, alone, and beside a Python capability under the owner's vitest command.
        from nanolize import ecosystems
        ends = ("check_validation test_template is the job's one command for a designed test file. Give "
                "check_validation test_template in that form where the leaves it asks have pytest files as their "
                "designed tests: scenario files are then designed for them. Do not give it in the place of a vitest "
                "or Jest command: no scenario file is designed for a leaf that is asked with such a command, and "
                "under a pytest command a leaf of TypeScript or JavaScript source alone is asked only where the "
                "selection holds Python source and a retained check starts its runner.")
        vitest = {"argv": list(ecosystems.get(ecosystems.NODE).designed_test["argv"]), "env": {}}
        for leaves, valid, more in (
                ([("ts", "src/a.ts"), ("add", "calc/add.go")], ["add", "ts"], {"checks": [self.NODE_CHECK]}),
                ([("ts", "src/a.ts")], ["ts"], {"checks": [self.NODE_CHECK]}),
                ([("py", "pkg/a.py"), ("ts", "src/a.ts")], ["py", "ts"], {"test_template": vitest})):
            _, _, events, _ = self.step(leaves, {"missing": [], "valid": valid}, scenarios="all", **more)
            said, = [text for text, codes in events if codes == ("scenarios_not_offered",)]
            self.assertTrue(said.endswith("so nothing says how to run a scenario file. " + ends), said)
        # Each clause, held to the function that decides it.
        nodes = [{"id": "app", "files": []}, {"id": "py", "parent": "app", "files": ["pkg/a.py"]},
                 {"id": "ts", "parent": "app", "files": ["src/a.ts"]}]

        def plan(checks, kept=("app", "py", "ts")):
            return {"selection": {"kept": list(kept)},
                    "checks": {"retained": [{"name": check["name"]} for check in checks]},
                    "capabilities": [node for node in nodes if node["id"] in kept],
                    "inventory": {"pkg/a.py": {"lines": 10}, "src/a.ts": {"lines": 10}},
                    "manifest": {"checks": list(checks), "knowledge": {}}}
        pytest = validate_policy({"budget_seconds": 60, "test_template": self.LAUNCHED})
        # The job's one command: the owner's stands in the place of what a retained check would give.
        self.assertEqual(execution._test_template(plan([self.NODE_CHECK]), pytest)["argv"], self.LAUNCHED["argv"])
        # No scenario file for a leaf that is asked with a vitest or Jest command: the language has no generator
        # of them, and the command a retained check gives such a leaf beside pytest's launches none.
        self.assertIsNone(languages.generator(languages.NODE, "scenario"))
        beside = execution._own_templates(plan([self.NODE_CHECK]), pytest)
        self.assertEqual((sorted(beside), leaf_test_design.scenario_launch(beside["ts"])), (["ts"], None))
        # Under a pytest command such a leaf is asked only in a selection with Python source in which a retained
        # check starts its runner: not without the check, and not without the Python source.
        self.assertEqual(sorted(execution._asked_by_design(plan([self.NODE_CHECK]), pytest)), ["py", "ts"])
        self.assertEqual(sorted(execution._asked_by_design(plan([]), pytest)), ["py"])
        self.assertEqual(sorted(execution._asked_by_design(plan([self.NODE_CHECK], ("app", "ts")), pytest)), [])
        # "Alone": a leaf of modules that holds a Python file is asked by a pytest command, for pytest files.
        self.assertTrue(leaf_test_design.asked(["src/a.ts", "scripts/gen.py"], ecosystems.PYTHON))
        self.assertFalse(leaf_test_design.asked(["src/a.ts"], ecosystems.PYTHON))

if __name__ == "__main__":
    unittest.main()
