# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark files of a JavaScript or TypeScript leaf in the design step: what a session is told and given,
the gate of a proposed file, the record of an accepted one, its review, and the same under Jest. The designers
are scripts, the test runner is the stand-in of the vitest design tests, and the trial is scripted."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import test_es_imports as mapping  # its fixture by the module, so that its own tests are not run again here
import test_jest_design as jest_design
import test_leaf_test_design_per_leaf as per_leaf
import test_vitest_design as vitest_design
from test_leaf_test_validity import POLICY
from test_performance_declared_design import claim, settings

from nanolize import (benchmark_generators, effort_runner, es_bench, es_benchmarks, execution, graph_contract, languages,
                      leaf_assignment, leaf_test_design, performance, repository, rewrite)
from nanolize.capabilities import plan_capabilities
from nanolize.repository import classify, collect_snapshot
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

FOLDER = "tests/nanolize_contracts/extra/"
SETTINGS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}
BENCH = '''import { TABLE } from "../../../src/extra.js";

// Reads the two entries of the table for each of a thousand codes.
export function bench_lookup(data: number[]) {
  let found = 0;
  for (const code of data) { found += code === TABLE.ok ? 1 : 0; }
  return found;
}
export const setup_lookup = () => Array.from({ length: 1000 }, (_, index) => 200 + (index % 2) * 204);

/** Reads one entry of the table. */
export const bench_idle = () => TABLE.missing;
'''
# The same for a design of Jest files: a plain CommonJS file.
BENCH_JS = '''const { TABLE } = require("../../../src/extra.js");

// Reads the two entries of the table for each of a thousand codes.
function bench_lookup(data) {
  let found = 0;
  for (const code of data) { found += code === TABLE.ok ? 1 : 0; }
  return found;
}
function setup_lookup() { return Array.from({ length: 1000 }, (_, index) => 200 + (index % 2) * 204); }
module.exports = { bench_lookup, setup_lookup };
'''
# Of a job that measures what the project declares: one function names its claim in the comment above it,
# the other is named by the answer's entry of the file.
CLAIMED = BENCH.replace("// Reads the two entries", "// claim: claim-1\n// Reads the two entries")
# A test file that takes its input from the benchmark file beside it.
BORROWS = vitest_design.GOOD + 'import { setup_lookup } from "./bench_table.timed";\n'
# Where a leaf's designed files stand in a project whose test runner collects only below src/ (the fixture's
# ``vitest.include``; test_designed_places), and the benchmark file as it is written there: two directories
# below src, the project's module by its path from there.
PLACE = "src/nanolize_contracts/"
BESIDE = BENCH.replace("../../../src/extra.js", "../../extra.js")
FILES = {"bench_table.timed.ts": BENCH, "bench_table.timed.js": BENCH_JS, "bench_claimed.timed.ts": CLAIMED,
         "bench_hidden.timed.ts": BENCH.replace("import { TABLE }", "import { TABLE, HIDDEN }"),
         "bench_beside.timed.ts": BESIDE, "bench_beside_claimed.timed.ts": CLAIMED.replace("../../../src/extra.js", "../../extra.js"),
         # One function alone, which the scripted trial finds no criterion in: refused, and asked for again.
         "bench_idle.timed.ts": BESIDE[:BESIDE.index("// Reads the two entries")] + BESIDE[BESIDE.index("/** Reads one entry"):]}
# Of a job that measures what the project declares: files of one function that names its claim in its comment alone.
# The scripted trial finds no criterion in the function of the first, and one in the function of the second.
FILES["bench_idle_claimed.timed.ts"] = BENCH[:BENCH.index("// Reads the two entries")] + BENCH[
    BENCH.index("/** Reads one entry"):].replace("/** Reads one entry", "/**\n * claim: claim-1\n * Reads one entry")
FILES["bench_lookup_claimed.timed.ts"] = CLAIMED[:CLAIMED.index("/** Reads one entry")]
# The first of the two with a template that is not closed: its text is not read to its end, so no function is read in it.
FILES["bench_unread_claimed.timed.ts"] = FILES["bench_idle_claimed.timed.ts"] + "const open = `never closed;\n"
RUNNER = """import json, os, sys
mode, result, log = sys.argv[1:4]
text = sys.stdin.read()
payload = next(json.loads(line) for line in text.splitlines() if line.startswith("{"))
with open(log, "a") as stream:
    stream.write(json.dumps({"mode": mode, "payload": payload, "prompt": text,
                             # What the program for a designer's drafts is told of the project, where the workspace has it.
                             "settings": json.load(open(".nanolize/check_vitest.json")) if os.path.exists(".nanolize/check_vitest.json") else None,
                             # The earlier files of the leaf that this session starts from, as its workspace holds them.
                             "started_from": {path: open(path).read() for path in payload.get("earlier_files", [])}}) + "\\n")
directory = payload.get("directory", "")
FILES = %(files)r
def bench(name, **more):
    return {"path": directory + name, "content": FILES[name], "kind": "time", **more}
def left(name):
    os.makedirs(directory, exist_ok=True)
    with open(directory + name, "w") as stream:
        stream.write(FILES[name])
    return {"path": directory + name, "kind": "time"}
TEST = {"path": directory + "table.test.ts", "content": %(test)r, "features": [], "knowledge_ids": []}
def ran(entry):
    # The program for a designer's drafts, run as the instructions say on the benchmark file the session left and
    # on a test file beside it. What it printed is logged, without its last line, and the test file is taken out.
    import subprocess
    with open(TEST["path"], "w") as stream:
        stream.write(TEST["content"])
    done = subprocess.run([sys.executable, "-I", ".nanolize/check_vitest.py", entry["path"], TEST["path"]], capture_output=True, text=True)
    os.remove(TEST["path"])
    with open(log, "a") as stream:
        stream.write(json.dumps({"mode": "program", "exit": done.returncode, "printed": done.stdout.splitlines()[:-1],
                                 "errors": done.stderr}) + "\\n")
    return entry
given = [item["id"] for item in (payload.get("performance") or {}).get("claims", [])]
answer = {
    "bench": lambda: {"tests": [], "performance": [bench("bench_table.timed.ts")]},
    "both": lambda: {"tests": [TEST], "performance": [bench("bench_table.timed.ts")]},
    "plain": lambda: {"tests": [TEST]},
    # The file is left in the workspace and listed without its text.
    "left": lambda: {"tests": [], "performance": [left("bench_table.timed.ts")]},
    # The same from a designer that runs the program for its drafts on the file before it answers.
    "checked": lambda: {"tests": [], "performance": [ran(left("bench_table.timed.ts"))]},
    "jest": lambda: {"tests": [], "performance": [bench("bench_table.timed.js"), bench("bench_table.timed.ts")]},
    "borrows": lambda: {"tests": [dict(TEST, content=%(borrows)r)], **({"performance": [bench("bench_table.timed.ts")]}
                                                                        if "performance" in payload else {})},
    # The same test file from a designer that writes no benchmark file and says that nothing is worth timing.
    "borrows_and_declines": lambda: {"tests": [dict(TEST, content=%(borrows)r)],
                                     **({"performance": [], "performance_none": "It only holds a table."}
                                        if "performance" in payload else {})},
    "hidden": lambda: {"tests": [], "performance": [bench("bench_table.timed.ts"), bench("bench_hidden.timed.ts")]},
    # bench_lookup names its claim in its comment; the entry names the claim of bench_idle.
    "claimed": lambda: {"tests": [], "performance": [bench("bench_claimed.timed.ts",
                                                           claims=[{"function": "bench_idle", "claim": given[-1]}])]},
    "unclaimed": lambda: {"tests": [], "performance": [bench("bench_table.timed.ts", claims=[])]},
    # Of a leaf whose files stand beside its source: the benchmark file left in the workspace, in the payload's
    # directory, and listed without its text; the same with its text; and the test file with it.
    "beside_left": lambda: {"tests": [], "performance": [left("bench_beside.timed.ts")]},
    "beside": lambda: {"tests": [], "performance": [bench("bench_beside.timed.ts")]},
    # Of a job that measures what the project declares: the claims' file, left there and listed without its text.
    "beside_claimed": lambda: {"tests": [], "performance": [dict(left("bench_beside_claimed.timed.ts"),
                                                                 claims=[{"function": "bench_idle", "claim": given[-1]}])]},
    "beside_idle": lambda: {"tests": [], "performance": [left("bench_idle.timed.ts")]},
    "beside_both": lambda: {"tests": [dict(TEST, content=%(beside)r)], "performance": [left("bench_beside.timed.ts")]},
    # The file such a session would have left in the usual directory, whatever its payload's directory is.
    "usual_left": lambda: {"tests": [], "performance": [dict(left("bench_beside.timed.ts"), path=%(usual)r + "bench_beside.timed.ts")]},
    # Of a job that measures what the project declares: the file's one function names its claim in its comment
    # alone, and the answer says why the claim that no file measures cannot be measured.
    "declines": lambda: {"tests": [], "performance": [bench("bench_idle_claimed.timed.ts", claims=[])],
                         "performance_none": "The other statement needs data the tree does not hold."},
    "declines_beside_criterion": lambda: {"tests": [], "performance": [bench("bench_lookup_claimed.timed.ts", claims=[])],
                                          "performance_none": "The other statement needs data the tree does not hold."},
    # The same answer with a file whose text is not read to its end, the claim named in its comment alone or by the entry.
    "declines_unread": lambda: {"tests": [], "performance": [bench("bench_unread_claimed.timed.ts", claims=[])],
                                "performance_none": "The other statement needs data the tree does not hold."},
    "declines_unread_named": lambda: {"tests": [], "performance": [bench("bench_unread_claimed.timed.ts", claims=[
                                          {"function": "bench_idle", "claim": "claim-1"}])],
                                      "performance_none": "The other statement needs data the tree does not hold."},
    "accept": lambda: {"verdicts": [{"path": test["path"], "accept": True, "reason": "checked"} for test in payload["tests"]]},
    "veto": lambda: {"verdicts": [{"path": test["path"], "accept": False, "reason": "It times nothing of the claim."}
                                  for test in payload["tests"]]},
}[mode]()
open(result, "w").write(json.dumps(answer))
"""
TRIED = []


def trial(tree, plan, files, chosen, policy, deadline, snapshot=None):
    """The kernel's trial, scripted: every function is a criterion but bench_idle. What it was handed is kept
    (TRIED), and it gives back the fields the kernel's own answer has and nothing a file was handed besides."""
    TRIED.append([dict(item) for item in files])

    def case(function):
        timed = {"function": function["name"], "measures": function["measures"], "calls": 12, "original_seconds": 0.01,
                 "noise_percent": 2.0, "allowed_percent": 20, "widened": False,
                 **({"claim": function["claim"]} if "claim" in function else {})}
        return ({**timed, "criterion": False, "reason": "slowdown_not_detected", "slowed_percent": 4.0}
                if function["name"] == "bench_idle" else {**timed, "criterion": True, "slowed_percent": 80.0})
    return {"files": [{"path": item["path"], "capability": item["capability"], "check": item["check"], "functions": item["functions"],
                       **({"device": item["device"]} if "device" in item else {}),
                       "reason": None, "cases": [case(function) for function in item["functions"]]} for item in files],
            "place": {"kind": "local", "node": {"machine": "x"}}, "seconds": 1.5}


class Designing(unittest.TestCase):
    """The repository of the vitest design tests (a TypeScript project of two leaves, a stand-in for node with
    vitest) with a designer that also writes benchmark files, and the trial scripted."""
    fixture = vitest_design.VitestDesignTests

    def setUp(self):
        self.fixture.setUp(self)
        good = getattr(sys.modules[self.fixture.__module__], "GOOD")
        (self.root.parent / "runner.py").write_text(RUNNER % {"files": FILES, "test": good, "borrows": BORROWS, "usual": FOLDER,
                                                              "beside": good.replace("../../../src/extra.js", "../../extra.js")})
        TRIED.clear()
        for name, stand_in in (("trial", trial), ("explained", lambda case, chosen, claimed=False: case["function"] + ": " + case["reason"])):
            patcher = patch.object(performance, name, stand_in)
            patcher.start()
            self.addCleanup(patcher.stop)

    def runner(self, mode):
        return effort_runner.normalize_runner_config({"runner_argv": [
            sys.executable, "-B", str(self.root.parent / "runner.py"), mode, "{result_path}", str(self.log)]})

    def design(self, mode, reviewer=None, covered=("extra",), on=True, chosen=SETTINGS, measure=("extra",), one="usual",
               targets=("extra",), rounds=1, **more):
        """``one``: the design's one command for a designed test file (the fixture's unless given; None: none)."""
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.measured = {}
        one = self.template if one == "usual" else one
        return leaf_test_design.design_tests(
            self.tree, base, plan_capabilities(self.tree, self.manifest, excluded=[]), list(targets), validate_policy(POLICY),
            leaf_test_design._template(one) if one is not None else None, directory, identity, self.runner(mode),
            reviewer and self.runner(reviewer),
            rounds, time.time() + 3000, covered=list(covered),
            **({"performance": chosen, "measure": list(measure), "measured": self.measured} if on else {}), **more)

    def logged(self, mode=None):
        return [item for item in map(json.loads, self.log.read_text().splitlines()) if mode in (None, item["mode"])]


class NodeDesignTests(Designing):
    def test_a_typescript_leaf_is_asked_for_benchmark_files_of_its_test_runner_and_its_file_is_kept_with_its_language(self):
        accepted, rejected, failures, head = self.design("bench")
        self.assertEqual((accepted, rejected, failures), ([], [], []))
        entry, = self.measured["files"]
        path = FOLDER + "bench_table.timed.ts"
        self.assertEqual((entry["path"], entry["kind"], entry["capability"], entry["content"], entry["language"]),
                         (path, "time", "extra", BENCH, "node"))
        # Its check is the one command for a designed test file with the benchmark file in the file's place.
        self.assertEqual(entry["check"]["argv"], [word.replace("{test_file}", path) for word in self.template["argv"]])
        self.assertEqual((entry["check"]["inputs"], entry["check"]["compare"]), ([path], "exit"))
        self.assertTrue(entry["check"]["name"].startswith("performance-extra-"))
        self.assertEqual([(case["function"], case["criterion"], case["measures"]) for case in entry["cases"]], [
            ("bench_lookup", True, "Reads the two entries of the table for each of a thousand codes."),
            ("bench_idle", False, "Reads one entry of the table.")])
        self.assertEqual((self.tree / path).read_text(), BENCH)  # committed where the designed tests are
        # The trial was handed the file with its language: nothing in the words of its check says its generator.
        handed, = TRIED[0]
        self.assertEqual((handed["path"], handed["language"], sorted(handed)),
                         (path, "node", ["capability", "check", "functions", "language", "path"]))
        self.assertIs(benchmark_generators.for_file(handed), benchmark_generators.of(languages.NODE))
        # The session: asked for performance files alone, told what a benchmark file of its test runner is.
        asked, = self.logged("bench")
        self.assertEqual((asked["payload"]["wanted"], asked["payload"]["performance"]), ("performance", {
            "tolerance_percent": 20, "min_seconds": 0.001, "max_seconds": 5.0, "language": "node",
            "file": es_bench.file_name("<name>"), "runner": "vitest"}))
        for words in ("Performance acceptance is on for this job, leaf by leaf",
                      "It exports functions named bench_<name> that take no parameter, or one named data",
                      "is a TypeScript module named " + es_bench.file_name("<name>") + " in the payload's directory",
                      "the rewritten project may be at most 20% slower", "An answer lists at most 3 of them"):
            self.assertIn(words, asked["prompt"])
        for words in ("for the claims of the payload's performance.claims", "bench_<name>.py", "A count file is an ordinary pytest file",
                      "plain JavaScript file"):
            self.assertNotIn(words, asked["prompt"])
        # The job's record of the design names the file's language beside its counts.
        record, _ = execution._performance_designed(self.measured, {})
        self.assertEqual(record["performance"], [{"path": path, "capability": "extra", "kind": "time", "check": entry["check"]["name"],
                                                  "functions": 2, "criteria": 1, "language": "node"}])

    def test_a_session_that_is_not_asked_for_performance_files_reads_nothing_of_them(self):
        accepted, rejected, failures, _ = self.design("plain", covered=(), on=False)
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([FOLDER + "table.test.ts"], [], []))
        asked, = self.logged("plain")
        self.assertNotIn("performance", asked["payload"])
        self.assertNotIn("Performance acceptance is on", asked["prompt"])
        self.assertEqual(TRIED, [])
        # The instructions alone: a design of vitest files reads the paragraphs only for a leaf whose benchmark
        # files are the Node generator's, and a Python designer's are what they were.
        chosen = performance.normalize(True)
        self.assertNotIn("bench_<name>", leaf_test_design._designer_prompt(45, kind="node", performance=chosen))
        told = leaf_test_design._designer_prompt(45, kind="node", performance=chosen, benchmarks="node")
        self.assertIn("exports functions named bench_<name>", told)
        self.assertEqual(leaf_test_design._designer_prompt(45, performance=chosen, benchmarks=None),
                         leaf_test_design._designer_prompt(45, performance=chosen))

    def test_a_file_that_is_listed_without_its_text_is_read_from_the_workspace(self):
        self.assertEqual(self.design("left")[1:3], ([], []))
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["content"]), (FOLDER + "bench_table.timed.ts", BENCH))

    def test_a_test_file_that_imports_from_a_benchmark_file_is_refused_where_benchmark_files_are_asked_for(self):
        accepted, rejected, failures, _ = self.design("borrows", covered=())
        self.assertEqual(accepted, [])
        self.assertEqual([(item["path"], item["reasons"]) for item in rejected],
                         [(FOLDER + "table.test.ts", ["imports_benchmark_file", "imports: ./bench_table.timed"])])
        self.assertEqual([entry["path"] for entry in self.measured["files"]], [FOLDER + "bench_table.timed.ts"])
        # A leaf that is asked for no benchmark file is held to what it was: the rule is no part of its gate.
        self.log.unlink()
        accepted, rejected, _, _ = self.design("borrows", covered=(), on=False)
        self.assertEqual(([test["path"] for test in accepted], rejected), ([FOLDER + "table.test.ts"], []))
        # Nor is it of a leaf beside the job's benchmark targets: another leaf is asked for them, this one is not.
        self.log.unlink()
        accepted, rejected, _, _ = self.design("borrows", covered=(), measure=["core"])
        self.assertEqual(([test["path"] for test in accepted], rejected), ([FOLDER + "table.test.ts"], []))
        self.assertNotIn("performance", self.logged("borrows")[0]["payload"])

    def test_the_program_for_drafts_does_not_call_a_valid_benchmark_file_misnamed(self):
        # A session that is asked for benchmark files is told to run the program for its drafts on every file and
        # to correct what it names. The program holds the rules of a test file, and said of a valid benchmark
        # file that a designed file is named <name>.test.ts. The design tells it how a benchmark file of the
        # leaf is named: it holds such a file to what a benchmark file shares with a test file, says what it
        # does not check of one, and reads the test file beside it as before.
        self.assertEqual(self.design("checked")[1:3], ([], []))
        bench = FOLDER + "bench_table.timed.ts"
        self.assertEqual([entry["path"] for entry in self.measured["files"]], [bench])
        asked, = self.logged("checked")
        self.assertEqual(asked["settings"]["benchmark"], es_bench.pattern())
        ran, = self.logged("program")
        self.assertEqual((ran["exit"], ran["errors"], ran["printed"]), (0, "", [
            bench + ": passes the rules before a run",
            "    (not checked here, of a benchmark file: that it exports a bench_ function and how many it may hold, the form "
            "of its bench_ and setup_ functions, the comment above each bench_ function, the claim each measures where the "
            "payload gives claims, and that it defines no test and takes nothing else from the test runner)",
            FOLDER + "table.test.ts: passes the rules before a run"]))
        # A leaf that is asked for no benchmark file has none: the program is told of no such name.
        self.log.unlink()
        self.design("plain", covered=(), measure=["core"])
        asked, = self.logged("plain")
        self.assertEqual((asked["settings"]["directory"], "benchmark" in asked["settings"]), (FOLDER, False))

    def test_every_session_of_the_leaf_whose_test_files_are_held_to_the_rule_reads_it(self):
        # The gate knows a benchmark file of ES modules by its name and holds every test file of a leaf that is
        # asked for such files to the rule, also in a round that asks the leaf for none and holds none of it:
        # here the designer declines to measure the leaf in round 1, and round 2 asks for tests alone. Its
        # file is refused there as in round 1, and its session had read the rule: the paragraph for a session
        # that is not asked for performance files, where round 1 read it in the instructions for those files.
        # It is the paragraph of a leaf of ES modules, whole and once, which says what this gate takes for a
        # benchmark file (any file of the name, wherever it stands and whether or not it is there); the
        # paragraph of a pytest leaf says the reverse (a file of the payload's directory whose name begins
        # with bench_), names a file that may lie in the workspace, which this session cannot meet after its
        # leaf declined, and names scenario files, which this leaf is not offered.
        from nanolize import prompts
        rule, of_pytest = prompts.text("test_designer.benchmark_files.node"), prompts.text("test_designer.benchmark_files")
        self.assertEqual(rule, (
            "No test file of your answer may import from a benchmark file, which in this design is any file named "
            "bench_<name>.timed.ts or bench_<name>.timed.js, wherever it stands and whether or not it is there. A benchmark "
            "file is timed in a run of its own and can be refused alone, so a test file that takes a helper from one is "
            "refused before it runs (imports_benchmark_file). Give each file its own helpers."))
        accepted, rejected, failures, _ = self.design("borrows_and_declines", covered=(), rounds=2)
        self.assertEqual((accepted, failures, self.measured["files"]), ([], [], []))
        self.assertEqual([(item["round"], item["path"], item["reasons"]) for item in rejected],
                         [(number, FOLDER + "table.test.ts", ["imports_benchmark_file", "imports: ./bench_table.timed"])
                          for number in (1, 2)])
        first, second = self.logged("borrows_and_declines")
        self.assertEqual(("performance" in first["payload"], "performance" in second["payload"]), (True, False))
        # (And the program for its drafts is told in both how a benchmark file is named: by the leaf, as the gate is.)
        self.assertEqual([entry["settings"].get("benchmark") for entry in (first, second)], [es_bench.pattern()] * 2)
        self.assertIn("A test file that imports from a benchmark file is refused", first["prompt"])
        self.assertNotIn(rule, first["prompt"])
        self.assertEqual(second["prompt"].count("\n\n" + rule + "\n"), 1)  # the last paragraph before the payload's line
        self.assertNotIn("A test file that imports from a benchmark file is refused", second["prompt"])
        for sentence in of_pytest.split(". ")[:2]:  # nor a sentence of the paragraph a pytest leaf's session reads
            self.assertNotIn(sentence, first["prompt"] + second["prompt"])
        # A leaf that is asked for no benchmark file is held to no such rule (the test above) and reads none.
        self.log.unlink()
        self.design("plain", covered=(), measure=["core"])
        asked, = self.logged("plain")
        self.assertNotIn("benchmark file", asked["prompt"])

    def test_the_reviewer_reads_a_benchmark_file_with_the_leafs_test_files_and_is_told_how(self):
        accepted, rejected, failures, _ = self.design("both", reviewer="accept", covered=())
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([FOLDER + "table.test.ts"], [], []))
        review, = self.logged("accept")  # one review for both files: a benchmark file of ES modules is not set apart
        entries = {Path(test["path"]).name: test for test in review["payload"]["tests"]}
        self.assertEqual(sorted(entries), ["bench_table.timed.ts", "table.test.ts"])
        bench = entries["bench_table.timed.ts"]
        self.assertEqual((bench["language"], bench["performance"], [item["name"] for item in bench["measures"]]),
                         ("node", "time", ["bench_lookup", "bench_idle"]))
        self.assertNotIn("language", entries["table.test.ts"])
        self.assertIn("test_environment", review["payload"])  # told where the files ran, as every such review is
        self.assertIn("A benchmark file whose entry says language node is read otherwise", review["prompt"])
        self.assertNotIn("The files of this review are C++, Rust or Go files", review["prompt"])
        # The paragraph is read only where such a file is among the files, after what holds for every performance file
        # and before the limits of a run, which both sides read from one place: the review of a Python file ends
        # with that paragraph, and this review reads its own paragraph before it and reads the limits once.
        self.assertEqual(leaf_test_design._reviewer_prompt(performance=True, benchmarks=None), leaf_test_design._reviewer_prompt(performance=True))
        self.assertEqual(leaf_test_design._reviewer_prompt(benchmarks="node"), leaf_test_design._reviewer_prompt())
        told = leaf_test_design._reviewer_prompt(performance=True, benchmarks="node")
        every, limits = leaf_test_design._reviewer_prompt(performance=True), leaf_test_design._benchmark_rules()
        self.assertTrue(every.endswith(limits))
        before = every[:-len(limits)]
        self.assertTrue(told.startswith(before))
        self.assertEqual(told[len(before):].count(limits), 1)
        own, _, after = told[len(before):].partition(limits)
        self.assertIn("whose entry says language node", own)
        self.assertNotIn("whose entry says language node", before + after)

    def test_on_a_manifest_with_a_contract_a_benchmark_file_takes_only_the_exports_it_fixes(self):
        contract = [{**node, **({"interface": [graph_contract.es_entry("src/extra.ts", "TABLE", "constant")]}
                                if node["id"] == "extra" else {"surface": "internal"})} for node in self.raw["capabilities"]]
        self.manifest = build_agent_knowledge(self.root, {**self.raw, "capabilities": contract})["manifest"]
        _, rejected, failures, _ = self.design("hidden")
        self.assertEqual(failures, [])
        self.assertEqual([(item["path"], item["reasons"]) for item in rejected], [
            (FOLDER + "bench_hidden.timed.ts", ["outside_external_contract", "not in the external contract: src/extra.ts:HIDDEN"])])
        self.assertEqual([entry["path"] for entry in self.measured["files"]], [FOLDER + "bench_table.timed.ts"])

    def test_a_benchmark_names_its_claim_in_the_answer_or_in_the_comment_above_it(self):
        claims = [claim(1, "extra"), claim(2, "extra")]
        self.assertEqual(self.design("claimed", chosen=settings(*claims), claims={"extra": list(claims)})[1:3], ([], []))
        entry, = self.measured["files"]
        self.assertEqual((entry["language"], entry["device"], [(case["function"], case["claim"]) for case in entry["cases"]]),
                         ("node", "cpu", [("bench_lookup", "claim-1"), ("bench_idle", "claim-2")]))
        # The comment's line names the claim and is no part of the sentence an author is told.
        self.assertEqual(entry["cases"][0]["measures"], "Reads the two entries of the table for each of a thousand codes.")
        self.assertEqual(entry["check"]["env"]["CUDA_VISIBLE_DEVICES"], "")  # a workload of the processor
        record, _ = execution._performance_designed(self.measured, {}, claims=claims)
        self.assertEqual([(row["path"], row["language"], row["device"], row["claims"]) for row in record["performance"]],
                         [(FOLDER + "bench_claimed.timed.ts", "node", "cpu", ["claim-1", "claim-2"])])
        asked, = self.logged("claimed")
        self.assertIn("for the claims of the payload's performance.claims", asked["prompt"])
        self.assertIn("A line claim: <id> in the same comment is no part of the sentence", asked["prompt"])
        self.assertEqual(asked["prompt"].count("claim: <id>"), 1)  # said once, in the paragraph its reviewer reads too
        self.assertNotIn("leaf by leaf", asked["prompt"])
        self.assertEqual([item["id"] for item in asked["payload"]["performance"]["claims"]], ["claim-1", "claim-2"])
        self.assertEqual((asked["payload"]["performance"]["language"], asked["payload"]["performance"]["runner"]), ("node", "vitest"))
        # A file whose functions name no claim, neither way, is refused with their names.
        self.log.unlink()
        _, rejected, _, _ = self.design("unclaimed", chosen=settings(*claims), claims={"extra": list(claims)})
        self.assertEqual([item["reasons"][0] for item in rejected], ["benchmark_without_claim"])
        self.assertIn("bench_lookup, bench_idle", rejected[0]["reasons"][1])

    def test_a_claim_that_only_the_comment_above_a_function_names_is_not_declined_with_the_others(self):
        # The answer says why one claim cannot be measured (performance_none) beside a file whose function names
        # the other claim in the line of its comment alone, as its designer is told it may. The file names that
        # claim: only the claim no file of the answer names is declined. (Read from the answer's entries alone,
        # the file's claim was declined too: the file went back, and nobody was asked for the claim again.)
        claims = [claim(1, "extra"), claim(2, "extra")]
        path, why = FOLDER + "bench_idle_claimed.timed.ts", "The other statement needs data the tree does not hold."
        _, rejected, failures, _ = self.design("declines", chosen=settings(*claims), claims={"extra": list(claims)}, rounds=2)
        self.assertEqual(failures, [])
        # The first round sends the file back (its function did not notice the slowdown, and a round is left).
        self.assertEqual([(item["round"], item["path"], item["reasons"][0]) for item in rejected],
                         [(1, path, "benchmark_not_a_criterion")])
        # The second session is asked for the file's claim alone, with why its function went back.
        self.assertEqual([[(item["id"], item.get("earlier")) for item in asked["payload"]["performance"]["claims"]]
                          for asked in self.logged("declines")],
                         [[("claim-1", None), ("claim-2", None)], [("claim-1", "slowdown_not_detected")]])
        # Its file is kept at the end for the claim it timed, and the other claim alone ends declined.
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], [(case["function"], case["claim"], case["criterion"]) for case in entry["cases"]]),
                         (path, [("bench_idle", "claim-1", False)]))
        self.assertEqual((self.measured["claims"], self.measured["leaves"], self.measured["declined"]),
                         ({"claim-2": "designer_declined"}, {}, {"extra": why}))
        # The same answer with a function that is a criterion, and a review that vetoes every file: the file's
        # claim is open again after the veto, so its designer is asked once more for it, as after any veto. The
        # second file is vetoed too, and the claim ends without an accepted file: it was never declined.
        self.log.unlink()
        path = FOLDER + "bench_lookup_claimed.timed.ts"
        _, rejected, failures, _ = self.design("declines_beside_criterion", reviewer="veto", chosen=settings(*claims),
                                               claims={"extra": list(claims)})
        self.assertEqual(failures, [])
        self.assertEqual([[item["id"] for item in asked["payload"]["performance"]["claims"]]
                          for asked in self.logged("declines_beside_criterion")], [["claim-1", "claim-2"], ["claim-1"]])
        self.assertEqual([(item["round"], item["path"], item["reasons"][0]) for item in rejected],
                         [("review", path, "reviewer_veto")] * 2)
        self.assertEqual((self.measured["files"], self.measured["claims"], self.measured["leaves"]),
                         ([], {"claim-1": "no_accepted_file", "claim-2": "designer_declined"}, {"extra": "no_accepted_file"}))

    def test_a_claim_named_in_a_comment_of_a_file_that_is_not_read_to_its_end_is_not_declined_either(self):
        # The file holds a template that is not closed, so no function is read in it and it is refused. Its comment
        # names the claim all the same, as its designer was told to write it: the answer's performance_none does
        # not decline that claim, and the leaf is asked again for it, as it is where the answer's entry names the
        # claim. (Read with its functions alone, the file named no claim: the claim was declined with the other.)
        claims = [claim(1, "extra"), claim(2, "extra")]
        path = FOLDER + "bench_unread_claimed.timed.ts"
        self.assertIsNone(benchmark_generators.of(languages.NODE).benchmarks({"content": FILES["bench_unread_claimed.timed.ts"],
                                                                             "language": "node", "path": path}))

        def ended(mode):
            if self.log.exists():
                self.log.unlink()
            _, rejected, failures, _ = self.design(mode, chosen=settings(*claims), claims={"extra": list(claims)}, rounds=2)
            return ([(item["round"], item["path"], item["reasons"][0]) for item in rejected], failures,
                    [[(item["id"], item.get("earlier")) for item in asked["payload"]["performance"]["claims"]] for asked in self.logged(mode)],
                    self.measured["files"], self.measured["claims"], self.measured["leaves"])
        # Both rounds refuse the file; the second session is asked for its claim alone; the other claim alone is declined.
        expected = ([(1, path, "does_not_parse"), (2, path, "does_not_parse")], [],
                    [[("claim-1", None), ("claim-2", None)], [("claim-1", None)]], [],
                    {"claim-1": "no_accepted_file", "claim-2": "designer_declined"}, {"extra": "no_accepted_file"})
        self.assertEqual(ended("declines_unread_named"), expected)
        self.assertEqual(ended("declines_unread"), expected)  # the comment alone
        # A line above nothing names no claim in a file whose functions are read.
        self.assertEqual(leaf_test_design._claim_lines({"content": "// claim: claim-2\n\n" + FILES["bench_idle_claimed.timed.ts"],
                                                        "language": "node", "claims": [], "path": path}), [])


    def test_a_job_of_typescript_leaves_with_a_vitest_command_is_not_refused_for_a_python_interpreter(self):
        session = [sys.executable, "designer.py", "{result_path}"]
        config = {"runner_argv": [sys.executable, "runner.py"], "performance": SETTINGS}
        vitest = {"name": "vitest", "capabilities": ["core"], "compare": "exit",
                  "argv": [str(self.node), "vitest.mjs", "run", "--reporter=junit", "--outputFile={junit_path}"]}

        def refusal(checks, **policy):
            manifest = build_agent_knowledge(self.root, {**self.raw, "checks": checks})["manifest"]
            plan = plan_capabilities(self.root, manifest, excluded=[])
            found = leaf_test_design.performance_targets(plan, validate_policy({**POLICY, **policy}))
            return found, execution._unconfigured_performance(config, plan, validate_policy({**POLICY, "runner_argv": session, **policy}))
        # A retained check starts vitest: both leaves are targets of the Node generator, the command is there, and
        # nothing asks it to start a Python interpreter.
        found, refused = refusal([*self.raw["checks"], vitest])
        self.assertEqual((found, found.languages, refused), ((["core", "extra"], {}), {"core": "node", "extra": "node"}, None))
        # The owner's own command for Jest serves the same.
        self.assertEqual(refusal(self.raw["checks"], test_template=jest_design.JEST)[1], None)
        # What the designers need is still asked: a runner for their sessions.
        manifest = build_agent_knowledge(self.root, {**self.raw, "checks": [*self.raw["checks"], vitest]})["manifest"]
        self.assertIn("have no runner", execution._unconfigured_performance(
            config, plan_capabilities(self.root, manifest, excluded=[]), validate_policy(POLICY)))
        # No command of the job starts vitest or Jest: no leaf is a target, each with its reason, and such a job is
        # held to a command as a job without targets always was.
        found, refused = refusal(self.raw["checks"])
        self.assertEqual(found, ([], {"core": "no_node_test_runner", "extra": "no_node_test_runner"}))
        self.assertIn("nothing says how to run one designed file", refused)


class PlacedTests(Designing):
    """A TypeScript leaf of a project whose test runner collects only below src/: its designed files stand in
    a directory beside its source (leaf_test_design.places), and its benchmark file with them. (Before, a
    benchmark file was looked for, and held to, the directory under tests/ whatever the leaf's place: the
    session wrote where its payload told it to, and its file was answered as no content, in every round.)"""

    def setUp(self):
        super().setUp()
        self.fixture.commit(self, {"vitest.include": "src/\n"})
        self.path = PLACE + "extra/bench_beside.timed.ts"

    def placed(self, mode, **more):
        found = {}
        return (*self.design(mode, placed=found, **more), found)

    def test_a_benchmark_file_left_at_the_leafs_place_is_read_tried_and_kept_there(self):
        accepted, rejected, failures, head, found = self.placed("beside_left")
        self.assertEqual((accepted, rejected, failures, found), ([], [], [], {"extra": PLACE}))
        asked, = self.logged("beside_left")
        self.assertEqual(asked["payload"]["directory"], PLACE + "extra/")  # where its session was told to write
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["kind"], entry["capability"], entry["content"], entry["language"]),
                         (self.path, "time", "extra", BESIDE, "node"))
        # Tried there: the check names the file at its place, and the trial was handed that path. The test
        # file of a run is written beside it (es_bench.place), where the project's runner collects.
        self.assertEqual(entry["check"]["argv"], [word.replace("{test_file}", self.path) for word in self.template["argv"]])
        self.assertEqual(entry["check"]["inputs"], [self.path])
        self.assertEqual([item["path"] for item in TRIED[0]], [self.path])
        self.assertEqual(es_bench.runner_file(self.path, es_bench.form_of(self.template)), PLACE + "extra/bench_beside.timed.test.ts")
        # Kept there: committed on the original at that path, and nothing under the usual directory.
        self.assertEqual((self.tree / self.path).read_text(), BESIDE)
        shown = subprocess.run(["git", "show", head + ":" + self.path], cwd=self.tree, capture_output=True, text=True)
        self.assertEqual((shown.returncode, shown.stdout), (0, BESIDE))
        self.assertFalse((self.tree / "tests").exists())
        # And the verifier's as a designed test there is, by every reader that goes by what a file is: a test
        # in the snapshot (what a seal freezes: rewrite.protected_files), named to no author, no source of
        # the plan and none of the size that is measured, and no file of a check that only names its directory.
        files = collect_snapshot(self.tree)["files"]
        self.assertEqual((files[self.path]["kind"], classify(self.path)), ("test", "test"))
        self.assertEqual(rewrite.verifier_paths([self.path, "package.json"], files), ["package.json"])
        plan = plan_capabilities(self.tree, self.manifest, excluded=[])
        self.assertNotIn(self.path, plan["inventory"])
        self.assertIn(self.path, plan["size_measurement"]["excluded_files"])
        self.assertFalse(any(self.path in (node.get("files") or ()) for node in plan["capabilities"]))
        self.assertTrue(leaf_assignment.performance_file(self.path))

    def test_the_benchmark_file_of_a_declared_claim_is_read_and_kept_at_the_leafs_place(self):
        # A job that measures what the project declares: the file of the leaf's claims, left in the workspace
        # at the leaf's place, is accepted for them, and the job's record names it there.
        claims = [claim(1, "extra"), claim(2, "extra")]
        _, rejected, failures, _, found = self.placed("beside_claimed", chosen=settings(*claims), claims={"extra": list(claims)})
        self.assertEqual((rejected, failures, found), ([], [], {"extra": PLACE}))
        path = PLACE + "extra/bench_beside_claimed.timed.ts"
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["device"], [(case["function"], case["claim"]) for case in entry["cases"]]),
                         (path, "cpu", [("bench_lookup", "claim-1"), ("bench_idle", "claim-2")]))
        record, _ = execution._performance_designed(self.measured, {}, claims=claims)
        self.assertEqual([(row["path"], row["language"], row["claims"]) for row in record["performance"]],
                         [(path, "node", ["claim-1", "claim-2"])])

    def test_the_file_is_held_to_the_leafs_place_with_its_text_or_without(self):
        # With its text in the answer: the gate holds the path to the leaf's directory at its place.
        self.assertEqual(self.placed("beside")[1:3], ([], []))
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["content"]), (self.path, BESIDE))
        # Beside the leaf's test file, one answer: both stand in the one directory.
        accepted, rejected, failures, _, _ = self.placed("beside_both", covered=())
        self.assertEqual(([test["path"] for test in accepted], rejected, failures), ([PLACE + "extra/table.test.ts"], [], []))
        self.assertEqual([item["path"] for item in self.measured["files"]], [self.path])
        # A file in the usual directory is none of a leaf that stands elsewhere, as its test file is none there.
        _, rejected, _, _, _ = self.placed("usual_left")
        self.assertEqual([(item["path"], item["reasons"], item["performance"]) for item in rejected],
                         [(FOLDER + "bench_beside.timed.ts", list(leaf_test_design.NO_CONTENT), "time")])
        self.assertEqual(self.measured["files"], [])

    def test_a_refused_benchmark_file_at_the_leafs_place_is_what_the_next_session_starts_from(self):
        path = PLACE + "extra/bench_idle.timed.ts"
        _, rejected, _, _, _ = self.placed("beside_idle", rounds=2)
        self.assertEqual([(item["round"], item["path"], item["reasons"][0]) for item in rejected][:1],
                         [(1, path, "no_performance_criterion")])
        first, second = self.logged("beside_idle")
        self.assertNotIn("earlier_files", first["payload"])
        self.assertEqual((second["payload"]["earlier_files"], second["started_from"]), ([path], {path: FILES["bench_idle.timed.ts"]}))

    def test_a_project_that_collects_the_usual_directory_is_as_it_was(self):
        self.fixture.commit(self, {"vitest.include": "tests/\n"})
        accepted, rejected, failures, _, found = self.placed("left")
        self.assertEqual((accepted, rejected, failures, found), ([], [], [], {}))
        entry, = self.measured["files"]
        self.assertEqual((entry["path"], entry["content"]), (FOLDER + "bench_table.timed.ts", BENCH))
        # And a file beside the source is none of a leaf whose files stand in the usual directory.
        (self.root.parent / "runner.py").write_text(
            (self.root.parent / "runner.py").read_text().replace('directory = payload.get("directory", "")',
                                                                 'directory = %r' % (PLACE + "extra/")))
        _, rejected, _, _, found = self.placed("beside_left")
        self.assertEqual(([(item["path"], item["reasons"]) for item in rejected], found),
                         ([(self.path, list(leaf_test_design.NO_CONTENT))], {}))

    def test_the_rules_of_a_path_take_the_place(self):
        row, record = benchmark_generators.of(languages.NODE), es_benchmarks.record(self.template)
        for path, place, expected in (
                (self.path, PLACE, True), (self.path, None, False), (self.path, "src/other/nanolize_contracts/", False),
                (FOLDER + "bench_beside.timed.ts", None, True), (FOLDER + "bench_beside.timed.ts", PLACE, False),
                (PLACE + "extra/deep/bench_beside.timed.ts", PLACE, False), (PLACE + "core/bench_beside.timed.ts", PLACE, False),
                (PLACE + "extra/bench_beside.timed.js", PLACE, False), (PLACE + "extra/table.test.ts", PLACE, False)):
            with self.subTest(path=path, place=place):
                self.assertEqual(row.is_file(path, "extra", "node", record, place), expected)
        self.assertTrue(row.is_file(PLACE + "extra/bench_beside.timed.js", "extra", "node", None, PLACE))  # no record: either runner's name
        # The gate, with a tree that holds nothing at the path.
        with tempfile.TemporaryDirectory() as tree:
            test = {"path": self.path, "kind": "time", "content": BESIDE, "language": "node"}
            self.assertEqual(leaf_test_design._performance_reasons(test, "extra", Path(tree), set(), record=record, place=PLACE), [])
            self.assertEqual(leaf_test_design._performance_reasons(test, "extra", Path(tree), set(), record=record),
                             ["invalid_or_taken_path"])
            self.assertEqual(leaf_test_design._performance_reasons(test, "extra", Path(tree), {self.path}, record=record, place=PLACE),
                             ["invalid_or_taken_path"])
            # The files of a leaf's earlier answers that a session starts from again: a refused benchmark file
            # at the leaf's place is one, and one in the usual directory is none of such a leaf.
            refused = {self.path: (1, BESIDE), FOLDER + "bench_beside.timed.ts": (1, BENCH)}
            spoken = set(refused)
            self.assertEqual(leaf_test_design._earlier_files(tree, "extra", refused, spoken, ["bench"], timed="node", place=PLACE),
                             {self.path: BESIDE})
            self.assertEqual(leaf_test_design._earlier_files(tree, "extra", refused, spoken, ["bench"], timed="node"),
                             {FOLDER + "bench_beside.timed.ts": BENCH})
            self.assertEqual(leaf_test_design._earlier_files(tree, "extra", refused, spoken, ["test"], timed="node", place=PLACE), {})

    def test_a_placed_benchmark_file_is_a_test_by_its_directory_and_name_alone(self):
        for path, expected in (
                (self.path, True), (PLACE + "extra/bench_beside.timed.js", True), ("nanolize_contracts/extra/bench_a.timed.ts", True),
                ("src/domain/nanolize_contracts/leaf_1a2b/bench_a.timed.ts", True),
                # Not directly in a leaf's directory of such a place, not a benchmark file of an ES module by
                # its name, or in a directory that only resembles one: source, as any file of the project.
                (PLACE + "bench_beside.timed.ts", False), (PLACE + "extra/deep/bench_beside.timed.ts", False),
                (PLACE + "extra/helper.ts", False), (PLACE + "extra/bench_beside.ts", False), (PLACE + "Extra/bench_beside.timed.ts", False),
                (PLACE + "extra/bench_core.cpp", False), (PLACE + "extra/bench_core.py", False),
                ("src/nanolize_contracts_old/extra/bench_beside.timed.ts", False), ("src/extra/bench_beside.timed.ts", False)):
            with self.subTest(path=path):
                self.assertEqual(repository.designed_benchmark(path), expected)
                self.assertEqual(classify(path), "test" if expected else "source")
                self.assertEqual(leaf_assignment.performance_file(path), expected)
        # Under tests/ every file is a test by the directory, as it was, and the performance files there are
        # what they were.
        for path in (FOLDER + "bench_table.timed.ts", FOLDER + "bench_core.cpp", FOLDER + "bench_core.py", FOLDER + "count_core.py"):
            self.assertEqual((classify(path), leaf_assignment.performance_file(path)), ("test", True))
        self.assertFalse(leaf_assignment.performance_file(FOLDER + "helper.ts"))

    def test_a_check_of_the_project_that_names_the_directory_is_not_given_the_placed_benchmark_file(self):
        # A check of the leaf that declares its source directory as input and whose own test file imports
        # nothing of the leaf: no test source of it imports the leaf's modules, and the audit says so. The
        # benchmark file a design committed beside that source imports the leaf's module. (Taken for a file
        # of the check, it gave the check the evidence its own test lacks, and the note was gone.)
        placed = "src/extra/nanolize_contracts/extra/bench_plugin.timed.ts"
        bench = "import * as plugin from '../../plugin'\n\n// Reads the plugin once.\nexport function bench_plugin() { return plugin }\n"
        manifest = {**mapping.CheckMappingTests.MANIFEST, "checks": [
            {**check, **({"inputs": ["src/extra"]} if check["name"] == "extra-test" else {})}
            for check in mapping.CheckMappingTests.MANIFEST["checks"]]}

        def evidence(files):
            root = mapping.tree(self, files)
            plan = plan_capabilities(root, manifest, excluded=[])
            self.assertNotIn(placed, plan["inventory"])
            info, issues = leaf_assignment.static_evidence(root, plan, {item["name"]: item for item in plan["manifest"]["checks"]},
                                                           {"provenance_ref": None}, {"core", "render", "extra", "tools"})
            return info["extra-test"], sorted(issue["code"] for issue in issues if issue["check"] == "extra-test")
        without = evidence(mapping.CheckMappingTests.FILES)
        self.assertEqual(without, ({"static_capabilities": [], "provenance": "unknown",
                                    "mapping_warnings": ["mapping_without_static_evidence"]}, ["mapping_without_static_evidence"]))
        self.assertEqual(evidence({**mapping.CheckMappingTests.FILES, placed: bench}), without)


class OwnCommandTests(Designing):
    """A leaf of TypeScript source that is asked with a command of its own, as in a selection that holds Python
    source: beside a one command that runs pytest files, and without any one command."""
    PYTEST = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"]}

    def test_the_benchmark_file_of_such_a_leaf_is_named_and_run_by_its_own_command(self):
        path = FOLDER + "bench_table.timed.ts"
        for one in (self.PYTEST, None):
            with self.subTest(one=one):
                own = {"extra": leaf_test_design._template(self.template)}
                self.assertEqual(self.design("bench", one=one, own=own)[1:3], ([], []))
                entry, = self.measured["files"]
                # The file has the name of its own command's test runner, its language, and that command as its
                # check, with the file where the test file is named: nothing of the one command.
                self.assertEqual((entry["path"], entry["language"], entry["capability"]), (path, "node", "extra"))
                self.assertEqual(entry["check"]["argv"], [word.replace("{test_file}", path) for word in self.template["argv"]])
                handed, = TRIED[-1]
                self.assertEqual((handed["path"], handed["language"], handed["check"]["argv"]), (path, "node", entry["check"]["argv"]))
                asked, = self.logged("bench")
                self.assertEqual((asked["payload"]["performance"]["language"], asked["payload"]["performance"]["file"],
                                  asked["payload"]["performance"]["runner"], asked["payload"]["test_environment"]["argv"]),
                                 ("node", es_bench.file_name("<name>"), "vitest", self.template["argv"]))
                self.assertIn("It exports functions named bench_<name> that take no parameter, or one named data", asked["prompt"])
                self.assertNotIn("bench_<name>.py", asked["prompt"])
                self.log.unlink()
        # A leaf without a command of its own needs the one command for its performance files, as for its tests:
        # also one that is asked for performance files alone.
        for asked in ({}, {"targets": (), "covered": ()}):
            with self.assertRaisesRegex(ValueError, "not of a compiled language and has no command of its own"):
                self.design("bench", one=None, **asked)
        # Under a one command that starts neither vitest nor Jest, a leaf without its own is none of this row's (the
        # job names no such target: es_measured); with its own it is, whatever the one command starts.
        self.assertFalse(leaf_test_design.es_measured({}, {}, "extra", (True, {}, self.PYTEST)))
        self.assertTrue(leaf_test_design.es_measured({}, {}, "extra", (True, {"extra": self.template}, self.PYTEST)))
        self.assertTrue(leaf_test_design.es_measured({}, {}, "extra", (True, {"extra": self.template}, None)))
        self.assertFalse(leaf_test_design.es_measured({}, {}, "extra", (False, {"extra": self.template}, None)))


class JobStepTests(unittest.TestCase):
    """The job's side for a selection that holds Python source and a leaf of TypeScript source: what the submission
    asks, and what the design step hands the design, with a stand-in for the design itself."""
    NODE_CHECK, TEMPLATE, PYTEST = per_leaf.CommandTests.NODE_CHECK, per_leaf.CommandTests.TEMPLATE, per_leaf.CommandTests.PYTEST
    LEAVES = per_leaf.CommandTests.LEAVES[:2]  # "py" and "ts"

    def plan(self, checks):
        plan = {**per_leaf.CommandTests.plan(self, checks, self.LEAVES), "git_head": "0" * 40}
        plan["manifest"]["knowledge"] = {}
        return plan

    def step(self, checks, missing=(), installed=True, claims=None, **policy):
        """(What the design was handed, or None where it was not called; the call's record; the events' codes.)
        What the design was handed says, under ``contract``, what the job's contract was then written with: each
        leaf's reason, and under scope "declared" (``claims``: the owner's) each claim's."""
        plan = self.plan(checks)
        baseline = {"leaf_coverage": {"missing": list(missing), "valid": [leaf for leaf, _ in self.LEAVES if leaf not in missing],
                                      "why_missing": {leaf: ["no_check"] for leaf in missing}}}
        seen, call, written = {}, {}, []

        def designed(*arguments, **options):
            seen.update(targets=list(arguments[3]), template=arguments[5], own=options.get("own"), measure=options.get("measure"))
            if "claims" in options:  # a design says of each claim it was given how it ended: here, that no file was accepted
                seen["claimed"] = sorted(options["claims"])
                options["measured"]["claims"] = {item["id"]: "no_accepted_file" for items in options["claims"].values() for item in items}
            return [], [], [], None

        def contract(tree, timed, head, place, files, leaves, seconds, **more):
            written.append({"leaves": dict(leaves), **({"claims": {item["id"]: item.get("reason") for item in more["claims"]}}
                                                        if "claims" in more else {})})
            return {}
        with tempfile.TemporaryDirectory() as base:
            if installed:  # the runner the project's check names, where the command for a designed file looks for it
                (Path(base) / "node_modules/vitest").mkdir(parents=True)
                (Path(base) / "node_modules/vitest/vitest.mjs").write_text("")
            config = {"check_validation": validate_policy({"budget_seconds": 60, **policy}), "runner_argv": ["codex"],
                      "job_id": "a" * 32, "created_epoch": time.time(), "job_timeout": 36000,
                      "performance": settings(*claims) if claims is not None else dict(SETTINGS)}
            with patch.object(execution, "_event") as said, patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_validity._lend_built"), \
                    patch.object(performance, "build_contract", contract), patch.object(performance, "write_contract"), \
                    patch("nanolize.leaf_test_design.design_tests", side_effect=designed):
                try:
                    execution._freeze_designed_tests(config, plan, baseline, Path(base), Path(base), call=call)
                except Exception:  # what follows the design with a stand-in tree is not what is shown here
                    pass
        if seen and written:
            seen["contract"] = written[-1]
        return (seen or None), call, [tuple(item.kwargs.get("event_codes") or ()) for item in said.call_args_list]

    def test_the_design_is_asked_for_the_benchmark_files_of_both_leaves_each_with_its_command(self):
        seen, call, _ = self.step([self.PYTEST, self.NODE_CHECK])
        self.assertEqual((seen["measure"], seen["own"]), (["py", "ts"], {"ts": self.TEMPLATE}))
        self.assertEqual(seen["template"]["argv"], ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"])

    def test_without_the_one_command_the_leaf_with_its_own_is_asked_for_its_benchmark_files_all_the_same(self):
        # The Python leaf's benchmark file is started through the one command, which is not there: it gets none in
        # this call. The TypeScript leaf's runs under its own command, as a compiled leaf's is built by its toolkit.
        seen, call, codes = self.step([self.NODE_CHECK])
        self.assertEqual((seen["measure"], seen["template"], seen["own"]), (["ts"], None, {"ts": self.TEMPLATE}))
        self.assertNotIn("reason", call)
        self.assertEqual(seen["contract"]["leaves"], {"py": "design_not_run", "ts": "no_accepted_file"})
        # Under scope "declared" the same of each leaf's claims.
        seen, call, codes = self.step([self.NODE_CHECK], claims=[claim(1, "ts"), claim(2, "py")])
        self.assertEqual((seen["measure"], seen["claimed"], seen["contract"]["claims"]),
                         (["ts"], ["ts"], {"claim-1": "no_accepted_file", "claim-2": "design_not_run"}))
        # And with a test to design for it too.
        seen, call, codes = self.step([self.NODE_CHECK], missing=("py", "ts"))
        self.assertEqual((seen["targets"], seen["measure"], seen["template"]), (["ts"], ["ts"], None))
        self.assertIn(("leaves_designed_with_their_own_command",), codes)

    def test_where_its_runner_is_not_installed_the_leaf_is_asked_for_no_benchmark_file(self):
        # Beside the Python leaf, whose files the one command starts: the design goes on for that leaf alone.
        seen, call, codes = self.step([self.PYTEST, self.NODE_CHECK], installed=False)
        self.assertEqual((seen["measure"], seen["own"]), (["py"], None))
        self.assertIn((leaf_test_design.RUNNER_ABSENT,), codes)
        # The job's contract says why the leaf has no benchmark, and under scope "declared" each of its claims does.
        self.assertEqual(seen["contract"]["leaves"], {"ts": "design_not_run", "py": "no_accepted_file"})
        seen, call, codes = self.step([self.PYTEST, self.NODE_CHECK], installed=False, claims=[claim(1, "ts"), claim(2, "py")])
        self.assertEqual((seen["measure"], seen["claimed"], seen["contract"]["claims"]),
                         (["py"], ["py"], {"claim-1": "design_not_run", "claim-2": "no_accepted_file"}))
        # Where nothing else is asked of the call, it ends there and says what it looked for; the design is not called.
        exempted = {"coverage_exemptions": [{"capability": "py", "reason": "a script"}]}
        seen, call, codes = self.step([self.PYTEST, self.NODE_CHECK], installed=False, **exempted)
        self.assertEqual((seen, call["reason"], call["runner"]["runner"]), (None, leaf_test_design.RUNNER_ABSENT, "vitest"))
        # Installed, the same call designs the leaf's benchmark files.
        seen, call, codes = self.step([self.PYTEST, self.NODE_CHECK], **exempted)
        self.assertEqual((seen["measure"], seen["own"]), (["ts"], {"ts": self.TEMPLATE}))

    def test_a_submission_asks_for_the_one_command_only_where_a_target_needs_it(self):
        config = {"runner_argv": [sys.executable, "runner.py"], "performance": SETTINGS}
        session = {**POLICY, "runner_argv": [sys.executable, "designer.py", "{result_path}"]}

        def refusal(checks, **policy):
            return execution._unconfigured_performance(config, self.plan(checks), validate_policy({**session, **policy}))
        # Both leaves are targets and each has its command.
        self.assertIsNone(refusal([self.PYTEST, self.NODE_CHECK]))
        # No one command: the Python leaf's benchmark file could not be started, and the job is refused for it.
        self.assertIn("nothing says how to run one designed file", refusal([self.NODE_CHECK]))
        # Where the TypeScript leaf is the only target, nothing needs the one command: its own command runs its
        # files, and no Python interpreter is asked of it.
        exempted = {"coverage_exemptions": [{"capability": "py", "reason": "a script"}]}
        self.assertIsNone(refusal([self.NODE_CHECK], **exempted))
        # A project that has neither vitest nor Jest: the leaf is no target, and the job is held to the one command.
        found = leaf_test_design.performance_targets(self.plan([self.PYTEST]), validate_policy(session))
        self.assertEqual(found, (["py"], {"ts": "no_node_test_runner"}))


class JestDesignTests(Designing):
    """The same under a command that starts Jest: a plain JavaScript file, named as Jest's designed tests are."""
    fixture = jest_design.JestDesignTests

    def test_a_design_of_jest_files_asks_for_a_javascript_benchmark_file(self):
        _, rejected, failures, _ = self.design("jest")
        self.assertEqual(failures, [])
        # The file of the other test runner's name is no file of this design.
        self.assertEqual([(item["path"], item["reasons"]) for item in rejected],
                         [(FOLDER + "bench_table.timed.ts", ["invalid_or_taken_path"])])
        entry, = self.measured["files"]
        path = FOLDER + "bench_table.timed.js"
        self.assertEqual((entry["path"], entry["language"], [case["function"] for case in entry["cases"]]),
                         (path, "node", ["bench_lookup"]))
        self.assertEqual(entry["check"]["argv"], [word.replace("{test_file}", path) for word in self.template["argv"]])
        asked, = self.logged("jest")
        vitest, jest = es_benchmarks._form(None), es_benchmarks._form("jest")
        self.assertEqual((vitest["runner"], jest["runner"]), ("vitest", "jest"))
        self.assertEqual((asked["payload"]["performance"]["file"], asked["payload"]["performance"]["runner"]),
                         (es_bench.file_name("<name>", jest), "jest"))
        # The program for its drafts is told the same name: a file so named is none it reads.
        self.assertEqual(asked["settings"]["benchmark"], es_bench.pattern(jest))
        self.assertIn("is a plain JavaScript file named " + es_bench.file_name("<name>", jest) + " in the payload's directory",
                      asked["prompt"])
        self.assertNotIn("is a TypeScript module named", asked["prompt"])


GOOD = BENCH
RECORD = es_benchmarks.record(vitest_design.VitestRuleTests.TEMPLATE)
# The scripted designers' files are written out above; they have the names the toolkit gives a benchmark file.
assert ("bench_table.timed.ts", "bench_table.timed.js") == (
    es_bench.file_name("table"), es_bench.file_name("table", es_benchmarks._form("jest"))), es_bench.file_name("table")


class GateTests(unittest.TestCase):
    """Why a proposed benchmark file of a TypeScript leaf is refused before it runs, case by case."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tree = Path(temporary.name)
        (self.tree / "package.json").write_text(json.dumps({"name": "fixture"}))

    def reasons(self, content=GOOD, name="bench_table.timed.ts", kind="time", taken=(), record=RECORD, **more):
        test = {"path": FOLDER + name, "content": content, "kind": kind, "language": "node"}
        return leaf_test_design._performance_reasons(test, "extra", self.tree, set(taken), record=record, **more)

    def test_a_good_file_has_nothing_held_against_it_though_it_holds_no_test_and_asserts_nothing(self):
        self.assertEqual(self.reasons(), [])
        self.assertEqual(leaf_test_design._measures({"kind": "time", "content": GOOD, "language": "node"}), [
            {"name": "bench_lookup", "measures": "Reads the two entries of the table for each of a thousand codes."},
            {"name": "bench_idle", "measures": "Reads one entry of the table."}])
        # The project's own package may be imported by its name, as in a test file.
        self.assertEqual(self.reasons(GOOD + 'import fixture from "fixture";\n'), [])
        # No command of pytest's is asked of it, and no rule of a pytest file: the native gate would refuse it whole.
        self.assertIn("does_not_parse", leaf_test_design._performance_reasons(
            {"path": FOLDER + "bench_table.py", "content": GOOD, "kind": "time"}, "extra", self.tree, set(), launch=("python",)))

    def test_the_path_is_the_leafs_directory_and_the_name_of_the_designs_test_runner(self):
        jest = es_benchmarks.record(jest_design.JEST)
        self.assertEqual(jest["form"]["runner"], "jest")
        for name, record, taken in (("bench_table.timed.js", RECORD, ()), ("bench_table.timed.ts", jest, ()),
                                    ("bench_table.py", RECORD, ()), ("table.timed.ts", RECORD, ()), ("bench_Table.timed.ts", RECORD, ()),
                                    ("deeper/bench_table.timed.ts", RECORD, ()), ("../core/bench_table.timed.ts", RECORD, ()),
                                    ("bench_table.timed.ts", RECORD, [FOLDER + "bench_table.timed.ts"])):
            with self.subTest(name=name, runner=record["form"]["runner"], taken=bool(taken)):
                self.assertEqual(self.reasons(name=name, record=record, taken=taken), ["invalid_or_taken_path"])
        self.assertEqual(self.reasons(BENCH_JS, name="bench_table.timed.js", record=jest), [])
        # A file the tree already holds at the path, and a path through a link.
        (self.tree / FOLDER).mkdir(parents=True)
        (self.tree / FOLDER / "bench_table.timed.ts").write_text("x")
        self.assertEqual(self.reasons(), ["invalid_or_taken_path"])
        (self.tree / FOLDER / "bench_table.timed.ts").unlink()
        (self.tree / FOLDER).rmdir()
        (self.tree / "elsewhere").mkdir()
        (self.tree / "tests/nanolize_contracts/extra").symlink_to(self.tree / "elsewhere", target_is_directory=True)
        self.assertEqual(self.reasons(), ["symlinked_path"])

    def test_a_benchmark_file_takes_nothing_from_a_test_runner(self):
        clocks = GOOD.replace("let found = 0;", "vi.useFakeTimers(); let found = 0;")
        self.assertEqual(self.reasons('import { vi } from "vitest";\n' + clocks),
                         ["uses_test_runner", "a benchmark file imports and calls nothing of a test runner: vitest, vi.useFakeTimers"])
        self.assertEqual(self.reasons(GOOD.replace("let found = 0;", "jest.useFakeTimers(); let found = 0;")),
                         ["uses_test_runner", "a benchmark file imports and calls nothing of a test runner: jest.useFakeTimers"])
        self.assertEqual(self.reasons('const globals = require("@jest/globals");\n' + GOOD)[0], "uses_test_runner")
        # A type alone is taken from nothing that runs.
        self.assertEqual(self.reasons('import type { Mock } from "vitest";\n' + GOOD), [])
        tested = GOOD + 'test("reads", () => { bench_idle(); });\n'
        self.assertEqual(self.reasons(tested), ["test_in_benchmark_file"])
        self.assertEqual(self.reasons('import { it } from "vitest";\n' + GOOD + 'it("reads", () => { bench_idle(); });\n'),
                         ["test_in_benchmark_file", "uses_test_runner",
                          "a benchmark file imports and calls nothing of a test runner: vitest"])
        self.assertEqual(es_benchmarks.taken_from_runner(GOOD, FOLDER + "bench_table.timed.ts"), ([], False))
        self.assertEqual(es_benchmarks.taken_from_runner("export function bench_a() {", "bench_a.timed.ts"), ([], False))

    def test_the_rules_of_a_test_files_imports_calls_and_names_hold_for_it(self):
        self.assertEqual(self.reasons('import { execSync } from "node:child_process";\n' + GOOD),
                         ["forbidden_import", "imports: node:child_process"])
        self.assertEqual(self.reasons(GOOD.replace("let found = 0;", "let found = 0; eval(\"1\");")), ["forbidden_call", "calls: eval"])
        self.assertEqual(self.reasons(GOOD.replace("let found = 0;", "let _found = 0, found = 0;")), ["private_name", "names: _found"])
        # A text that does not close what it opens is said once, and nothing of its functions is read.
        self.assertEqual(self.reasons(GOOD + "export const bench_open = () => {\n"), ["does_not_parse", "unbalanced (line 13)"])

    def test_the_form_of_its_functions_is_the_runners(self):
        self.assertEqual(self.reasons('export function helper() { return 1; }\n'), ["no_benchmark_function"])
        self.assertEqual(self.reasons(GOOD + "// Yields one number.\nexport function* bench_gen() { yield 1; }\n"),
                         ["invalid_benchmark_function", "bench_gen is a generator"])
        self.assertEqual(self.reasons(GOOD + "// Not exported.\nfunction bench_local() {}\n"),
                         ["invalid_benchmark_function", "bench_local is not exported"])
        self.assertEqual(self.reasons(GOOD.replace("export const setup_lookup", "const setup_lookup")),
                         ["invalid_benchmark_function", "bench_lookup takes data, and the file exports no setup_ function of its name"])
        silent = self.reasons(GOOD.replace("/** Reads one entry of the table. */\n", ""))
        self.assertEqual(silent[0], "measured_without_description")
        self.assertRegex(silent[1], "^benchmarks without a comment directly above them of one sentence .*: bench_idle$")
        named = self.reasons(GOOD.replace("Reads one entry of the table.", "Calls bench_idle of bench_table.timed.ts."))
        self.assertEqual(named[0], "invalid_measured_description")
        many = "".join("// Work number %d.\nexport function bench_n%d() {}\n" % (number, number) for number in range(performance.MAX_CASES + 1))
        self.assertEqual(self.reasons(many)[0], "too_many_benchmark_functions")
        # An async function is one the runner times.
        self.assertEqual(self.reasons(GOOD + "// Waits for one entry.\nexport async function bench_later() { await TABLE.ok; }\n"), [])

    def test_a_leaf_of_es_modules_has_no_count_file(self):
        self.assertEqual(self.reasons(kind="count", name="count_table.test.ts"),
                         ["count_files_not_offered", "a leaf of this language is measured by benchmark files alone: write no count file"])
        self.assertFalse(benchmark_generators.of("node").count_files)

    def test_a_benchmark_without_a_claim_of_its_session_is_named(self):
        given = [{"id": "claim-1", "device": "cpu"}, {"id": "claim-2", "device": "gpu"}]

        def held(content, said=()):
            test = {"path": FOLDER + "bench_table.timed.ts", "content": content, "kind": "time", "language": "node",
                    "claims": [{"function": function, "claim": name} for function, name in said]}
            return leaf_test_design._performance_reasons(test, "extra", self.tree, set(), claims=given, record=RECORD)
        both = CLAIMED.replace("/** Reads one entry", "/**\n * claim: claim-1\n * Reads one entry")
        self.assertEqual(held(both), [])
        self.assertEqual(held(GOOD, [("bench_lookup", "claim-1"), ("bench_idle", "claim-1")]), [])
        self.assertEqual(held(CLAIMED)[0], "benchmark_without_claim")
        self.assertTrue(held(CLAIMED)[1].endswith(": bench_idle"))
        self.assertEqual(held(CLAIMED.replace("claim: claim-1", "claim: claim-9"), [("bench_idle", "claim-1")])[0], "benchmark_without_claim")
        # The answer's entry is read first; the comment speaks for a function the entry does not name.
        self.assertEqual(leaf_test_design._claims_named({"content": CLAIMED, "language": "node", "path": FOLDER + "bench_table.timed.ts",
                                                         "claims": [{"function": "bench_idle", "claim": "claim-2"}]}),
                         {"bench_idle": "claim-2", "bench_lookup": "claim-1"})
        self.assertEqual(held(CLAIMED, [("bench_idle", "claim-2")])[0], "mixed_devices")

    def test_a_test_file_that_imports_a_benchmark_file_is_named_with_what_it_imports(self):
        path = FOLDER + "table.test.ts"
        self.assertEqual(es_benchmarks.borrowed(vitest_design.GOOD, path), [])
        for specifier in ("./bench_table.timed", "./bench_table.timed.ts", "./bench_table.timed.js", "../other/bench_a.timed"):
            with self.subTest(specifier=specifier):
                self.assertEqual(es_benchmarks.borrowed(vitest_design.GOOD + 'import { setup_lookup } from "%s";\n' % specifier, path),
                                 ["imports_benchmark_file", "imports: " + specifier])
        self.assertEqual(es_benchmarks.borrowed('const taken = require("./bench_table.timed.js");\n', FOLDER + "table.test.js"),
                         ["imports_benchmark_file", "imports: ./bench_table.timed.js"])
        # A helper of another name, and a text that is not read to its end (which has its own reason).
        for text in ('import { helper } from "./bench";\nimport more from "./helpers.timed.data";\n', 'import x from "./bench_table.timed";\nconst open = {'):
            self.assertEqual(es_benchmarks.borrowed(text, path), [])
        # What a session that is not asked for performance files reads of the rule (test_designer.benchmark_files.node)
        # is what this gate takes: any file of the name, under the suffix of either test runner in a design of
        # either, wherever it stands and whether or not it is there (the gate is given a text and a path, and no
        # tree to look into), however the file takes it; and a file whose name only begins with bench_ is none.
        for name, line in (("table.test.ts", 'import type { Row } from "pkg/bench_x.timed";'),
                           ("table.test.ts", 'export { helper } from "../nowhere/at/all/bench_x.timed.js";'),
                           ("table.test.ts", 'const taken = await import("./bench_x.timed.ts");'),
                           ("table.test.js", 'const helper = require("../core/bench_x.timed.ts");')):
            with self.subTest(line=line):
                self.assertEqual(es_benchmarks.borrowed(line + "\n", FOLDER + name)[:1], ["imports_benchmark_file"])
        for name, line in (("table.test.ts", 'import { helper } from "./bench_helpers";'),
                           ("table.test.js", 'const helper = require("./bench_helpers");')):
            self.assertEqual(es_benchmarks.borrowed(line + "\n", FOLDER + name), [], line)
        self.assertEqual(list(inspect.signature(es_benchmarks.borrowed).parameters), ["content", "path"])


if __name__ == "__main__":
    unittest.main()
