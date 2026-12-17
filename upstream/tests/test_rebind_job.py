# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The capture a settle owes, in whole jobs with a leaf of ES modules and with a compiled leaf (the job tools
of a controller job, stepped through its freeze as a job takes them: the workspace, the capture, the settle, the
capture after it and the seal).

- A settle that keeps a leaf whole changes nothing a capture reads of the plan: a job in parallel mode (its
  own configuration: nothing is patched) binds what it observed to the settled plan and runs no check. The
  record it seals with is the settled plan's, and equals the record of a capture of that plan, which the same
  job is asked for with force, in every field but ids and times.
- A job that is not in the mode captures there: asked without force after its settle, it finds the baseline of
  the plan before by its fingerprint and does not take it for the settled plan (before this work it handed that
  baseline back as reused, and the seal refused it).
- A settle that keeps a leaf which shares a file with a leaf an author writes leaves the shared file to the
  author, so the kept leaf is not kept whole and no knockout takes its kept file out any more. A capture of
  that plan observes something else, and the job captures. Before, only a Python file told the two plans
  apart: for a JavaScript module and for a C file the saved observation was bound, with the knockout of a
  file that a capture would not have made.
- A first capture in which the knockout of a leaf ran out of its check's own time (the machine was slow for a
  moment) holds no verdict for that pair. The job settles, and the capture it owes is made: it gives the pair
  its verdict and the leaf its valid test. Before, the record was bound as it stood, in a job in parallel mode
  by its own configuration, and the job sealed with a pair that a capture would have settled.
"""
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import compiled, execution, job_tools, untested, verification
from nanolize.job_tools import invoke
from nanolize.knowledge_operations import build_agent_knowledge

from test_rebind_baseline import observed

NODE = shutil.which("node")
COMPILER = shutil.which("gcc") and shutil.which("g++")
POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 600, "strict": False, "design": False, "max_workers": 2}


class Job(unittest.TestCase):
    """A controller job on the repository ``FILES`` with the capabilities ``CAPABILITIES`` (``calc`` required, and
    ``extra`` without a valid test), whose manifest keeps what it cannot verify here."""
    FILES, CAPABILITIES, SHELLS = {}, (), None
    MODE = {"enabled": True}  # the owner's parallel mode; None for a job without it
    EXCLUDED = ()             # the capabilities the selection leaves out

    def checks(self):
        raise NotImplementedError

    def setUp(self):
        lifted = patch("nanolize.strategies.advice.compared", return_value=True)
        lifted.start()
        self.addCleanup(lifted.stop)
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "repo"
        for name, text in self.FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        raw = {"schema_version": 1, "name": "Fixture", "goal": "Settle what cannot be verified and seal",
               "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                                *({"id": name, "label": name.title(), "parent": "app", "paths": list(paths),
                                   **({"required": True} if name == "calc" else {})} for name, paths in self.CAPABILITIES)],
               "checks": self.checks(), "untested_capabilities": "keep",
               **({"build_shells": self.SHELLS} if self.SHELLS else {})}
        self.manifest = build_agent_knowledge(self.root, raw)["manifest"]
        job_tools._load()
        self.owner = execution.ExecutionController(
            self.root, self.manifest, self.base / "private-state", runner_argv=[sys.executable, "-c", "pass"],
            allow_execution=True, strategy="controller",
            controller_policy={"runner_argv": [sys.executable, "-c", "pass"], **({"parallel": self.MODE} if self.MODE else {})},
            check_validation=dict(POLICY), max_attempts=3)
        with patch.object(self.owner, "_launch"):
            self.job = self.owner.submit({"schema_version": 3, "manifest_sha256": self.owner.plan["manifest_sha256"],
                                          "retain_percent": 100, "locked": [], "excluded": list(self.EXCLUDED)}, "settled")
        self.job_dir = self.base / "private-state" / "jobs" / self.job["job_id"]
        self.config = json.loads((self.job_dir / "config.json").read_text())
        self.assertEqual(execution._freeze_wide(self.config), bool(self.MODE))  # by the job's own configuration

    def step(self, name, params=None):
        result = invoke(self.config, name, params)
        self.assertNotIn(result["outcome"], ("blocked", "failed"), (name, result))
        return result

    def read(self, name):
        return json.loads((self.job_dir / name).read_text())

    def record(self):
        """The baseline the job holds now: (its record, the sealed baseline it names)."""
        baseline = self.read("baseline-result.json")
        return baseline, verification.read_sealed(Path(baseline["original_baseline_path"]), "Baseline")

    def settled(self):
        """The job after its first capture and its settle, which keeps ``extra``: (the capture's result, the record
        of the baseline before the settle, the plan before it)."""
        self.step("create_workspace")
        first = self.step("capture_baseline")
        self.assertGreater(first["executed_checks"], 0)
        before, earlier = self.read("plan.json"), self.record()
        self.assertEqual(earlier[0]["leaf_coverage"]["missing"], ["extra"], earlier[0]["leaf_coverage"])
        self.assertEqual(self.step("settle_untested")["outcome"], "done")
        kept = self.read(untested.RECORD)
        self.assertEqual(([entry["capability"] for entry in kept["carried"]], kept["dropped"]), (["extra"], []))
        self.assertNotEqual(scoped.plan_digest(self.read("plan.json")), scoped.plan_digest(before))
        return first, earlier, before

    def bound(self, own):
        """The capture the settle owes, in a job that widens its freeze: bound, no check run, and the record of a
        capture of the settled plan."""
        first, earlier, before = self.settled()
        plan = self.read("plan.json")
        self.assertEqual(plan["manifest"]["carry"], [own])
        self.assertTrue(scoped.same_observation(before, plan, earlier[1]))
        owed = self.step("capture_baseline")
        self.assertEqual((owed.get("rebound"), owed["reused"], owed["executed_checks"]), (True, True, 0), owed)
        # A record of its own, saved as a baseline of the job: the next capture finds it, as this plan's.
        self.assertTrue(owed["artifact"] and owed["artifact"] != first["artifact"], owed)
        baseline, sealed = self.record()
        self.assertEqual(baseline["rebound_from"], earlier[0]["baseline_id"])
        self.assertNotEqual(baseline["baseline_id"], earlier[0]["baseline_id"])
        self.assertEqual(sealed["baseline_id"], baseline["baseline_id"])
        self.assertEqual((baseline["plan_sha256"], sealed["capability_plan_sha256"], sealed["code_size"]),
                         (scoped.plan_digest(plan), scoped.plan_digest(plan), plan["size_measurement"]))
        # The fingerprint is the one the observation was measured with.
        self.assertEqual(baseline["reuse_guard"], earlier[0]["reuse_guard"])
        # A capture of the settled plan, which the same job makes when it is asked with force, observes the same.
        forced = self.step("capture_baseline", {"force": True})
        self.assertGreater(forced["executed_checks"], 0)
        captured, again = self.record()
        self.assertNotIn("rebound_from", captured)
        self.assertEqual(observed(sealed), observed(again))
        self.assertEqual(observed({key: value for key, value in baseline.items() if key not in ("rebound_from", "files")}),
                         observed({key: value for key, value in captured.items() if key != "files"}))
        self.assertEqual(self.step("seal_contract")["outcome"], "done")
        return earlier, sealed

    def captured(self, own, shared, python_said_so=False):
        """The capture a settle owes where the kept leaf shares a file with written code: not bound."""
        from nanolize.leaf_test_validity import _owners, exclusive_sources
        first, earlier, before = self.settled()
        plan = self.read("plan.json")
        # The shared file stays the author's, so the kept leaf is not kept whole and its kept file is none of it.
        self.assertEqual(plan["manifest"]["carry"], [own])
        self.assertEqual((_owners(before)[own], _owners(plan).get(own)), ({"extra"}, None))
        self.assertEqual(_owners(plan)[shared], {"calc", "extra"})
        self.assertFalse(scoped.same_observation(before, plan, earlier[1]))
        self.assertEqual(exclusive_sources(before) != exclusive_sources(plan), python_said_so)  # what was compared before
        owed = self.step("capture_baseline")
        self.assertNotIn("rebound", owed)
        self.assertFalse(owed["reused"])
        self.assertGreater(owed["executed_checks"], 0)
        baseline, sealed = self.record()
        self.assertNotIn("rebound_from", baseline)
        self.assertEqual(baseline["plan_sha256"], scoped.plan_digest(plan))
        # And what it observed is not what the capture before the settle observed: a bound record would have
        # held the knockout of a file that no knockout of this plan takes out.
        self.assertNotEqual(observed(sealed["validity"]["matrix"]), observed(earlier[1]["validity"]["matrix"]))
        self.assertEqual(self.step("seal_contract")["outcome"], "done")
        return earlier[1]["validity"]["matrix"], sealed["validity"]["matrix"]


class PythonCutJobTests(Job):
    """A Python job whose machine is slow for a moment while its first capture knocks ``extra`` out: the run of
    the check of ``extra`` in the export of the commit ends at the check's own time limit. The moment is made
    where the matrix reads that run (the run itself is made; its result is given back as one that ran out of
    its time, and compared as such a result is): a check that really sleeps would rest on the machine's speed
    and on what a sandbox shows a check of the files outside its tree."""
    FILES = {"calc.py": "def add(a, b):\n    return a + b\n", "extra.py": "def twice(value):\n    return value * 2\n"}
    CAPABILITIES = (("calc", ("calc.py",)), ("extra", ("extra.py",)))

    def checks(self):
        python = [sys.executable, "-B", "-c"]
        return [{"name": "calc-adds", "capabilities": ["calc"], "argv": [*python, "import calc; assert calc.add(1, 2) == 3"]},
                {"name": "calc-prints", "capabilities": ["calc"], "compare": "output",
                 "argv": [*python, "import calc; print(calc.add(2, 3))"]},
                {"name": "extra-doubles", "capabilities": ["extra"], "argv": [*python, "import extra; assert extra.twice(2) == 4"]}]

    def slow(self):
        """While this holds, a run of ``extra-doubles`` in an export runs out of the check's own time."""
        from nanolize import leaf_test_validity
        ran = leaf_test_validity._ran

        def cut(root, tree, name, checks, results, placed, deadline):
            found = ran(root, tree, name, checks, results, placed, deadline)
            if name != "extra-doubles" or found is None:
                return found
            observed = {**found[0], "status": "timed_out", "exit_code": None}
            return observed, verification.compare_result(checks[name], results[name], observed, placed=placed,
                                                         trees=(str(root), str(tree)))[0]
        return patch.object(leaf_test_validity, "_ran", cut)

    def test_a_record_whose_knockout_ran_out_of_its_checks_time_is_captured_again_in_a_job(self):
        with self.slow():
            first, earlier, before = self.settled()
        cut = earlier[1]["validity"]["matrix"]["extra-doubles"]["extra"]
        self.assertEqual((cut["outcome"], cut["reason"]), ("not_assessed", "timed_out"))
        self.assertEqual({result["status"] for result in earlier[1]["results"]}, {"passed"})  # on the original it passed
        plan = self.read("plan.json")
        # The two plans compare in everything a capture reads of them: what keeps the record from being bound
        # is what it says of that pair, and with a verdict there it would be bound.
        self.assertFalse(scoped.same_observation(before, plan, earlier[1]))
        whole = copy.deepcopy(earlier[1])
        whole["validity"]["matrix"]["extra-doubles"]["extra"] = {"outcome": "killed", "kill_kind": "behavior"}
        self.assertTrue(scoped.same_observation(before, plan, whole))
        # Asked without force, as the mainline of such a job asks: the capture is made.
        owed = self.step("capture_baseline")
        self.assertEqual((owed.get("rebound"), owed["reused"]), (None, False), owed)
        self.assertGreater(owed["executed_checks"], 0)
        baseline, sealed = self.record()
        self.assertNotIn("rebound_from", baseline)
        self.assertEqual(sealed["validity"]["matrix"]["extra-doubles"]["extra"]["outcome"], "killed")
        self.assertEqual(baseline["leaf_coverage"]["missing"], [])
        self.assertEqual(self.step("seal_contract")["outcome"], "done")


NODE_FILES = {
    "package.json": '{"name": "fixture", "type": "module", "private": true}\n',
    "src/calc.mjs": "export function add(a, b) { return a + b; }\n",
    "src/extra.mjs": "export function shout(text) { return text.toUpperCase(); }\n",
    "tests/calc.test.mjs": 'import test from "node:test";\nimport assert from "node:assert/strict";\n'
                           'import { add } from "../src/calc.mjs";\ntest("adds", () => { assert.equal(add(1, 2), 3); });\n',
    # It loads the module of ``extra`` and calls nothing of it: no valid test of that leaf.
    "tests/both.check.mjs": 'import { add } from "../src/calc.mjs";\nimport * as extra from "../src/extra.mjs";\n'
                            "console.log(add(2, 3), typeof extra.shout);\n",
}


@unittest.skipUnless(NODE, "needs node")
class NodeJobTests(Job):
    FILES = NODE_FILES
    CAPABILITIES = (("calc", ("src/calc.mjs",)), ("extra", ("src/extra.mjs",)))

    def checks(self):
        return [{"name": "calc-cases", "capabilities": ["calc"], "argv": [
                    NODE, "--test", "--test-reporter=junit", "--test-reporter-destination={junit_path}", "tests/calc.test.mjs"]},
                {"name": "both", "capabilities": ["calc", "extra"], "compare": "output", "argv": [NODE, "tests/both.check.mjs"]}]

    def test_a_leaf_of_es_modules_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would(self):
        earlier, sealed = self.bound("src/extra.mjs")
        # The knockout of the kept leaf's module is in the record as the capture before the settle made it.
        pair = sealed["validity"]["matrix"]["both"]["extra"]
        self.assertEqual((pair["outcome"], pair), ("survived", earlier[1]["validity"]["matrix"]["both"]["extra"]))


@unittest.skipUnless(NODE, "needs node")
class NodePlainJobTests(NodeJobTests):
    """The same job without parallel mode."""
    MODE = None
    test_a_leaf_of_es_modules_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would = None

    def test_a_job_without_the_mode_captures_the_settled_plan_also_where_it_is_asked_without_force(self):
        first, earlier, before = self.settled()
        plan = self.read("plan.json")
        # The two plans would observe the same, and the saved baseline's fingerprint holds: it is the mode that
        # binds, and without it the capture is made, by force, though it was asked without.
        self.assertTrue(scoped.same_observation(before, plan, earlier[1]))
        owed = self.step("capture_baseline")
        self.assertNotIn("rebound", owed)
        self.assertEqual((owed["reused"], owed["executed_checks"] > 0), (False, True), owed)
        self.assertNotEqual(owed["artifact"], first["artifact"])
        baseline, sealed = self.record()
        self.assertNotIn("rebound_from", baseline)
        self.assertEqual((baseline["plan_sha256"], sealed["capability_plan_sha256"]),
                         (scoped.plan_digest(plan), scoped.plan_digest(plan)))
        # The baseline of the settled plan is there now: asked once more without force, the job reuses it.
        again = self.step("capture_baseline")
        self.assertEqual((again["reused"], again["executed_checks"], again["artifact"]), (True, 0, owed["artifact"]))
        self.assertEqual(self.step("seal_contract")["outcome"], "done")


@unittest.skipUnless(NODE, "needs node")
class NodeScopeJobTests(NodeJobTests):
    """The same job with a capability that the selection leaves out: its tree lacks that capability's source, so
    the job makes a scope baseline for each plan it has a baseline of."""
    FILES = {**NODE_FILES, "src/other.mjs": "export function other() { return 1; }\n",
             "tests/other.check.mjs": 'import { other } from "../src/other.mjs";\nconsole.log(other());\n'}
    CAPABILITIES = (*NodeJobTests.CAPABILITIES, ("other", ("src/other.mjs",)))
    EXCLUDED = ("other",)
    test_a_leaf_of_es_modules_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would = None

    def checks(self):
        return [*NodeJobTests.checks(self), {"name": "other-prints", "capabilities": ["other"], "compare": "output",
                                             "argv": [NODE, "tests/other.check.mjs"]}]

    def runs(self):
        from nanolize import scope_baseline
        return self.read(scope_baseline.RECORD)["runs"]

    def test_the_scope_baseline_of_the_settled_plan_is_made_also_after_a_capture_that_ran_no_check(self):
        first, earlier, before = self.settled()
        plan = self.read("plan.json")
        self.assertEqual(plan["selection"]["removed"], ["other"])
        self.assertEqual([(run["plan_sha256"], run["status"]) for run in self.runs()], [(scoped.plan_digest(before), "passed")])
        owed = self.step("capture_baseline")
        self.assertEqual((owed.get("rebound"), owed["reused"], owed["executed_checks"]), (True, True, 0), owed)
        # "No check runs" is said of the baseline's own checks: the retained checks ran once more in the tree
        # that lacks what the selection removes, for the settled plan, which had no such run.
        made = self.runs()
        self.assertEqual([(run["plan_sha256"], run["status"]) for run in made],
                         [(scoped.plan_digest(before), "passed"), (scoped.plan_digest(plan), "passed")])
        self.assertEqual(made[-1]["baseline"], owed["artifact"])
        self.assertNotIn("reused", owed["scope_baseline"]["run"])
        # Asked again, the capture reuses the bound baseline and the run of its plan.
        again = self.step("capture_baseline")
        self.assertEqual((again["reused"], again.get("rebound"), again["scope_baseline"]["run"].get("reused")), (True, None, True))
        self.assertEqual(len(self.runs()), 2)
        self.assertEqual(self.step("seal_contract")["outcome"], "done")


@unittest.skipUnless(NODE, "needs node")
class NodeSharedJobTests(NodeJobTests):
    FILES = {**NODE_FILES, "src/common.mjs": "export function trim(text) { return text.trim(); }\n"}
    CAPABILITIES = (("calc", ("src/calc.mjs", "src/common.mjs")), ("extra", ("src/extra.mjs", "src/common.mjs")))
    test_a_leaf_of_es_modules_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would = None

    def test_a_leaf_of_es_modules_kept_beside_a_module_it_shares_is_captured_again(self):
        before, after = self.captured("src/extra.mjs", "src/common.mjs")
        self.assertEqual(before["both"]["extra"]["outcome"], "survived")       # its module was knocked out
        self.assertNotEqual(after["both"]["extra"]["outcome"], "survived")     # and no longer is


SHELL = {"kind": "sources", "sources": ["lib/*.c"], "include": ["lib"], "std": "c11"}
TEST, OTHER = "tests/nanolize_contracts/calc/test_calc.cpp", "tests/nanolize_contracts/extra/test_extra.cpp"
C_FILES = {
    "lib/toy.h": "#ifdef __cplusplus\nextern \"C\" {\n#endif\nint add(int a, int b);\nint mul(int a, int b);\n"
                 "#ifdef __cplusplus\n}\n#endif\n",
    "lib/add.c": "#include \"toy.h\"\nint add(int a, int b) { return a + b; }\n",
    "lib/mul.c": "#include \"toy.h\"\nint mul(int a, int b) { return a * b; }\n",
    TEST: "#include \"nanolize.h\"\n#include \"toy.h\"\n\n// Two numbers are added.\nNANOLIZE_TEST(adds) { NANOLIZE_CHECK(add(2, 3) == 5); }\n",
    # It is built with the library and enters nothing of ``extra``: no valid test of that leaf.
    OTHER: "#include \"nanolize.h\"\n#include \"toy.h\"\n\n// It enters nothing of the leaf.\nNANOLIZE_TEST(constant) { NANOLIZE_CHECK(1 + 1 == 2); }\n",
}


@unittest.skipUnless(COMPILER, "needs a C and a C++ compiler")
class CppJobTests(Job):
    FILES = C_FILES
    CAPABILITIES = (("calc", ("lib/add.c", "lib/toy.h")), ("extra", ("lib/mul.c",)))
    SHELLS = {"cpp": SHELL}

    def checks(self):
        # Two tests that the toolkit builds with the whole library: the knockout of ``calc`` fails its own, and the
        # knockout of ``extra`` fails nothing.
        return [{"name": "contract-" + leaf, "capabilities": [leaf], "inputs": [file],
                 "argv": compiled.command("cpp", "test", SHELL, [file], "{junit_path}")}
                for leaf, file in (("calc", TEST), ("extra", OTHER))]

    def test_a_compiled_leaf_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would(self):
        earlier, sealed = self.bound("lib/mul.c")
        # The knockouts of both leaves through the toolkit are in the record as the capture before the settle made them.
        matrix = sealed["validity"]["matrix"]
        self.assertEqual((matrix["contract-calc"]["calc"]["outcome"], matrix["contract-extra"]["extra"]["outcome"]), ("killed", "survived"))
        self.assertEqual(matrix, earlier[1]["validity"]["matrix"])


@unittest.skipUnless(COMPILER, "needs a C and a C++ compiler")
class CppSharedJobTests(CppJobTests):
    FILES = {**C_FILES, "lib/common.c": "int zero(void) { return 0; }\n"}
    CAPABILITIES = (("calc", ("lib/add.c", "lib/toy.h", "lib/common.c")), ("extra", ("lib/mul.c", "lib/common.c")))
    test_a_compiled_leaf_that_the_settle_keeps_whole_is_bound_and_sealed_as_a_capture_would = None

    def test_a_compiled_leaf_kept_beside_a_unit_it_shares_is_captured_again(self):
        before, after = self.captured("lib/mul.c", "lib/common.c")
        self.assertEqual(before["contract-extra"]["extra"]["outcome"], "survived")    # its unit was knocked out
        self.assertNotEqual(after["contract-extra"]["extra"]["outcome"], "survived")  # and no longer is


if __name__ == "__main__":
    unittest.main()
