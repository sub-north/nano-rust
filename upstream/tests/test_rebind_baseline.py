# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A capture that is bound to a settled plan without a run (capability_verification.rebind_capability_baseline).

It is the one place where a baseline is sealed without its checks being run again, so "a capture of this plan
would observe the same" has to hold for everything a capture reads of a plan:

- ReadsTests: a capture's observation is given a plan that records what is read of it, with a Python leaf, a
  leaf of ES modules and a compiled leaf. Every part it reads is one same_observation holds two plans to: read
  as it stands and compared so, or one of the parts a settle writes, read inside a function whose answer for
  the two plans is compared. A new reader of the plan fails here until it has a place in the comparison.
- BoundTests: a settle that keeps a capability whole changes nothing a capture reads; the saved observation
  is bound to the settled plan, and the sealed record and the result are those of a capture of that plan in
  every field but ids and times (a capture is made beside it and compared). A plan that is stale, another
  validation policy or another plan's record is not bound.
- ClauseTests: one pair of plans for each clause of the comparison, different in what that clause holds and
  in nothing another clause sees; among them the settle that makes a knockout take out another JavaScript
  file or another compiled unit, which the comparison of Python files bound all the same.
- EndsTests: a record is bound only where every check and every knockout pair of it ended in a way that a
  capture finds again. The two tables that say which ends those are stand written out here; every word that
  the modules of a capture write where an end can stand is in one of them or is named here with what else
  it is, so a new status or reason fails here until it is placed; and each end is bound or not as its table
  says. Before, five ends were refused by name and every other one was bound: among them a pair whose run
  ran out of the check's own time, a check whose repeated run did, and one that a signal stopped twice.
"""
import ast
import copy
import importlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import inspect
import shutil

import test_compiled_knockout_real as real
import test_contract_knockout as contract
import test_es_knockout as es
import test_reason_codes as codes
from nanolize import baseline_guard, check_executor, extension_knockout, leaf_test_validity
from nanolize import capability_verification as scoped
from nanolize import untested, verification
from nanolize.capabilities import plan_capabilities
from nanolize.compiled import cpp, go, rust
from nanolize.leaf_test_validity import EXHAUSTED, UNAVAILABLE, _owners, exclusive_sources, leaf_languages, named_tests

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 300, "strict": False, "knockout_scope": "declared",
          "max_workers": 1}
KEPT = {"reason": "needed_by_kept", "cause": "no_valid_test"}
# What two captures of one plan differ in: their ids, when they were written and how long each run and each
# build of a compiled check took.
IDS_AND_TIMES = {"baseline_id", "created_at", "integrity", "duration_seconds", "staging_seconds", "seconds", "baseline_path",
                 "original_baseline_path"}


ALL = "*"  # in a path: the whole of a part was read (its keys walked, the part compared or printed)


class Read(dict):
    """A plan, or a part of one, that records what is read of it: ``seen`` maps each path (the keys from the
    plan's top; "[]" for an element of a list; ALL where a part was walked, compared or printed whole) to the
    stacks it was read from, each the names of the functions of nanolize from the reader outwards. A copy
    (``copy()``, ``copy.copy``, ``deepcopy``) is no read: it records what is read of it in the same place."""

    def __init__(self, value, path=(), seen=None):
        dict.__init__(self, value)
        self._path, self._seen = path, {} if seen is None else seen

    def _note(self, key):
        self._seen.setdefault(self._path + (key,), set()).add(_stack())
        return _part(dict.__getitem__(self, key), self._path + (key,), self._seen) if dict.__contains__(self, key) else None

    def _whole(self):
        self._seen.setdefault(self._path + (ALL,), set()).add(_stack())

    def __getitem__(self, key):
        dict.__getitem__(self, key)  # a missing key raises as a dict does
        return self._note(key)

    def get(self, key, default=None):
        found = self._note(key)
        return found if dict.__contains__(self, key) else default

    def __contains__(self, key):
        self._note(key)
        return dict.__contains__(self, key)

    def setdefault(self, key, default=None):
        if not dict.__contains__(self, key):
            dict.__setitem__(self, key, default)
        return self._note(key)

    def pop(self, key, *default):
        found = self._note(key)
        return dict.pop(self, key) and found if dict.__contains__(self, key) else dict.pop(self, key, *default)

    def popitem(self):
        self._whole()  # which key it is depends on all of them
        return dict.popitem(self)

    def __iter__(self):
        self._whole()
        return iter(list(dict.keys(self)))

    def keys(self):
        self._whole()
        return list(dict.keys(self))

    def items(self):
        return [(key, self._note(key)) for key in dict.keys(self)]

    def values(self):
        return [value for _, value in self.items()]

    def __eq__(self, other):
        self._whole()
        return dict.__eq__(self, other)

    def __ne__(self, other):
        self._whole()
        return dict.__ne__(self, other)

    __hash__ = None

    def __repr__(self):
        self._whole()
        return dict.__repr__(self)

    def copy(self):
        return Read(dict(dict.items(self)), self._path, self._seen)

    __copy__ = copy

    def __deepcopy__(self, memo):
        return Read(copy.deepcopy(dict(dict.items(self)), memo), self._path, self._seen)

    def __reduce__(self):
        return dict, (dict(dict.items(self)),)


class ReadList(list):
    def __init__(self, value, path=(), seen=None):
        list.__init__(self, value)
        self._path, self._seen = path + ("[]",), {} if seen is None else seen

    def _note(self, value):
        self._seen.setdefault(self._path, set()).add(_stack())
        return _part(value, self._path, self._seen)

    def _again(self, values):
        return ReadList(values, self._path[:-1], self._seen)

    def __getitem__(self, index):
        found = list.__getitem__(self, index)
        return self._again(found) if isinstance(index, slice) else self._note(found)

    def __iter__(self):
        return iter([self._note(value) for value in list.__iter__(self)])

    def __reversed__(self):
        return iter([self._note(value) for value in list.__reversed__(self)])

    def __add__(self, other):
        return self._again(list.__add__(self, list(other)))

    def __radd__(self, other):
        return self._again(list(other) + list(list.__iter__(self)))

    def _whole(self):
        self._seen.setdefault(self._path + (ALL,), set()).add(_stack())

    def __eq__(self, other):
        self._whole()
        return list.__eq__(self, other)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = None

    def pop(self, index=-1):
        return self._note(list.pop(self, index))

    def __contains__(self, value):  # asked of every row whole, as a comparison is
        self._whole()
        return list.__contains__(self, value)

    def index(self, value, *bounds):
        self._whole()
        return list.index(self, value, *bounds)

    def count(self, value):
        self._whole()
        return list.count(self, value)

    def __repr__(self):
        self._whole()
        return list.__repr__(self)

    def __mul__(self, times):
        return self._again(list.__mul__(self, times))

    __rmul__ = __mul__

    def copy(self):
        return self._again(list(list.__iter__(self)))

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self._again(copy.deepcopy(list(list.__iter__(self)), memo))

    def __reduce__(self):
        return list, (list(list.__iter__(self)),)


def _part(value, path, seen):
    return Read(value, path, seen) if type(value) is dict else ReadList(value, path, seen) if type(value) is list else value


def _stack():
    names, frame = [], sys._getframe(2)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("nanolize"):
            names.append(module.rsplit(".", 1)[-1] + "." + frame.f_code.co_name)
            if names[-1] == "capability_verification._observe":
                break
        frame = frame.f_back
    return tuple(names)


def unheld(seen):
    """The parts of ``seen`` (Read's record of a capture's observation) that same_observation does not hold two
    plans to, as {path: the stacks that read it}: a key of the plan that is not compared as it stands (the whole
    plan walked, also), a part read whole that the comparison holds only in part, and a part a settle writes
    that was read outside the functions the comparison asks."""
    found = {}
    for path, stacks in seen.items():
        top, below = path[0], path[1:]
        if top in scoped.READ_WHOLE:
            continue
        if top == "selection" and (not below or below[0] in scoped.READ_OF_SELECTION):
            continue
        if top == "capabilities" and (len(below) < 2 or below[1] not in (ALL, *scoped.SIZES_OF_CAPABILITY)):
            continue
        if top == "manifest" and (not below or below[0] not in (ALL, *scoped.SETTLED_IN_MANIFEST)):
            continue
        if top in ("manifest", "size_measurement", "capabilities"):  # what a settle writes, or a part read whole
            outside = {stack for stack in stacks if not set(stack) & set(scoped.SETTLED_THROUGH)}
            if outside:
                found[path] = outside
            continue
        found[path] = stacks
    return found


def reading(seen):
    """A patch of the capture's observation that gives it its plan as one that records what is read (``seen``)."""
    observe = scoped._observe
    return patch.object(scoped, "_observe", lambda root, plan, policy, **more: observe(root, Read(plan, (), seen), policy, **more))


def settled(root, plan, *kept):
    """The plan a settle makes of ``plan`` when it keeps the capabilities ``kept`` (each ``(id, files[, shared])``)
    as the original's: untested.apply on the plan's manifest, and the plan made again."""
    entries = [{"capability": item[0], "files": list(item[1]), **KEPT, **({"shared": True} if item[2:] else {})} for item in kept]
    manifest, excluded = untested.apply({"carried": entries, "dropped": []}, plan["manifest"], plan["excluded"])
    return plan_capabilities(root, manifest, retain_percent=plan["retain_percent"], locked=plan["locked"], excluded=excluded,
                             mode=plan.get("mode"), scope_policy=plan.get("scope_policy"))


def sealed(baseline):
    return verification.read_sealed(Path(baseline["original_baseline_path"]), "Baseline")


def observed(value):
    """``value`` without ids and times, at every depth."""
    if isinstance(value, dict):
        return {key: observed(item) for key, item in value.items() if key not in IDS_AND_TIMES}
    return [observed(item) for item in value] if isinstance(value, list) else value


def commit(root, message="original"):
    for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", message]):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)


class PythonProject(unittest.TestCase):
    """Two Python leaves, each with a check that its knockout fails, and a check of both."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "project"
        for name, text in {"core.py": "def read(config, key, default):\n    return config.get(key, default)\n",
                           "extra.py": "def twice(value):\n    return value * 2\n"}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        python = [sys.executable, "-B", "-c"]
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Bind a saved observation to a settled plan",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "extra", "label": "Extra", "parent": "app", "paths": ["extra.py"]}],
            "checks": [
                {"name": "core-reads", "capabilities": ["core"], "argv": [*python, "import core; assert core.read({'x': 1}, 'x', 9) == 1"]},
                {"name": "extra-doubles", "capabilities": ["extra"], "argv": [*python, "import extra; assert extra.twice(2) == 4"]},
                {"name": "both", "capabilities": ["core", "extra"], "compare": "output",
                 "argv": [*python, "import core, extra; print(extra.twice(core.read({'x': 1}, 'x', 9)))"]}]}
        commit(self.root)
        self.policy = POLICY

    def capture(self, plan, **more):
        return scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=self.policy,
                                                  _require_readiness=False, **more)

    def bind(self, plan, saved, **more):
        return scoped.rebind_capability_baseline(self.root, plan, saved, **{"check_validation": self.policy, **more})


class NodeProject(PythonProject):
    """The project of ES modules of test_es_knockout (the leaves calc, setup, text and a Ruby one), with a
    module that two of them share."""

    def setUp(self):
        es.LeafOfEsModulesTests.setUp(self)
        (self.root / "src/common.mjs").write_text("export function trim(text) { return text.trim(); }\n")
        self.manifest["capabilities"] = [
            {**node, "paths": [*node["paths"], "src/common.mjs"]} if node["id"] in ("calc", "text") else node
            for node in self.manifest["capabilities"]]
        commit(self.root, "a shared module")
        self.policy = es.POLICY


class ReadsTests(unittest.TestCase):
    def held(self, project, capture):
        seen = {}
        with reading(seen):
            capture(project)
        self.assertTrue({path[0] for path in seen} >= {"checks", "manifest", "selection", "capabilities", "size_measurement"})
        self.assertEqual({"/".join(map(str, path)): sorted(" < ".join(stack[:4]) for stack in stacks)[:3]
                          for path, stacks in unheld(seen).items()}, {},
                         "a capture reads a part of its plan that same_observation does not hold two plans to: "
                         "compare it as it stands (READ_WHOLE, READ_OF_SELECTION) or, for what a settle writes, "
                         "compare what its reader makes of it and name the reader (SETTLED_THROUGH)")
        return seen

    def project(self, kind):
        project = kind("setUp")
        project.setUp()
        self.addCleanup(project.doCleanups)
        return project

    def test_a_capture_of_python_leaves_reads_nothing_of_its_plan_that_the_comparison_does_not_hold(self):
        seen = self.held(self.project(PythonProject),
                         lambda project: project.capture(plan_capabilities(project.root, project.manifest, excluded=[])))
        # What a settle writes was read, and only inside the functions the comparison asks.
        self.assertIn(("manifest", "carry"), seen)
        self.assertIn(("size_measurement", "excluded_files"), seen)

    @unittest.skipUnless(es.NODE, "needs node")
    def test_a_capture_of_a_leaf_of_es_modules_reads_nothing_more(self):
        seen = self.held(self.project(NodeProject),
                         lambda project: project.capture(plan_capabilities(project.root, project.manifest, excluded=[])))
        # The test files a knockout of ES modules marks are read from the size measurement: the reader that
        # the comparison of Python files did not know.
        self.assertTrue(any("leaf_test_validity.named_tests" in stack for stack in seen[("size_measurement", "excluded_files")]))

    @unittest.skipUnless(es.NODE, "needs node")
    def test_a_capture_whose_matrix_is_given_places_reads_nothing_more(self):
        # Where a plan is bound to a structure index and the step names its stores, the matrix runs with a copy
        # of its plan that holds the index's places. The copy is made so that it records what is read of it
        # where the plan does: made as before (a new mapping of the plan's keys), every key of the plan counted
        # as read here and nothing read through the copy was seen.
        with patch.object(leaf_test_validity, "structure_places", return_value={"src/calc.mjs": []}) as asked:
            seen = self.held(self.project(NodeProject),
                             lambda project: project.capture(plan_capabilities(project.root, project.manifest, excluded=[])))
        self.assertTrue(asked.called)
        self.assertNotIn((ALL,), seen)
        # What the matrix read through its copy is seen: the places it was given, and the plan's other parts.
        self.assertIn((leaf_test_validity.PLACES,), seen)
        self.assertTrue(any("leaf_test_validity._knockouts_told" in stack for stack in seen[("selection",)]))

    @unittest.skipUnless(cpp.available()["ok"], "needs a C and a C++ compiler")
    def test_a_capture_of_a_compiled_leaf_reads_nothing_more(self):
        seen = self.held(self.project(real.CTests), lambda project: project.baseline())
        self.assertIn(("manifest", "build_shells"), seen)

    @unittest.skipUnless(shutil.which("go") and "execute" in inspect.signature(go.build).parameters, "needs go")
    def test_a_capture_of_a_go_leaf_reads_nothing_more(self):
        self.held(self.project(real.GoTests), lambda project: project.baseline())

    @unittest.skipUnless(rust.available()["ok"], "needs cargo and rustc")
    def test_a_capture_of_a_rust_leaf_reads_nothing_more(self):
        self.held(self.project(real.RustTests), lambda project: project.baseline())

    def test_a_capture_of_a_graph_contract_manifest_reads_nothing_more(self):
        # Leaves that share a file in which the contract assigns each its functions: the knockout of such a leaf
        # replaces those functions (contract_functions), which reads the manifest's capabilities and the files.
        seen = self.held(self.project(contract.SharedFileTests), lambda project: scoped.capture_capability_baseline(
            project.root, project.plan(), allow_execution=True, check_validation=contract.POLICY, _require_readiness=False))
        self.assertTrue(any("leaf_test_validity.contract_functions" in stack for stacks in seen.values() for stack in stacks))

    def test_the_record_of_what_is_read_sees_every_way_of_reading(self):
        # Each way a reader may take: seen under the key or the row it reads, or as a read of the whole part
        # where the way reads all of it; a copy is no read, and what is read of the copy is seen.
        def read(way):
            seen = {}
            way(Read({"a": {"x": 1, "y": 2}, "rows": [{"id": "r", "own_tokens": 3}], "n": 1}, (), seen))
            return sorted(seen)
        for way, expected in (
                (lambda plan: plan["a"]["x"], [("a",), ("a", "x")]),
                (lambda plan: plan.get("a").get("y"), [("a",), ("a", "y")]),
                (lambda plan: "x" in plan["a"], [("a",), ("a", "x")]),
                (lambda plan: plan["a"].setdefault("x"), [("a",), ("a", "x")]),
                (lambda plan: plan["a"].pop("y"), [("a",), ("a", "y")]),
                (lambda plan: [key for key in plan["a"]], [("a",), ("a", ALL)]),
                (lambda plan: list(plan["a"].keys()), [("a",), ("a", ALL)]),
                (lambda plan: plan["a"] == {"x": 1, "y": 2}, [("a",), ("a", ALL)]),
                (lambda plan: plan["a"] != {}, [("a",), ("a", ALL)]),
                (lambda plan: str(plan["a"]), [("a",), ("a", ALL)]),
                (lambda plan: plan["a"].items(), [("a",), ("a", "x"), ("a", "y")]),
                (lambda plan: json.dumps(plan["a"]), [("a",), ("a", "x"), ("a", "y")]),
                (lambda plan: {**plan["a"]}, [("a",), ("a", ALL), ("a", "x"), ("a", "y")]),
                (lambda plan: plan["a"].copy(), [("a",)]),
                (lambda plan: copy.deepcopy(plan["a"])["x"], [("a",), ("a", "x")]),
                (lambda plan: plan.copy()["a"]["y"], [("a",), ("a", "y")]),
                (lambda plan: plan["rows"][0]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: [row["own_tokens"] for row in reversed(plan["rows"])],
                 [("rows",), ("rows", "[]"), ("rows", "[]", "own_tokens")]),
                (lambda plan: (plan["rows"] + [])[0]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: ([] + plan["rows"])[0]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: plan["rows"].copy()[0]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: plan["rows"][:1][0]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: plan["rows"] == [], [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: plan["a"].popitem(), [("a",), ("a", ALL)]),
                (lambda plan: plan["rows"].pop()["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: (plan["rows"] * 2)[1]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: (2 * plan["rows"])[1]["id"], [("rows",), ("rows", "[]"), ("rows", "[]", "id")]),
                (lambda plan: str(plan["rows"]), [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: f"{plan['rows']}", [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: {"id": "r"} in plan["rows"], [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: plan["rows"].index({"id": "r", "own_tokens": 3}), [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: plan["rows"].count({}), [("rows",), ("rows", "[]", ALL)]),
                (lambda plan: [key for key in plan], [(ALL,)])):
            with self.subTest(inspect.getsource(way).strip()[:70]):
                self.assertEqual(read(way), expected)
        # And each of them is weighed: a part read whole is no part read as far as the comparison holds it.
        seen = {}
        plan = Read({"selection": {"kept": [], "source_tokens": 1}, "manifest": {"carry": [], "checks": []},
                     "capabilities": [{"id": "a", "own_tokens": 1}], "checks": {"retained": []}}, (), seen)
        [key for key in plan["checks"]], plan["capabilities"][0]["id"], plan["manifest"]["checks"]
        self.assertEqual(unheld(seen), {})
        [key for key in plan["selection"]], str(plan["manifest"]), plan["capabilities"][0] == {}, [key for key in plan]
        self.assertEqual(sorted(unheld(seen)), [(ALL,), ("capabilities", "[]", ALL), ("manifest", ALL), ("selection", ALL)])

    def test_the_record_of_what_is_read_sees_a_read_outside_the_comparison(self):
        # The test's own instrument: a key that is not compared, a size the comparison leaves out, and a part
        # a settle writes that is read outside the named functions are each reported; the same part read
        # inside one of them is not.
        seen = {}
        plan = Read({"warnings": [], "manifest": {"carry": ["a.py"], "checks": []}, "capabilities": [{"id": "a", "own_tokens": 3}],
                     "selection": {"kept": ["a"], "source_tokens": 3}, "size_measurement": {"inventory": {}}}, (), seen)
        plan["warnings"], plan["manifest"]["checks"], plan["selection"]["kept"], plan["capabilities"][0]["id"]
        self.assertEqual(sorted(unheld(seen)), [("warnings",)])
        plan["selection"]["source_tokens"], plan["capabilities"][0]["own_tokens"], plan["manifest"]["carry"]
        plan["size_measurement"]["inventory"]
        self.assertEqual(sorted(unheld(seen)), [("capabilities", "[]", "own_tokens"), ("manifest", "carry"), ("selection", "source_tokens"),
                                                ("size_measurement",), ("size_measurement", "inventory"), ("warnings",)])
        seen.clear()
        _owners(Read({"selection": {"kept": []}, "manifest": {"carry": ["a.py"]}, "capabilities": []}, (), seen))
        self.assertIn(("manifest", "carry"), seen)
        self.assertEqual(unheld(seen), {})


class BoundTests(unittest.TestCase):
    def bound_as_captured(self, project, kept):
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan)
        after = settled(project.root, plan, kept)
        self.assertNotEqual(scoped.plan_digest(after), scoped.plan_digest(plan))
        self.assertEqual(after["manifest"]["carry"], list(kept[1]))
        ran = []
        with patch.object(verification, "observe_baseline", side_effect=lambda *a, **k: ran.append(a)):
            bound = project.bind(after, saved)
        self.assertEqual(ran, [])  # no check ran
        self.assertIsNotNone(bound)
        record, forced = sealed(bound), project.capture(after)
        # A record of its own: its id and its time are not the saved record's, in the sealed file, its wrapper
        # and the result (the comparison below leaves ids and times out, so it is asked here).
        earlier = sealed(saved)
        self.assertEqual(len({earlier["baseline_id"], record["baseline_id"], sealed(forced)["baseline_id"]}), 3)
        self.assertEqual(record["baseline_id"], bound["baseline_id"])
        self.assertNotEqual(record["created_at"], earlier["created_at"])
        # The record is the settled plan's, and holds what a capture of that plan observes.
        self.assertEqual((record["capability_plan_sha256"], record["code_size"]), (scoped.plan_digest(after), after["size_measurement"]))
        self.assertEqual(observed(record), observed(sealed(forced)))
        self.assertEqual(observed(bound), observed(forced))
        wrapper = verification.read_sealed(Path(bound["baseline_path"]), "Capability baseline")
        self.assertEqual((wrapper["plan"], wrapper["original_baseline"]["sha256"], wrapper["baseline_id"]),
                         ({key: value for key, value in after.items() if key not in scoped.PRESENTATION},
                          record["integrity"]["digest"], record["baseline_id"]))
        return plan, after, saved, bound

    def project(self, kind):
        project = kind("setUp")
        project.setUp()
        self.addCleanup(project.doCleanups)
        return project

    def test_a_python_leaf_that_a_settle_keeps_whole_is_bound_and_the_record_is_a_capture_s(self):
        project = self.project(PythonProject)
        plan, after, saved, bound = self.bound_as_captured(project, ("extra", ["extra.py"]))
        # The leaf coverage is the settled plan's: the kept leaf has the valid test it had.
        self.assertEqual(bound["selection"], after["selection"])
        self.assertEqual(bound["validity"]["matrix"]["extra-doubles"]["extra"]["outcome"], "killed")

    @unittest.skipUnless(es.NODE, "needs node")
    def test_a_leaf_of_es_modules_that_a_settle_keeps_whole_is_bound_and_the_record_is_a_capture_s(self):
        project = self.project(NodeProject)
        self.bound_as_captured(project, ("setup", ["src/setup.mjs"]))

    def test_a_stale_plan_is_not_bound_and_the_capture_says_why(self):
        project = self.project(PythonProject)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan)
        after = settled(project.root, plan, ("extra", ["extra.py"]))
        self.assertIsNotNone(project.bind(after, saved))
        # The selection was changed by hand after the plan was made: a capture refuses such a plan before it
        # observes anything. Before, the saved observation was bound to it without a word.
        edited = copy.deepcopy(after)
        edited["selection"]["reason"] = "edited"
        self.assertIsNone(project.bind(edited, saved))
        with self.assertRaisesRegex(ValueError, "Capability plan is stale"):
            project.capture(edited)
        # A plan whose operation contract is not this version's is refused the same way.
        dated = {**after, "operation_contract_digest": "0" * 64}
        self.assertIsNone(project.bind(dated, saved))
        with self.assertRaisesRegex(ValueError, "operation contract is stale"):
            project.capture(dated)
        # And a plan that cannot be read as one is not bound, whatever is wrong with it: nothing is raised.
        for broken in ({**after, "selection": []}, {**after, "manifest": None}, {key: value for key, value in after.items()
                                                                                 if key != "capabilities"}):
            self.assertIsNone(project.bind(broken, saved))
        # And the tree moved on since the plan was made.
        (project.root / "core.py").write_text("def read(config, key, default):\n    return config.get(key) or default\n")
        commit(project.root, "another original")
        self.assertIsNone(project.bind(after, saved))

    def test_a_policy_that_names_no_commit_is_held_as_the_capture_held_it(self):
        # A checkout with an upstream: a capture whose policy names no commit to tell the original's tests by
        # takes the commit the checkout started from, and its record's policy holds it. The policy the saved
        # record is compared by is made the same way; before, it was compared as it was given, and a baseline
        # of such a checkout was never bound.
        project = self.project(PythonProject)
        subprocess.run(["git", "update-ref", "refs/remotes/origin/HEAD", "HEAD"], cwd=project.root, check=True, capture_output=True)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan)
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project.root, check=True, capture_output=True, text=True).stdout.strip()
        self.assertEqual(sealed(saved)["validity"]["policy"]["provenance_ref"], head)
        self.assertIsNotNone(project.bind(settled(project.root, plan, ("extra", ["extra.py"])), saved))

    def test_another_policy_or_another_plan_s_record_is_not_bound(self):
        project = self.project(PythonProject)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan)
        after = settled(project.root, plan, ("extra", ["extra.py"]))
        self.assertIsNone(project.bind(after, saved, check_validation={**POLICY, "repetitions": 3}))
        self.assertIsNone(project.bind(after, saved, check_validation=None))  # a baseline with validity, asked without a policy
        plain = scoped.capture_capability_baseline(project.root, plan, allow_execution=True, _require_readiness=False)
        self.assertIsNone(project.bind(after, plain))                          # and one without, asked with a policy
        self.assertIsNotNone(project.bind(after, plain, check_validation=None))
        # A record that is not the capture of the plan its wrapper names is no observation of that plan.
        other = project.capture(after)
        self.assertIsNone(project.bind(after, {**saved, "original_baseline_path": other["original_baseline_path"]}))
        self.assertIsNone(project.bind(after, {**saved, "baseline_path": str(project.root / "missing.json")}))

    def test_a_saved_record_that_is_no_captures_is_not_bound_and_nothing_is_raised(self):
        # A sealed record without one of the fields a capture writes (none of this version writes such a one):
        # "anything that cannot be told" is no binding, also where the plans compare.
        project = self.project(PythonProject)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan)
        after = settled(project.root, plan, ("extra", ["extra.py"]))
        whole = {key: value for key, value in sealed(saved).items() if key != "integrity"}
        for lacking in ("scope_evidence", "checks", "results", "issues"):
            with self.subTest(lacking):
                odd = project.root / ".nanolize" / "baselines" / ("without-" + lacking + ".json")
                scoped._save_record(odd, {key: value for key, value in whole.items() if key != lacking}, "Baseline")
                self.assertIsNone(project.bind(after, {**saved, "original_baseline_path": str(odd)}))
        # And one that lacks what the result of a capture is made of, or holds something else in its place: not
        # bound either, nothing raised, and no sealed file written for it (the binding reads all of a record
        # before it writes one; before, five of these eight raised, two of them after both files were written).

        def files():
            return sorted(str(path) for path in (project.root / ".nanolize").rglob("*.json"))
        for title, change in (
                ("validity without its matrix", lambda record: record["validity"].pop("matrix")),
                ("validity without its checks", lambda record: record["validity"].pop("checks")),
                ("validity whose matrix is a list", lambda record: record["validity"].update(matrix=[])),
                ("a result that is no object", lambda record: record["results"].append("text")),
                ("a pair that is no object", lambda record: record["validity"]["matrix"]["both"].update(core="text")),
                ("results that are no list", lambda record: record.update(results={"a": 1})),
                ("scope evidence whose issues name no check", lambda record: record["scope_evidence"].update(issues=[{"code": "x"}])),
                ("a check of the record without a name", lambda record: record["checks"].append({"argv": ["true"]}))):
            with self.subTest(title):
                record = copy.deepcopy(whole)
                change(record)
                odd = project.root / ".nanolize" / "baselines" / ("odd-" + title.replace(" ", "-") + ".json")
                scoped._save_record(odd, record, "Baseline")
                there = files()
                self.assertIsNone(project.bind(after, {**saved, "original_baseline_path": str(odd)}))
                self.assertEqual(files(), there)
        self.assertIsNotNone(project.bind(after, saved))

    def test_a_refused_policy_is_said_before_a_tree_that_is_not_there(self):
        with self.assertRaisesRegex(ValueError, "check_validation"):
            scoped.capture_capability_baseline("/nonexistent/tree", {}, allow_execution=True, check_validation={"no_such_key": 1})
        with self.assertRaises(FileNotFoundError):
            scoped.capture_capability_baseline("/nonexistent/tree", {}, allow_execution=True, check_validation=dict(POLICY))

    def test_a_record_that_its_time_cut_short_is_not_bound(self):
        # The knockouts of the first capture end on their budget, so its pairs have no verdict and its leaves
        # only await a knockout. A capture made again spends a new budget and gives each pair its verdict;
        # before, the record was bound as it stood, and the awaiting leaves went to the seal without a valid test.
        # (The budget is one that no machine meets: the capture is given a time for its knockouts that has
        # passed, as the caller of a capture can. With a budget of one real second a fast machine settled a pair.)
        project = self.project(PythonProject)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        saved = project.capture(plan, _deadline=0.0)
        self.assertEqual({result["status"] for result in saved["checks"]}, {"passed"})  # the checks themselves ran
        reasons = {pair.get("reason") for row in sealed(saved)["validity"]["matrix"].values() for pair in row.values()}
        self.assertEqual(reasons, {EXHAUSTED})
        self.assertEqual(sorted(saved["leaf_coverage"]["missing"]), ["core", "extra"])
        after = settled(project.root, plan, ("extra", ["extra.py"]))
        self.assertTrue(scoped.same_observation(plan, after, {**sealed(saved), "validity": {"matrix": {}}}))  # the plans compare
        self.assertIsNone(project.bind(after, saved))
        forced = project.capture(after)
        self.assertEqual(forced["leaf_coverage"]["missing"], [])


class MomentTests(unittest.TestCase):
    """Real captures in which the machine's moment changed one run of a check of ``extra``: the record is not
    bound, and the capture that is then made observes something else. The moment is made where the capture
    reads the run (the run itself is made): a check that asks a file outside its tree rests on what a sandbox
    shows it, and one that sleeps on the machine's speed."""
    project = ReadsTests.project

    def moment(self, project, number, ended):
        """While this holds, run ``number`` of the check ``extra-doubles`` on the original ends as ``ended`` says."""
        run, runs = verification._run_check, []

        def changed(root, check):
            result = run(root, check)
            if check["name"] == "extra-doubles" and Path(root) == project.root:
                runs.append(result)
                if len(runs) == number:
                    return {**result, **ended}
            return result
        return patch.object(verification, "_run_check", changed)

    def cut(self, number, ended):
        project = self.project(PythonProject)
        plan = plan_capabilities(project.root, project.manifest, excluded=[])
        with self.moment(project, number, ended):
            saved = project.capture(plan)
        earlier = sealed(saved)
        after = settled(project.root, plan, ("extra", ["extra.py"]))
        # The two plans compare in everything a capture reads of them: what the record says of that check
        # is what keeps it from being bound.
        self.assertTrue(scoped.same_observation(plan, after, {**earlier, "results": [], "validity": {"matrix": {}}}))
        self.assertFalse(scoped.same_observation(plan, after, earlier))
        self.assertIsNone(project.bind(after, saved))
        said = {result["name"]: result for result in earlier["results"]}
        again = {result["name"]: result for result in sealed(project.capture(after))["results"]}
        return said["extra-doubles"], again["extra-doubles"], earlier

    def test_a_check_whose_repeated_run_failed_is_captured_again_and_found_stable(self):
        said, again, earlier = self.cut(2, {"status": "failed", "exit_code": 1})
        self.assertEqual((said["status"], said["stability"]["exit_stable"], [run["status"] for run in said["stability"]["repeats"]]),
                         ("passed", False, ["failed"]))
        self.assertIn("flaky_baseline_check", {issue["code"] for issue in earlier["issues"]})
        self.assertEqual((again["status"], again["stability"]["exit_stable"], again["stability"]["output_stable"]),
                         ("passed", True, True))

    def test_a_check_that_the_system_killed_is_captured_again_and_passes(self):
        said, again, earlier = self.cut(1, {"status": "failed", "exit_code": -9})
        self.assertEqual((said["status"], said["exit_code"], check_executor.ended_by_signal(said), check_executor.stopped_twice(said)),
                         ("failed", -9, 9, False))
        self.assertEqual(earlier["validity"]["matrix"]["extra-doubles"]["extra"]["reason"], "baseline_not_passed")
        self.assertEqual((again["status"], again["exit_code"]), ("passed", 0))


class GuardTests(unittest.TestCase):
    def test_a_bound_record_of_a_job_is_this_revisions_and_keeps_what_the_saved_one_measured(self):
        # What baseline_guard adds to a bound baseline for the job: the saved fingerprint and what it could not
        # measure, the entries the preparation left (a comparison lends them to the original's side), where the
        # observation is from, and the environment revision the job is on NOW, by which a comparison finds it.
        saved = {"baseline_id": "a" * 32, "reuse_guard": {"tree": "t", "complete": False}, "environment_revision": 3,
                 "unmeasured": [{"kind": "executable", "name": "tool", "reason": "executable_not_found"}],
                 "prepared": [{"path": "build/lib.so"}], "prepared_omitted": 2, "checks": [], "other": "not taken over"}
        bound = {"baseline_id": "b" * 32, "baseline_path": "/nonexistent/wrapper.json",
                 "original_baseline_path": "/nonexistent/baseline.json", "checks": ["bound"]}
        with patch.object(baseline_guard.scoped, "rebind_capability_baseline", return_value=bound) as asked, \
                patch.object(baseline_guard.ex, "_file_hashes", side_effect=lambda paths: {path: "digest" for path in paths}):
            record = baseline_guard.rebound("/tree", {"plan": True}, saved, "/directory", {"environment_revision": 7},
                                            check_validation={"strict": False})
            self.assertEqual(asked.call_args.args[:3], ("/tree", {"plan": True}, saved))
            self.assertEqual(asked.call_args.kwargs["check_validation"], {"strict": False})
            self.assertEqual(record, {**bound, "reuse_guard": saved["reuse_guard"], "environment_revision": 7,
                                      "unmeasured": saved["unmeasured"], "prepared": saved["prepared"], "prepared_omitted": 2,
                                      "rebound_from": saved["baseline_id"],
                                      "files": {bound["baseline_path"]: "digest", bound["original_baseline_path"]: "digest"}})
            # A saved record without them gives the bound one none, and nothing is bound where the plans say no.
            plain = baseline_guard.rebound("/tree", {}, {"baseline_id": "c", "reuse_guard": {}}, "/directory",
                                           {"environment_revision": 1})
            self.assertEqual(sorted(set(plain) - set(bound)), ["environment_revision", "files", "rebound_from", "reuse_guard"])
            asked.return_value = None
            self.assertIsNone(baseline_guard.rebound("/tree", {}, saved, "/directory", {"environment_revision": 7}))


def crafted(nodes, tokens=None, lines=None, manifest=None, checks=(), kept=None, retained=None):
    """A plan of the capabilities ``nodes`` ({id: files}) with what the comparison reads and nothing else."""
    files = sorted({name for names in nodes.values() for name in names})
    return {"capabilities": [{"id": key, "label": key, "parent": None, "files": list(names)} for key, names in nodes.items()],
            "selection": {"kept": list(nodes) if kept is None else kept, "removed": [name for name in nodes if kept is not None and name not in kept],
                          "retained_files": files if retained is None else retained},
            "manifest": {"capabilities": [{"id": key, "paths": list(names)} for key, names in nodes.items()], "checks": list(checks),
                         **(manifest or {})},
            "checks": {"retained": list(checks), "needs_adaptation": [], "retired": []},
            "inventory": {name: {"lines": (lines or {}).get(name, 1)} for name in files},
            "size_measurement": {"inventory": {name: {"category": "source", "tokens": size} for name, size in (tokens or {}).items()},
                                 "excluded_files": {}}}


def record_of(plan, **more):
    return {"capability_plan_sha256": scoped.plan_digest(plan), "results": [], "issues": [], "scope_evidence": {}, **more}


class ClauseTests(unittest.TestCase):
    def same(self, before, plan, earlier=None):
        return scoped.same_observation(before, plan, record_of(before) if earlier is None else earlier)

    def test_every_part_a_capture_reads_as_it_stands_is_held(self):
        plan = crafted({"a": ["a.py"], "b": ["b.py"]}, checks=[{"name": "one", "capabilities": ["a"], "argv": ["true"]}])
        self.assertTrue(self.same(plan, copy.deepcopy(plan)))

        def changed(change):
            other = copy.deepcopy(plan)
            change(other)
            return self.same(plan, other)
        # (The keys are written out here: a key taken out of the comparison's own tables must fail.)
        for key in ("checks", "git_head", "inventory", "knockout_places", "understanding"):
            with self.subTest(key):
                self.assertFalse(changed(lambda other: other.update({key: {"another": True}})))
        for key in ("removed", "retained_files", "carry_left_out"):
            with self.subTest("selection", key=key):
                self.assertFalse(changed(lambda other: other["selection"].update({key: ["another"]})))
        # Which capabilities are kept, where nothing else of the comparison sees it: a group without files whose
        # only child is left out is no leaf and owns nothing, and a check's scope still reads whether it is kept.
        group = crafted({"a": ["a.py"], "group": [], "child": ["c.py"]}, kept=["a", "group"], retained=["a.py"])
        group["capabilities"][2]["parent"] = "group"
        without = copy.deepcopy(group)
        without["selection"]["kept"] = ["a"]
        self.assertEqual((_owners(group), leaf_languages(group)), (_owners(without), leaf_languages(without)))
        self.assertFalse(self.same(group, without))
        self.assertFalse(changed(lambda other: other["manifest"]["checks"][0].update(argv=["false"])))
        self.assertFalse(changed(lambda other: other["manifest"].update(build_shells={"cpp": {"kind": "sources"}})))
        self.assertFalse(changed(lambda other: other["capabilities"][0].update(label="Another")))
        # What a settle writes for the record alone, and the sizes a capture does not read, stop nothing.
        self.assertTrue(changed(lambda other: other["manifest"].update(
            carry_reasons={"x": "needed_by_kept"}, carry_causes={"x": "no_valid_test"}, carried_capabilities=[{"capability": "b"}])))
        self.assertTrue(changed(lambda other: other["capabilities"][0].update(own_tokens=7)))
        self.assertTrue(changed(lambda other: other["selection"].update(source_tokens=7, total_tokens=7)))
        self.assertTrue(changed(lambda other: other.update(source_budget={"target_tokens": 3}, steps=[{}], manifest_sha256="0" * 64)))
        # The record is the capture of the plan it is compared by.
        self.assertFalse(self.same(plan, copy.deepcopy(plan), record_of(plan, capability_plan_sha256="0" * 64)))

    def test_a_settle_after_which_a_knockout_takes_out_another_file_is_not_bound_whatever_the_language(self):
        # ``kept`` shares a file with ``written``. Once the job keeps ``kept`` whole, the shared file is none of
        # ``written`` any more and ``kept`` owns it alone: its knockout takes the file out, where before no
        # knockout touched it. The comparison of the Python files each leaf owns alone saw that for a .py file
        # and for no other.
        for shared, own in (("lib/shared.py", "lib/kept.py"), ("src/shared.mjs", "src/kept.mjs"), ("src/shared.ts", "src/kept.ts"),
                            ("lib/shared.c", "lib/kept.c"), ("src/shared.cpp", "src/kept.cpp"), ("src/shared.rs", "src/kept.rs"),
                            ("pkg/shared.go", "pkg/kept.go")):
            with self.subTest(shared):
                written = "lib/written" + Path(shared).suffix
                before = crafted({"written": [written, shared], "kept": [own, shared]})
                whole = {**before, "manifest": {**before["manifest"], "carry": [own]}}       # nothing shared is kept
                after = {**before, "manifest": {**before["manifest"], "carry": [own, shared]}}
                self.assertEqual(_owners(before)[shared], {"written", "kept"})
                self.assertEqual(_owners(after)[shared], {"kept"})
                self.assertFalse(self.same(before, after))
                # With one file kept and one left to an author it is no leaf kept whole: no knockout of it touches
                # the kept file any more.
                self.assertNotIn(own, _owners(whole))
                self.assertFalse(self.same(before, whole))
                if not shared.endswith(".py"):
                    self.assertEqual(exclusive_sources(before), exclusive_sources(after))  # what was compared before
                else:
                    self.assertNotEqual(exclusive_sources(before), exclusive_sources(after))

    def test_a_settle_after_which_a_leaf_is_of_another_language_is_not_bound(self):
        # A kept leaf's files leave the size measurement (they are carried), so its sizes are read by lines where
        # they were read by tokens: a leaf of C++ with scripts beside it, Python's by its lines.
        shell = {"build_shells": {"cpp": {"kind": "cmake", "subdirectory": ".", "targets": ["core"]}}}
        nodes = {"kernels": ["k/a.cpp", "k/gen.py"]}
        before = crafted(nodes, tokens={"k/a.cpp": 1000, "k/gen.py": 50}, lines={"k/a.cpp": 10, "k/gen.py": 30}, manifest=shell)
        after = copy.deepcopy(before)
        after["manifest"]["carry"] = ["k/a.cpp", "k/gen.py"]
        after["size_measurement"] = {"inventory": {}, "excluded_files": {name: {"category": "carried"} for name in nodes["kernels"]}}
        self.assertEqual((leaf_languages(before), leaf_languages(after)), ({"kernels": "cpp"}, {"kernels": "python"}))
        self.assertEqual(_owners(before), _owners(after))
        self.assertFalse(self.same(before, after))
        # The same settle of a leaf whose lines say what its tokens said is bound.
        level = copy.deepcopy(after)
        level["inventory"] = before["inventory"] = {"k/a.cpp": {"lines": 100}, "k/gen.py": {"lines": 5}}
        self.assertEqual(leaf_languages(level), {"kernels": "cpp"})
        self.assertTrue(self.same(before, level))

    def test_a_settle_after_which_a_knockout_marks_another_test_file_is_not_bound(self):
        check = {"name": "cases", "capabilities": ["calc"], "argv": ["node", "--test", "tests/calc.test.mjs"]}
        before = crafted({"calc": ["src/calc.mjs"]}, checks=[check])
        before["size_measurement"]["excluded_files"] = {"tests/calc.test.mjs": {"category": "test"}}
        after = copy.deepcopy(before)
        after["size_measurement"]["excluded_files"] = {}
        self.assertEqual((named_tests(before), named_tests(after)), (["tests/calc.test.mjs"], []))
        self.assertFalse(self.same(before, after))

    def test_a_plan_whose_run_uses_another_file_is_not_bound(self):
        # A file of a capability the selection leaves out, carried all the same (no settle makes such a plan: a
        # carried file of a capability that is left out is left out with it). A finding about it stops no reader
        # of the first selection and every reader of the second.
        before = crafted({"core": ["core.py"], "out": ["out.rb"]}, kept=["core"], retained=["core.py"])
        after = {**before, "manifest": {**before["manifest"], "carry": ["out.rb"]}}
        self.assertEqual(_owners(before), _owners(after))
        self.assertFalse(self.same(before, after))
        # The same where only the size measurement says that the file is carried: both lists count for the run.
        measured = copy.deepcopy(before)
        measured["size_measurement"]["excluded_files"] = {"out.rb": {"category": "carried"}}
        self.assertEqual((before["manifest"].get("carry"), measured["manifest"].get("carry")), (None, None))
        self.assertFalse(self.same(before, measured))
        # And the other way round: the earlier plan's measurement is asked as the later one's is.
        self.assertFalse(self.same(measured, before))
        # A kept file of the selection is used either way.
        self.assertTrue(self.same(before, {**before, "manifest": {**before["manifest"], "carry": ["core.py"]}}))

    def test_a_record_that_a_capture_of_the_plan_would_not_keep_whole_is_not_bound(self):
        plan = crafted({"a": ["a.py"]})
        self.assertTrue(self.same(plan, copy.deepcopy(plan)))
        # The tree did not measure as its plan said when the record was captured.
        self.assertFalse(self.same(plan, copy.deepcopy(plan), record_of(plan, issues=[{"code": scoped.TOKEN_INPUTS_CHANGED}])))
        # A report gave its cases up for the record's size.
        given = {"name": "one", "status": "passed", "case_evidence": "unavailable", "case_evidence_reason": verification.RECORDS_TOO_LARGE}
        self.assertFalse(self.same(plan, copy.deepcopy(plan), record_of(plan, results=[given])))
        # Or could give them up beside this plan's size measurement: a report large enough to be given up at all,
        # and a measurement that takes more room than the earlier plan's did. A settle makes it smaller.
        large = {"name": "one", "status": "passed", "case_status": {"case-%d" % index: "passed" for index in range(40)}}
        earlier = record_of(plan, results=[large])
        larger, smaller = copy.deepcopy(plan), copy.deepcopy(plan)
        larger["size_measurement"]["excluded_files"] = {"kept-%d.py" % index: {"category": "carried"} for index in range(20)}
        smaller["size_measurement"]["inventory"] = {}
        self.assertTrue(self.same(plan, larger, earlier))  # no report of this record could be given up
        with patch.object(verification, "ALWAYS_KEPT_CASES", 10):
            self.assertTrue(self.same(plan, copy.deepcopy(plan), earlier))
            self.assertTrue(self.same(plan, smaller, earlier))
            self.assertFalse(self.same(plan, larger, earlier))
        names = {"case-" + "x" * 60 + str(index): "passed" for index in range(3)}
        with patch.object(verification, "ALWAYS_KEPT_CASE_BYTES", 100):  # (large by the bytes of its cases' names)
            self.assertFalse(self.same(plan, larger, record_of(plan, results=[{"name": "one", "status": "passed", "case_status": names}])))
        self.assertEqual(earlier["results"], [large])  # the record that was asked about is as it was

    def test_a_record_that_its_time_or_its_place_cut_short_is_not_bound(self):
        plan = crafted({"a": ["a.py"]}, checks=[{"name": "one", "capabilities": ["a"], "argv": ["true"]}])

        def held(results=(), matrix=None):
            earlier = record_of(plan, results=list(results), **({"validity": {"matrix": matrix}} if matrix is not None else {}))
            return self.same(plan, copy.deepcopy(plan), earlier)
        passed = {"name": "one", "status": "passed"}
        self.assertTrue(held([passed], {"one": {"a": {"outcome": "killed"}}}))
        self.assertTrue(held([passed]))  # a baseline without validity
        # A check that ran out of its time on the original, or whose batch got no GPU: a capture runs it again.
        self.assertFalse(held([{"name": "one", "status": "timed_out"}]))
        self.assertFalse(held([{"name": "one", "status": "not_run", "reason": check_executor.NO_GPU}]))
        # One that is not run by the plan's own word is what a capture leaves too, and so is one that failed.
        self.assertTrue(held([{"name": "one", "status": "not_run", "reason": "retired_capability"}]))
        self.assertTrue(held([{"name": "one", "status": "failed", "exit_code": 1}]))
        # A pair without a verdict because the budget ended, no GPU was had or no export could be made.
        for reason in (EXHAUSTED, check_executor.NO_GPU, UNAVAILABLE):
            with self.subTest(reason):
                self.assertFalse(held([passed], {"one": {"a": {"outcome": "not_assessed", "reason": reason}}}))
                self.assertFalse(held([passed], {"one": {"a": {"outcome": "unconfirmed_kill", "reason": reason}}}))
        # A pair that has its verdict, or none for a cause that a capture made again finds again.
        for pair in ({"outcome": "survived"}, {"outcome": "not_assessable", "reason": "no_exclusive_python_source"},
                     {"outcome": "not_assessed", "reason": "export_control_not_passed"}):
            self.assertTrue(held([passed], {"one": {"a": pair}}))


# The two tables of capability_verification, written out: what EndsTests holds them to. (Read from the tables
# themselves, a word that is taken off one could not fail a test.)
AGAIN = {
    "status": {"passed", "failed", "output_limit_exceeded", "runtime_violation"},
    "not_run": {"retired_capability", "needs_adaptation", "check_scope_needs_review", "original_repository_reference",
                "excluded_cannot_run_here"},
    "outcome": {"killed", "survived", "unconfirmed_kill", "not_assessable", "not_assessed", "error"},
    "reason": {"kill_not_reproduced", "knockout_breaks_import", "no_function_bodies", "no_exclusive_python_source",
               "no_exclusive_source", "no_own_compile_unit", "check_not_built_by_verifier", "heavy_check",
               "baseline_not_passed", "outside_knockout_scope", "no_git_commit", "original_repository_reference",
               "export_control_not_passed", "project_import_fails_without_built_product", "checks_modified_inputs",
               "knockout_not_applied", "knockout_units_unavailable", "knockout_units_missing", "knocked_build_failed",
               "knocked_build_unavailable", "symlink_escapes_export", "frozen_tree_mismatch", "symlinked_source",
               "frozen_inputs_unavailable"},
    "extension": {"several_built_binaries", "no_import_name", "python_source_beside", "no_python_check", "import_failed",
                  "not_an_extension_module", "loaded_from_another_file", "no_function", "no_python_command", "heavy_check",
                  "control_not_passed"},
}
TRIED = {
    "status": {"timed_out", "limit_exceeded", "runtime_audit_failed", "execution_failed", "output_incomplete"},
    "not_run": {"no_gpu_within_wait_limit", "verification_inputs_changed"},
    "outcome": set(),
    "reason": {"knockout_budget_exhausted", "no_gpu_within_wait_limit", "knocked_build_timed_out", "incomplete",
               "export_unavailable"},
    "extension": {"probe_timed_out", "probe_gave_no_answer", "no_export"},
}
# The words that the modules of a capture write where an end can stand and that are no end of a check's run or
# of a knockout pair, by what they are. A word that is added to one of those modules and is none of these and in
# neither table fails EndsTests until it is placed.
NO_END = {
    "a check that was not run is placed by its reason, and a pair of the control is in no record":
        {"not_run", "control_passed"},
    "a key of the leaf test policy, of a check or of the environment":
        {"budget_seconds", "light_seconds", "max_workers", "runner_workers", "designer_seconds", "extension_knockout",
         "env_allowlist", "nanolize_knockout_progress", "nanolize_knockout_structure"},
    "a field of a pair or of a validity record, a kind of kill, of file or of place, a way the index was used":
        {"built_product_withheld", "functions_from", "knockout_places", "nothing_to_knock_out", "partly_knocked_out",
         "put_back", "withheld_more", "extension_not_knocked_out", "compute_node", "directory_link", "structure_index",
         "structure_index_and_reader"},
    "a problem of a test, an issue of a validity record or a rejection of a designed file (said OF the pairs)":
        {"case_identities_too_large", "case_report_missing", "check_case_report_missing", "check_executes_no_cases",
         "check_not_discriminative", "check_not_reproduced_in_export", "check_validated_by_withheld_product",
         "import_only_knockout_failure", "internal_clock_tests", "invalid_report", "knockout_not_assessed",
         "knockout_not_run", "knockout_runner_error", "leaf_knockout_not_assessable", "leaf_knockout_units_missing",
         "leaf_knockout_units_unavailable", "no_behavioral_knockout_failure", "no_passing_cases",
         "not_passing_on_original", "not_repeated_identically", "pinned_without_knockout_evidence", "private_structure",
         "report_too_large", "role_not_proven", "structure_coupled_test", "test_template", "too_many_cases"},
    "the status or the reason of another record: an operation, a comparison with a candidate, a scope baseline, a "
    "case report, a runtime report (its check is then runtime_audit_failed), a build":
        {"baseline_captured", "out_of_scope", "unverified", "preexisting_failure", "candidate_not_built",
         "fails_in_scope_baseline", "recorded", "unavailable", "invalid_metadata", "records_too_large",
         "runtime_report_unavailable", "unsupported_launch_or_roots", "built"},
    "why a batch could not be had (an error's cause; of a check without a GPU the result's cause is read by name), "
    "and why the checks run where they run":
        {"allocation_ended", "measurement_not_sent", "no_result", "out_of_memory", "queue_limit", "ran_out",
         "scheduler_silent", "several_jobs", "submission_refused", "configured"},
    "why a file is no unit a knockout of compiled code builds": {"header", "not_c_or_cpp", "other_compiler", "assembly"},
}
SOURCE = Path(scoped.__file__).resolve().parent
KEYED = ("status", "outcome", "reason", "cause")  # the fields an end is written under
CODE = re.compile(r"[a-z][a-z0-9_]*\Z")            # a word, and no sentence
PAIRS = ("leaf_test_validity", "extension_knockout")  # the modules that make the pairs


def modules():
    """The modules whose words a capture's record holds: the capture itself, the checks' runs, the knockouts,
    the extension probe, where the checks run, and every file of the compiled toolkit."""
    return ("capability_verification", "verification", *PAIRS, "check_executor",
            *("compiled." + path.stem for path in sorted((SOURCE / "compiled").glob("*.py")) if not path.stem.startswith("__")))


def stands_for(node, module):
    """The strings the expression ``node`` of ``module`` may be: a literal, a module-level name, an attribute of
    another module of the package, and either side of a conditional or of an ``or``. Nothing for what is
    computed (a call, a subscript): such a word is written as a literal where it is made."""
    if isinstance(node, ast.IfExp):
        return stands_for(node.body, module) | stands_for(node.orelse, module)
    if isinstance(node, ast.BoolOp):
        return set().union(*(stands_for(part, module) for part in node.values))
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    found = None
    if isinstance(node, ast.Name):
        found = getattr(module, node.id, None)
    elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        owner = getattr(module, node.value.id, None)
        if owner is None:
            try:
                owner = importlib.import_module("nanolize." + node.value.id)
            except ImportError:
                owner = None
        found = getattr(owner, node.attr, None)
    return {found} if isinstance(found, str) else set()


def written(name):
    """The words that the module ``name`` writes where an end can stand: what it puts under status, outcome,
    reason or cause (in a mapping that is written out, as a keyword of a call, by an assignment to such a
    field); and, in the two modules that make the pairs, every word that stands where a code can stand
    (test_reason_codes.words), since a pair's reason is also handed on from a function that answers it."""
    module = importlib.import_module("nanolize." + name)
    tree = ast.parse((SOURCE / (name.replace(".", "/") + ".py")).read_text())
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            given = [(key.value, item) for key, item in zip(node.keys, node.values) if isinstance(key, ast.Constant)]
        elif isinstance(node, ast.Call):
            given = [(keyword.arg, keyword.value) for keyword in node.keywords]
        elif isinstance(node, ast.Assign):
            given = [(target.slice.value, node.value) for target in node.targets
                     if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)]
        else:
            continue
        for key, item in given:
            if key in KEYED:
                found |= {word for word in stands_for(item, module) if CODE.fullmatch(word)}
    return found | (codes.words(tree, codes._parents(tree)) if name in PAIRS else set())


class EndsTests(unittest.TestCase):
    def setUp(self):
        self.plan = crafted({"a": ["a.py"]}, checks=[{"name": "one", "capabilities": ["a"], "argv": ["true"]}])

    def held(self, results, matrix=None):
        earlier = record_of(self.plan, results=list(results), **({"validity": {"matrix": matrix}} if matrix is not None else {}))
        return scoped.same_observation(self.plan, copy.deepcopy(self.plan), earlier)

    def test_the_tables_are_the_ones_written_out_here_and_no_end_stands_in_both(self):
        self.assertEqual({kind: set(words) for kind, words in scoped.FOUND_AGAIN.items()}, AGAIN)
        self.assertEqual({kind: set(words) for kind, words in scoped.NOT_FOUND_AGAIN.items()}, TRIED)
        self.assertEqual({kind: AGAIN[kind] & TRIED[kind] for kind in AGAIN if AGAIN[kind] & TRIED[kind]}, {})
        # A run in an export says its status as the pair's reason: no word means one thing as a status and another as a reason.
        self.assertEqual((AGAIN["status"] & TRIED["reason"], TRIED["status"] & AGAIN["reason"]), (set(), set()))
        # The names the code has for these words are the words.
        self.assertEqual({EXHAUSTED, UNAVAILABLE, check_executor.NO_GPU, leaf_test_validity.KNOCKED_BUILD["timed_out"]}
                         - TRIED["reason"], set())
        self.assertEqual({extension_knockout.TIMED_OUT, extension_knockout.NO_ANSWER, extension_knockout.NO_EXPORT},
                         TRIED["extension"])
        self.assertTrue({verification.OVER_LIMIT, verification.OUTPUT_INCOMPLETE} <= TRIED["status"])
        self.assertIn(check_executor.EXCLUDED, AGAIN["not_run"])

    def test_every_word_a_capture_writes_where_an_end_stands_is_placed(self):
        placed = set().union(*AGAIN.values(), *TRIED.values())
        other = set().union(*NO_END.values())
        self.assertEqual(placed & other, set())
        found = {name: written(name) for name in modules()}
        self.assertEqual(
            {name: sorted(words - placed - other) for name, words in found.items() if words - placed - other}, {},
            "these modules write a word where the end of a check's run or of a knockout pair can stand that "
            "capability_verification does not place. If a capture of the same plan, tree and place finds it again, add "
            "it to FOUND_AGAIN; if the capture's time or place made it, or the record cannot say which, to "
            "NOT_FOUND_AGAIN (until then a record that holds it is not bound to a settled plan, and its job captures "
            "once more); and to the table written out in this test. If it is no end of a run or a pair, name it in "
            "NO_END with what it is")
        everything = set().union(*found.values())
        self.assertEqual(sorted(placed - everything), [], "a table names an end that no module of a capture writes")
        self.assertEqual(sorted(other - everything), [], "NO_END names a word that no module of a capture writes any more")
        # The reading sees a word in each of the ways it is written.
        self.assertTrue({"timed_out", "limit_exceeded", "runtime_violation"} <= found["verification"])   # assigned, a keyword
        self.assertIn("excluded_cannot_run_here", found["verification"])                              # another module's name
        self.assertTrue({"retired_capability", "needs_adaptation"} <= found["capability_verification"])  # a conditional
        self.assertTrue({"no_git_commit", "frozen_tree_mismatch", "kill_not_reproduced"} <= found["leaf_test_validity"])
        self.assertTrue(any(name.startswith("compiled.") for name in found))

    def test_a_record_is_bound_only_where_every_run_and_every_pair_ends_as_its_table_says(self):
        passed = {"name": "one", "status": "passed", "exit_code": 0}
        probed = {"outcome": "not_assessable", "reason": "no_function_bodies"}
        stable = {"runs": 3, "exit_stable": True, "output_stable": True}
        self.assertTrue(self.held([passed], {"one": {"a": {"outcome": "killed", "kill_kind": "behavior"}}}))
        for table, bound in ((AGAIN, True), (TRIED, False)):
            for status in sorted(table["status"]):
                with self.subTest(status=status, bound=bound):
                    self.assertIs(self.held([{"name": "one", "status": status}]), bound)
                    # a check each of whose runs ended so,
                    self.assertIs(self.held([{"name": "one", "status": status,
                                              "stability": {**stable, "repeats": [{"status": status}, {"status": status}]}}]), bound)
                    # and a run in an export, whose pair says how it ended.
                    for outcome in ("error", "not_assessed", "unconfirmed_kill"):
                        self.assertIs(self.held([passed], {"one": {"a": {"outcome": outcome, "reason": status}}}), bound)
            # A repeated run is asked by its own word too (a record that calls the runs alike and names one that was not).
            for status in sorted(TRIED["status"]):
                self.assertFalse(self.held([{**passed, "stability": {**stable, "repeats": [{"status": "passed"}, {"status": status}]}}]))
            for reason in sorted(table["not_run"]):
                with self.subTest(not_run=reason, bound=bound):
                    self.assertIs(self.held([{"name": "one", "status": "not_run", "reason": reason}]), bound)
            for outcome in sorted(table["outcome"]):
                with self.subTest(outcome=outcome, bound=bound):
                    # A pair says its reason unless it has a verdict: without either it is nobody's word.
                    self.assertIs(self.held([passed], {"one": {"a": {"outcome": outcome, "reason": "heavy_check"}}}), bound)
                    self.assertIs(self.held([passed], {"one": {"a": {"outcome": outcome}}}), outcome in ("killed", "survived"))
            for reason in sorted(table["reason"]):
                with self.subTest(reason=reason, bound=bound):
                    for outcome in ("error", "not_assessed", "not_assessable", "unconfirmed_kill"):
                        self.assertIs(self.held([passed], {"one": {"a": {"outcome": outcome, "reason": reason}}}), bound)
            for reason in sorted(table["extension"]):
                with self.subTest(extension=reason, bound=bound):
                    self.assertIs(self.held([passed], {"one": {"a": {**probed, extension_knockout.UNPROBED: {
                        "modules": ["native"], "reason": reason}}}}), bound)
        # An end that nobody placed is not bound, wherever it stands.
        for results, matrix in (
                ([{"name": "one", "status": "ended_somehow"}], None),
                ([{"name": "one", "status": "not_run", "reason": "some_new_reason"}], None),
                ([{"name": "one", "status": "not_run"}], None),
                ([{**passed, "stability": {**stable, "repeats": [{"status": "ended_somehow"}]}}], None),
                ([{**passed, "stability": {**stable, "repeats": ["passed"]}}], None),
                ([{**passed, "stability": {"runs": 2, "repeats": [{"status": "passed"}]}}], None),  # alike or not: not said
                ([{**passed, "stability": "stable"}], None),
                ([passed], {"one": {"a": {"outcome": "some_new_outcome"}}}),
                ([passed], {"one": {"a": {}}}),
                ([passed], {"one": {"a": {"outcome": "error", "reason": "some_new_reason"}}}),
                ([passed], {"one": {"a": {**probed, extension_knockout.UNPROBED: {"reason": "some_new_reason"}}}}),
                ([passed], {"one": {"a": {**probed, extension_knockout.UNPROBED: "some_new_reason"}}})):
            with self.subTest(results=results, matrix=matrix):
                self.assertFalse(self.held(results, matrix))

    def test_what_the_time_a_signal_or_the_place_cut_short_is_not_bound(self):
        passed = {"name": "one", "status": "passed", "exit_code": 0}
        # A pair whose control, knocked run or confirming run ran out of the check's own time in its export, and
        # one whose knocked tree took longer to build than a build may: a capture runs each again. (Only a run
        # that the matrix's budget ended was refused before.)
        for pair in ({"outcome": "not_assessed", "reason": "timed_out"}, {"outcome": "error", "reason": "timed_out"},
                     {"outcome": "unconfirmed_kill", "reason": "timed_out"},
                     {"outcome": "error", "reason": leaf_test_validity.KNOCKED_BUILD["timed_out"]}):
            with self.subTest(pair=pair):
                self.assertFalse(self.held([passed], {"one": {"a": pair}}))
        # The same knocked tree that does not build, or for which the place has no toolchain, is found again.
        for kind in ("failed", "unavailable"):
            self.assertTrue(self.held([passed], {"one": {"a": {"outcome": "error", "reason": leaf_test_validity.KNOCKED_BUILD[kind]}}}))
        # A check that passed and whose repeated run ran out of its time: the baseline calls it flaky, no
        # criterion for any candidate, where a capture made again runs it again.
        repeated = {"runs": 2, "exit_stable": False, "output_stable": False,
                    "repeats": [{"status": "timed_out", "exit_code": None, "differs": ["status", "exit_code"]}]}
        self.assertFalse(self.held([{**passed, "stability": repeated}]))
        self.assertTrue(self.held([{**passed, "stability": {"runs": 2, "exit_stable": True, "output_stable": True,
                                                           "repeats": [{"status": "passed", "exit_code": 0}]}}]))
        # A check that a stopping signal ended on both of its starts: it reads as failed and says nothing of the
        # original (whatever its exit status reads as). One whose second start ended by itself has its verdict.
        stable = {"runs": 2, "exit_stable": True, "output_stable": True}
        twice = {check_executor.RERUN: {"signal": 15, "stopped_again": True}}
        self.assertFalse(self.held([{"name": "one", "status": "failed", "exit_code": 1, **twice}]))
        self.assertFalse(self.held([{**passed, "stability": {**stable, "repeats": [{"status": "passed", "exit_code": 0, **twice}]}}]))
        self.assertTrue(self.held([{"name": "one", "status": "failed", "exit_code": 1,
                                    check_executor.RERUN: {"signal": 15, "stopped_again": False}}]))
        # A run that a stopping signal ended, as far as its exit status says (the process's own status, or
        # what a sandbox reports of it): what the system sends a process when memory runs out. Only a job of
        # a local pair starts such a run again, so in every other job it is the one run, with no mark.
        for code in (-9, -15, 137, 143):
            with self.subTest(exit_code=code):
                ended = {"name": "one", "status": "failed", "exit_code": code}
                self.assertIsNotNone(check_executor.ended_by_signal(ended))
                self.assertFalse(self.held([ended]))
                self.assertFalse(self.held([{**passed, "stability": {**stable, "repeats": [{"status": "failed", "exit_code": code}]}}]))
        for code in (1, 2, 130, -6):  # by its own exit, or by a signal that is none of the stopping ones
            self.assertIsNone(check_executor.ended_by_signal({"status": "failed", "exit_code": code}))
            self.assertTrue(self.held([{"name": "one", "status": "failed", "exit_code": code}]))
        # A check that could not be asked whether its output names its tree is asked again.
        self.assertFalse(self.held([{**passed, "tree_not_asked": True}]))

    def test_a_check_whose_runs_did_not_end_alike_is_not_bound(self):
        # The runs of one check are asked together: a check that passed and whose repeated run FAILED is flaky
        # for the baseline, no criterion for any candidate, and a capture made again may find it stable. Each
        # run's own word is one a capture finds again; that the two differ is what the record says.
        passed = {"name": "one", "status": "passed", "exit_code": 0}
        repeat = {"status": "passed", "exit_code": 0}
        for stability, bound in (
                ({"runs": 2, "exit_stable": True, "output_stable": True, "repeats": [repeat]}, True),
                ({"runs": 1, "exit_stable": True, "output_stable": True, "repeats": []}, True),
                ({"runs": 2, "exit_stable": False, "output_stable": False, "repeats": [{"status": "failed", "exit_code": 1}]}, False),
                # (each word by itself: a capture writes the output as not stable wherever the exit is not)
                ({"runs": 2, "exit_stable": False, "output_stable": True, "repeats": [{"status": "failed", "exit_code": 1}]}, False),
                # the same exit, and another output (an output check that prints something else each time)
                ({"runs": 2, "exit_stable": True, "output_stable": False, "repeats": [repeat]}, False),
                # a scenario's cases that showed something else in another run
                ({"runs": 2, "exit_stable": True, "output_stable": True, "repeats": [repeat], "unstable_cases": ["case-1"]}, False),
                ({"runs": 2, "exit_stable": True, "output_stable": True, "repeats": [repeat], "unstable_cases": []}, True)):
            with self.subTest(stability=stability):
                self.assertIs(self.held([{**passed, "stability": stability}]), bound)
        self.assertTrue(self.held([passed]))  # run once: nothing to hold together

    def test_a_check_whose_gpus_the_scheduler_refused_is_found_again(self):
        # No node has such GPUs: the next request is refused too (the settle reads that as the machine's
        # hardware), so such a record is bound, with the pairs of that check that say the same. A queue that
        # was busy, or a result that names no cause, is asked again; so is a pair without GPUs of a check that ran.
        passed = {"name": "one", "status": "passed", "exit_code": 0}
        without = {"outcome": "not_assessed", "reason": check_executor.NO_GPU}
        refused = check_executor.no_gpu({"name": "one"}, check_executor.REFUSED)
        waited = check_executor.no_gpu({"name": "one"}, check_executor.QUEUE_LIMIT)
        unsaid = check_executor.no_gpu({"name": "one"})
        self.assertEqual((refused["cause"], waited["cause"], "cause" in unsaid),
                         (check_executor.REFUSED, check_executor.QUEUE_LIMIT, False))
        self.assertTrue(self.held([refused]))
        self.assertTrue(self.held([refused], {"one": {"a": without}}))
        for result in (waited, unsaid):
            self.assertFalse(self.held([result]))
            self.assertFalse(self.held([result], {"one": {"a": without}}))
        self.assertFalse(self.held([passed], {"one": {"a": without}}))
        # And only that check's pairs: another check's pair without GPUs is asked again.
        self.assertFalse(self.held([refused, {**passed, "name": "two"}], {"one": {"a": without}, "two": {"a": without}}))


if __name__ == "__main__":
    unittest.main()
