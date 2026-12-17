# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A knockout, and a slowdown, of a leaf of a graph-contract manifest in a Python file that the leaf
shares with another selected capability: the functions the contract assigns to the leaf, and nothing
else of the file. No model."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_leaf_test_design import RUN_ONE
from test_performance_measure import QUICK, STEADY, TEMPLATE
from nanolize import capability_verification as scoped
from nanolize import effort_runner, graph_contract, leaf_test_design, performance
from nanolize import leaf_test_validity as validity
from nanolize.capabilities import plan_capabilities

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False, "knockout_scope": "all"}
# One module behind two capabilities. What it runs while it is imported calls a function of each, both
# use a private helper, and a class of it has a method of each and one the contract states for neither.
SHARED = '''"""A module two capabilities share."""
LOADED = []


def _helper(value):
    return value + 1


def a_one(value):
    return _helper(value)


def a_two(value):
    def twice():
        return value * 2
    return twice()


def b_one(value):
    return _helper(value) * 10


def b_two(value):
    return -value


def unstated(value):
    return value


class Box:
    def __init__(self, value=0):
        self.value = value

    def a_get(self):
        return "a"

    def b_get(self):
        return "b"

    def _kept(self):
        return "kept"

    def other(self):
        return "other"


class Lid:
    def a_get(self):
        return "lid"


TABLE = {"a": a_one(1), "b": b_one(1)}
LOADED.append("shared")
'''
OWN = "def a_own():\n    return 7\n"
INTERFACE = {
    "a": ["Public callable shared.a_one(value)", "Public callable shared.a_two(value)", "Public callable own.a_own()",
          "Public callable shared.Box.a_get(self)"],
    # The class is b's: its public methods are, but for the one the contract states by name for a.
    "b": ["Public callable shared.b_one(value)", "Public callable shared.b_two(value)", "Public class shared.Box"]}


def run(*argv, cwd):
    return subprocess.run(["git", *argv], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def loaded(text, name="shared"):
    """The module that ``text`` is, imported under ``name`` as the import system imports one."""
    import importlib.util
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / (name + ".py")
        path.write_text(text)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class SharedFileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo"
        self.root.mkdir()
        (self.root / "shared.py").write_text(SHARED)
        (self.root / "own.py").write_text(OWN)
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            run(*argv, cwd=self.root)
        python = [sys.executable, "-B", "-c"]
        self.checks = [
            {"name": "a-test", "capabilities": ["a"], "argv": [*python, "import shared; assert shared.a_one(1) == 2"]},
            {"name": "a-own", "capabilities": ["a"], "argv": [*python, "import own; assert own.a_own() == 7"]},
            {"name": "b-test", "capabilities": ["b"], "argv": [*python, "import shared; assert shared.b_one(1) == 20"]},
            # What the module makes while it is imported, and what the contract states for nobody.
            {"name": "b-table", "capabilities": ["b"],
             "argv": [*python, "import shared; assert shared.TABLE == {'a': 2, 'b': 20} and shared.unstated(3) == 3"]}]

    def manifest(self, contract=True, shared=True):
        """The fixture's manifest: with the contract or without one, a sharing shared.py with b or b alone having it."""
        return {"schema_version": 1, "name": "Shared", "goal": "Knock out by contract", "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True},
            {"id": "a", "label": "A", "parent": "app", "required": True, "description": "Adds.",
             "paths": ["shared.py", "own.py"] if shared else ["own.py"],
             **({"interface": INTERFACE["a"] if shared else ["Public callable own.a_own()"]} if contract else {})},
            {"id": "b", "label": "B", "parent": "app", "description": "Multiplies.", "paths": ["shared.py"],
             **({"interface": INTERFACE["b"]} if contract else {})}],
            "checks": self.checks}

    def plan(self, **options):
        return plan_capabilities(self.root, self.manifest(**options), excluded=[])

    def knocked(self, leaf, guarded=True):
        """shared.py as the knockout of ``leaf`` writes it."""
        module = ast.parse(SHARED)
        chosen = validity._named_functions(module, validity.knockout_sources(self.plan(), self.root)[leaf].only["shared.py"])
        knockout = validity._Knockout(None if guarded else validity._runs_at_import([module]))
        return validity.written(knockout.knock(module, chosen))

    def test_a_knockout_leaves_a_kept_file_alone_in_a_leaf_an_author_writes(self):
        # A file the job keeps as the original's (the manifest's carry) is in every candidate unchanged. In a
        # leaf of which an author writes other files, a knockout that rewrote the kept file asked whether a test
        # notices code no author writes, and its "valid" was said of the leaf whose written files nothing
        # watched. No knockout of such a leaf rewrites a kept file whole, replaces functions in one, slows one,
        # or withholds what a recipe built from one.
        mixed = plan_capabilities(self.root, {**self.manifest(), "carry": ["shared.py"]}, excluded=[])
        # a writes own.py, so the kept shared.py is none of a's; b has nothing else, and is knocked out as before.
        self.assertEqual((validity.exclusive_sources(mixed), validity.shared_sources(mixed),
                          validity.contract_functions(mixed, self.root)),
                         ({"a": ["own.py"], "b": ["shared.py"]}, {"a": [], "b": []}, {}))
        other = plan_capabilities(self.root, {**self.manifest(), "carry": ["own.py"]}, excluded=[])
        self.assertEqual((validity.exclusive_sources(other), validity.shared_sources(other)),
                         ({"a": [], "b": []}, {"a": ["shared.py"], "b": ["shared.py"]}))
        # What a recipe built from a kept compiled source is not withheld for a leaf whose wrapper an author writes.
        built = [{"path": "build/op.so", "kind": "file", "from": ["ext"]}]
        native = {"selection": {"kept": ["k"]}, "manifest": {"carry": ["ext/op.cu"]},
                  "capabilities": [{"id": "k", "parent": None, "files": ["ext/op.cu", "pkg/wrap.py"]}]}
        self.assertEqual(validity.withheld(native, built), {})
        self.assertEqual(validity.withheld({**native, "manifest": {}}, built), {"k": ["build/op.so"]})
        # A capability whose every file is kept has nothing an author writes: what was built from its sources
        # is all a knockout can withhold, and it still says whether a check watches the kept code.
        native["capabilities"][0]["files"] = ["ext/op.cu"]
        self.assertEqual(validity.withheld(native, built), {"k": ["build/op.so"]})

    def test_the_contract_says_which_functions_of_a_shared_file_are_a_leafs(self):
        plan = self.plan()
        self.assertEqual(validity.exclusive_sources(plan), {"a": ["own.py"], "b": []})
        self.assertEqual(validity.shared_sources(plan), {"a": ["shared.py"], "b": ["shared.py"]})
        # A function or a method that the contract states for the leaf; and for a class it states, the public
        # methods of the class's own body that it states by name for no other capability.
        self.assertEqual(validity.contract_functions(plan, self.root), {
            "a": {"shared.py": ["Box.a_get", "a_one", "a_two"]},
            "b": {"shared.py": ["Box.__init__", "Box.b_get", "Box.other", "b_one", "b_two"]}})
        sources = validity.knockout_sources(plan, self.root)
        self.assertEqual({leaf: (list(files), files.only) for leaf, files in sources.items()}, {
            "a": (["own.py", "shared.py"], {"shared.py": ["Box.a_get", "a_one", "a_two"]}),
            "b": (["shared.py"], {"shared.py": ["Box.__init__", "Box.b_get", "Box.other", "b_one", "b_two"]})})
        # Neither leaf is one in which a knockout has nothing to replace, so no designer is told so.
        self.assertEqual(leaf_test_design._nothing_to_knock_out(self.root, plan, ["a", "b"]), set())

    def test_a_knockout_replaces_the_leafs_functions_in_a_shared_file_and_nothing_else(self):
        # Before: a file that several capabilities are mapped to was no leaf's own, so no knockout touched it
        # and a test of a leaf whose code lives there counted without any evidence.
        for leaf, mine, others in (("a", ("a_one", "a_two"), ("b_one", "b_two")), ("b", ("b_one", "b_two"), ("a_one", "a_two"))):
            module = loaded(self.knocked(leaf))
            # What the module runs while it is imported still runs, with both leaves' functions.
            self.assertEqual((module.TABLE, module.LOADED, module.__doc__),
                             ({"a": 2, "b": 20}, ["shared"], "A module two capabilities share."))
            for name in mine:  # the leaf's own functions raise when a test calls them
                with self.assertRaisesRegex(NotImplementedError, "nanolize knockout"):
                    getattr(module, name)(1)
            # Another leaf's functions, the private helper both use and a function the contract states for
            # nobody are as they were written.
            self.assertEqual([getattr(module, name)(1) for name in others], [2, 2] if leaf == "b" else [20, -1])
            self.assertEqual((module._helper(1), module.unstated(5)), (2, 5))
        # A method is the leaf's in its own class: a method of the same name in another class is not, and a
        # private method of a class that is the leaf's is not either.
        a, b = loaded(self.knocked("a")), loaded(self.knocked("b"))
        self.assertEqual((a.Box().b_get(), a.Box().other(), a.Lid().a_get(), a.Box()._kept()), ("b", "other", "lid", "kept"))
        with self.assertRaisesRegex(NotImplementedError, "nanolize knockout"):
            a.Box().a_get()
        with self.assertRaisesRegex(NotImplementedError, "nanolize knockout"):
            b.Box()  # the class is b's, with its constructor
        self.assertEqual((b.Lid().a_get(), b.Box.a_get(None), b.Box._kept(None)), ("lid", "a", "kept"))
        # The text of every other statement is what a knockout of the whole file leaves of it too: only the
        # raise is not there.
        whole = validity.written(validity._Knockout().knock(ast.parse(SHARED)))
        raising = "        if not _nanolize_importing():\n            raise NotImplementedError('nanolize knockout')\n"
        self.assertEqual(self.knocked("a").replace(raising, "").replace(raising.replace("        ", "    ", 2), ""),
                         whole.replace(raising, "").replace(raising.replace("        ", "    ", 2), ""))
        self.assertEqual((whole.count("raise NotImplementedError"), self.knocked("a").count("raise NotImplementedError"),
                          self.knocked("b").count("raise NotImplementedError")), (13, 4, 5))
        # The plain knockout (bodies replaced, what the module runs at import kept) keeps to the same functions.
        plain = self.knocked("a", guarded=False)
        self.assertEqual(plain.count("raise NotImplementedError"), 2)  # a_two and Box.a_get: a_one runs at import
        self.assertIn("def b_two(value):\n    return -value\n", plain)

    def test_a_test_fails_under_its_own_leafs_knockout_and_passes_under_the_other_leafs(self):
        baseline = scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True, check_validation=POLICY,
                                                      _require_readiness=False)
        matrix = baseline["validity"]["matrix"]
        killed, survived = {"outcome": "killed", "kill_kind": "behavior"}, {"outcome": "survived"}
        self.assertEqual(matrix["a-test"], {"a": killed, "b": survived})
        self.assertEqual(matrix["b-test"], {"a": survived, "b": killed})
        # A leaf with a file of its own and functions in a shared one: both are knocked out.
        self.assertEqual(matrix["a-own"], {"a": killed, "b": survived})
        # A check of what the module makes at import, and of a function that is nobody's, fails under neither:
        # no valid test of b, and said so (it was valid without evidence while nothing of b could be knocked out).
        # The pair of the leaf it is a test of names what the knockout replaced in the shared file; a pair
        # of a leaf it is no test of stays as short as it was.
        replaced = ["shared.py:" + name for name in ("Box.__init__", "Box.b_get", "Box.other", "b_one", "b_two")]
        self.assertEqual(matrix["b-table"], {"a": survived, "b": {**survived, "replaced": replaced}})
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"], {"a": ["a-own", "a-test"], "b": ["b-test"]})
        weak = [issue for issue in baseline["validity"]["issues"]
                if issue["code"] == "check_not_discriminative" and issue["capabilities"] == ["b"]]
        self.assertEqual([issue["check"] for issue in weak], ["b-table"])
        # Before: the issue said only that the check still passed, which reads as a weak test also where the
        # knockout did not reach what the check runs.
        self.assertEqual(weak[0]["detail"], "The check still passed when this leaf's functions were knocked out."
                         + validity.SHARED_SURVIVAL)
        self.assertIn("is not shown to be weak by this", validity.SHARED_SURVIVAL)
        self.assertFalse([issue for issue in baseline["validity"]["issues"] if issue["code"] == "leaf_knockout_not_assessable"])
        # The record says what such a knockout shows: a group of functions is watched, not each of them.
        self.assertEqual(baseline["validity"]["limitations"][0], validity.BY_CONTRACT)
        self.assertIn("this group of functions is watched, not each of them", validity.BY_CONTRACT)

    def test_without_a_contract_or_a_shared_file_every_knockout_is_what_it_was(self):
        # No graph contract: nothing says whose a function of a shared file is, and nothing of it is read.
        with patch.object(graph_contract, "definitions", side_effect=AssertionError("read")):
            plan = self.plan(contract=False)
            self.assertEqual(validity.contract_functions(plan, self.root), {})
            sources = validity.knockout_sources(plan, self.root)
            self.assertEqual(({leaf: list(files) for leaf, files in sources.items()}, [files.only for files in sources.values()]),
                             (validity.exclusive_sources(plan), [None, None]))
            self.assertEqual(leaf_test_design._nothing_to_knock_out(self.root, plan, ["a", "b"]), {"b"})
            # A contract, and no file that two selected capabilities share: nothing is read either.
            alone = self.plan(shared=False)
            self.assertEqual(validity.contract_functions(alone, self.root), {})
            self.assertEqual({leaf: (list(files), files.only) for leaf, files in validity.knockout_sources(alone, self.root).items()},
                             {"a": (["own.py"], None), "b": (["shared.py"], None)})
            # A plan that was put together by hand, without a manifest, is one without a contract.
            bare = {"selection": plan["selection"], "capabilities": plan["capabilities"]}
            self.assertEqual(validity.contract_functions(bare, self.root), {})
            baseline = scoped.capture_capability_baseline(self.root, plan, allow_execution=True, check_validation=POLICY,
                                                          _require_readiness=False)
        matrix = baseline["validity"]["matrix"]
        unassessable = {"outcome": "not_assessable", "reason": "no_exclusive_python_source"}
        self.assertEqual((matrix["b-test"], matrix["a-test"]["b"]), ({"a": {"outcome": "survived"}, "b": unassessable}, unassessable))
        usual = ("Knockouts replace function bodies of Python files owned by one selected leaf; "
                 "shared files and other languages are not assessed.")
        self.assertEqual(baseline["validity"]["limitations"][0], usual)
        # A contract and a shared file, and no function of it that the contract assigns to a leaf: every
        # knockout is what it was, and so is the sentence. (Before, a shared Python file alone changed it.)
        manifest = self.manifest()
        for node in manifest["capabilities"][1:]:
            node["interface"] = ["Public callable own.a_own()"] if node["id"] == "a" else ["Public name shared.TABLE"]
        nothing = plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual((validity.contract_functions(nothing, self.root), any(validity.shared_sources(nothing).values())),
                         ({}, True))
        baseline = scoped.capture_capability_baseline(self.root, nothing, allow_execution=True, check_validation=POLICY,
                                                      _require_readiness=False)
        self.assertEqual(baseline["validity"]["limitations"][0], usual)
        self.assertFalse([pair for row in baseline["validity"]["matrix"].values() for pair in row.values() if "replaced" in pair])
        # A check that passes the knockout of a leaf's own file there is said to have passed, and no more:
        # the sentence on a shared file is for a pair that records what was replaced in one.
        self.assertEqual([issue["detail"] for issue in baseline["validity"]["issues"]
                          if issue["code"] == "check_not_discriminative" and issue["check"] == "a-test"],
                         ["The check still passed when this leaf's functions were knocked out."])
        # A file knocked out whole is written as it always was, whatever the transformer is given beside it.
        text = validity.written(validity._Knockout().knock(ast.parse(SHARED)))
        self.assertEqual(text, validity.written(validity._Knockout().knock(ast.parse(SHARED), None)))
        slowed = validity.written(validity._Slowdown(1.0).slow(ast.parse(SHARED)))
        self.assertEqual(slowed, validity.written(validity._Slowdown(1.0).slow(ast.parse(SHARED), None)))

    def test_a_leaf_whose_names_are_no_functions_of_the_shared_file_stays_without_a_knockout(self):
        # b's contract states a constant of the shared file, a name the source does not define there and a
        # function of a file that is not b's: nothing of b can be replaced, as before, and its designer is told so.
        manifest = self.manifest()
        next(node for node in manifest["capabilities"] if node["id"] == "b")["interface"] = [
            "Public name shared.TABLE", "Public callable shared.missing()", "Public name own.a_own"]
        plan = plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(validity.contract_functions(plan, self.root), {"a": {"shared.py": ["Box.a_get", "a_one", "a_two"]}})
        self.assertEqual((list(validity.knockout_sources(plan, self.root)["b"]), validity.knockout_sources(plan, self.root)["b"].only),
                         ([], None))
        self.assertEqual(leaf_test_design._nothing_to_knock_out(self.root, plan, ["a", "b"]), {"b"})

    def test_a_leaf_without_a_file_of_its_own_gets_no_performance_files_though_a_knockout_replaces_its_functions(self):
        # b's only code is functions the contract assigns to it in a file it shares. A knockout replaces them;
        # performance files are written, and claims measured, for a leaf that owns a Python file alone, as
        # before: what says so reads the plan and no tree.
        plan, targets, claims = self.plan(), leaf_test_design.performance_targets, leaf_test_design.claim_targets
        self.assertEqual(validity.knockout_sources(plan, self.root)["b"].only,
                         {"shared.py": ["Box.__init__", "Box.b_get", "Box.other", "b_one", "b_two"]})
        self.assertEqual(targets(plan, {}), (["a"], {"b": "no_exclusive_source"}))
        on_b, on_a = {"id": "claim-1", "capability": "b", "device": "cpu"}, {"id": "claim-2", "capability": "a", "device": "cpu"}
        # (a claim that is given carries its place in the owner's list, which the design's cap serves the claims by)
        self.assertEqual(claims(plan, {}, [on_b, on_a]),
                         (["a"], {"a": [{**on_a, "position": 1}]}, {"claim-1": "no_exclusive_source"}))
        with patch.object(validity, "knockout_sources", side_effect=AssertionError("a tree was read")), \
                patch.object(validity, "contract_functions", side_effect=AssertionError("a tree was read")):
            self.assertEqual((targets(plan, {})[0], claims(plan, {}, [on_b])[0]), (["a"], []))

    def test_the_freeze_step_the_submit_check_and_the_estimate_give_a_claim_one_answer(self):
        # Before: the freeze step asked which capabilities can carry a benchmark with the originals' tree, in
        # which a knockout can replace the functions of a leaf that owns no file alone, and designed a
        # benchmark for a claim on such a leaf; the check when the job is submitted and the estimate on the
        # page read the plan alone and said that the claim is not measured. Now the three read the same.
        from test_design_calls_performance import DesignCallsWithPerformanceTests
        from test_performance_declared import claim, settings
        from nanolize import execution

        def job(setting):
            """A job whose original has core.py for two capabilities: core, whose only code is its function
            there, and extra, which has extra.py besides. Its freeze step with ``setting``: (the job, its plan)."""
            case = DesignCallsWithPerformanceTests("design")
            case.setUp()
            self.addCleanup(case.doCleanups)
            (case.base / "core.py").write_text("def run(value):\n    return value * 2\n\n\ndef more(value):\n    return value + 1\n")
            (case.base / "extra.py").write_text("def export(value):\n    return str(value)\n")
            next(node for node in case.plan["capabilities"] if node["id"] == "extra")["files"] = ["core.py", "extra.py"]
            case.plan["inventory"] = ["core.py", "extra.py"]
            case.plan["manifest"]["capabilities"] = [
                {"id": "core", "surface": "external", "interface": ["Public callable core.run(value)"]},
                {"id": "extra", "surface": "external",
                 "interface": ["Public callable extra.export(value)", "Public callable core.more(value)"]}]
            case.config["performance"] = setting
            with patch.object(execution, "_event"), patch("nanolize.leaf_test_design._private_repository"), \
                    patch("nanolize.leaf_test_validity._lend_built"), \
                    patch("nanolize.leaf_test_design.design_tests", side_effect=case.designers()), \
                    patch("nanolize.leaf_test_design.commit_tests"), \
                    patch("nanolize.leaf_test_design._with_tests", side_effect=lambda manifest, tests, tree: manifest), \
                    patch.object(execution, "_replan", side_effect=lambda config, tree, manifest, like=None: case.plan):
                execution._freeze_designed_tests(case.config, case.plan, case.baseline, case.base, case.base, call={})
            return case, case.plan

        on_core, on_extra = claim(1, "core"), claim(2, "extra")
        declared = settings(on_core, on_extra, scope="declared")
        case, plan = job(declared)
        # In the job's tree a knockout of core replaces its function: reading it would make core measurable.
        sources = validity.knockout_sources(plan, case.base)
        self.assertEqual((list(sources["core"]), sources["core"].only), (["core.py"], {"core.py": ["run"]}))
        policy = case.config["check_validation"]
        said = leaf_test_design.claim_targets(plan, policy, performance.claims(case.config))
        self.assertEqual((said[0], list(said[1]), said[2]), (["extra"], ["extra"], {"claim-1": "no_exclusive_source"}))
        # The freeze step: the sessions it asks for performance files, and what its contract says of each claim.
        self.assertEqual(case.asked[0]["measure"], said[0])
        reasons = {item["id"]: item.get("reason") for item in case.contract()["claims"]}
        self.assertEqual((reasons["claim-1"], reasons["claim-2"] in said[2].values()), ("no_exclusive_source", False))
        # The check when the job is submitted: a job whose only claim is the one on core asks its designers
        # for nothing, so nothing they lack refuses it; with the claim on extra it is held to what they need.
        off = {"design": False, "runner_argv": None}
        submitted = lambda *claims: execution._unconfigured_performance(  # noqa: E731
            {**case.config, "performance": settings(*claims, scope="declared")}, plan, off)
        self.assertIsNone(submitted(on_core))
        self.assertIn("the leaf test design, whose designers write its benchmarks, is off", submitted(on_core, on_extra))
        # The estimate: one session for performance files, for one claim.
        estimate = leaf_test_design.freeze_estimate(case.base, plan, {"design": True, "budget_seconds": 60},
                                                    {"leaves": 2, "checks": 1}, declared)
        self.assertEqual((estimate["performance_leaves"], estimate["performance_claims"]), (len(said[0]), 1))
        # A job that measures its leaves: the same leaf, at the freeze step and in the estimate.
        measured = performance.normalize({"scope": "leaves"})
        case, plan = job(measured)
        able, without = leaf_test_design.performance_targets(plan, policy)
        self.assertEqual((able, without), (["extra"], {"core": "no_exclusive_source"}))
        self.assertEqual((case.asked[0]["measure"], {leaf: item["reason"] for leaf, item in case.contract()["leaves"].items()}),
                         (able, {"core": "no_exclusive_source", "extra": "no_accepted_file"}))
        estimate = leaf_test_design.freeze_estimate(case.base, plan, {"design": True, "budget_seconds": 60},
                                                    {"leaves": 2, "checks": 1}, measured)
        self.assertEqual(estimate["performance_leaves"], len(able))

    def test_a_plain_knockout_names_what_it_kept_and_what_it_replaced_of_the_leaf_alone(self):
        # shared.py runs a_one, b_one and the helper of both while it is imported: a plain knockout keeps the
        # three. A check that passes a's is told which of a's functions were left working, and which were
        # replaced: not the functions of b or of nobody, which a's knockout never touches.
        runs = validity._tree_runs

        def plain(root, commit, snapshot, tree, knocked, names, *rest, **options):
            return runs(root, commit, snapshot, tree, knocked, names, *rest, **{**options, "guarded": not knocked})
        with patch.object(validity, "_tree_runs", plain):
            baseline = scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True, check_validation=POLICY,
                                                          _require_readiness=False)
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["a-test"]["a"], {"outcome": "survived", "kept": ["a_one"],
                                                 "replaced": ["shared.py:Box.a_get", "shared.py:a_two"]})
        self.assertEqual(matrix["b-test"]["b"], {"outcome": "survived", "kept": ["b_one"], "replaced": [
            "shared.py:Box.__init__", "shared.py:Box.b_get", "shared.py:Box.other", "shared.py:b_two"]})
        self.assertEqual(matrix["a-test"]["b"], {"outcome": "survived", "kept": ["b_one"]})  # no test of b

    def test_a_pair_names_each_replaced_function_once_and_so_many_of_them_at_most(self):
        # b_two is defined three times in the shared file (the function, and one of two under an ``if``).
        # Before, the pair named it once for each statement, and counted it so.
        (self.root / "shared.py").write_text(SHARED + "\n\nif LOADED:\n    def b_two(value):\n        return -value\n"
                                             "else:\n    def b_two(value):\n        return value\n")
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "twice"]):
            run(*argv, cwd=self.root)
        names = ["shared.py:" + name for name in ("Box.__init__", "Box.b_get", "Box.other", "b_one", "b_two")]
        for most, pair in ((validity.MAX_REPLACED, {"replaced": names}), (2, {"replaced": names[:2], "replaced_more": 3})):
            with patch.object(validity, "MAX_REPLACED", most):
                baseline = scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True,
                                                              check_validation=POLICY, _require_readiness=False)
            self.assertEqual(baseline["validity"]["matrix"]["b-table"]["b"], {"outcome": "survived", **pair})
        self.assertEqual(validity.MAX_REPLACED, 12)

    def test_the_designer_of_a_leaf_in_a_shared_file_is_told_which_functions_its_knockout_replaced(self):
        # Before: a file that passed the knockout of such a leaf went back with the bare code, and nothing
        # said that in a shared file only the functions the contract assigns to the leaf are replaced. A
        # designer that reached the leaf another way could not tell that from a weak assertion.
        note = leaf_test_design._knockout_notes
        pair = {"outcome": "survived", "replaced": ["shared.py:Box.a_get", "shared.py:a_one"], "replaced_more": 3}
        said, = note("no_behavioral_knockout_failure", pair)
        self.assertEqual(said, leaf_test_design.SHARED_NOTE % "shared.py:Box.a_get, shared.py:a_one and 3 more")
        self.assertIn("the knockout replaces only the functions the contract assigns to the leaf: shared.py:Box.a_get", said)
        # Beside what else such a rejection says, and for no other code or pair.
        loaded, shared = note("no_behavioral_knockout_failure", pair, ["shared.a_one"])
        self.assertEqual((loaded[:45], shared), ("The file calls the project while it is loaded", said))
        kept, shared = note("no_behavioral_knockout_failure", {**pair, "kept": ["a_one"]})
        self.assertEqual((kept[:54], shared), ("The knockout left these functions of the leaf working,", said))
        self.assertEqual((note("no_behavioral_knockout_failure", {"outcome": "survived"}), note("not_light", pair)), ((), ()))
        # In a design: a test of a that enters through the contract and calls no function of a.
        (self.root / "tests").mkdir()
        (self.root / "tests/run_one.py").write_text(RUN_ONE)
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "runner"]):
            run(*argv, cwd=self.root)
        base = self.root.parent
        (base / "designer.py").write_text(
            "import json, sys\npayload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
            "content = 'import shared\\n\\n\\ndef test_box():\\n    assert shared.Box(3).value == 3\\n'\n"
            "open(sys.argv[1], 'w').write(json.dumps({'tests': [{'path': payload['directory'] + 'test_box.py', 'content': content,\n"
            "                                                    'features': [], 'knowledge_ids': []}]}))\n")
        runner = effort_runner.normalize_runner_config({"runner_argv": [sys.executable, "-B", str(base / "designer.py"), "{result_path}"]})
        template = {"argv": [sys.executable, "-B", "tests/run_one.py", "{test_file}", "{junit_path}"], "env": {"PYTHONPATH": "."}}
        _, commit, directory, identity = leaf_test_design._setup(self.root, "HEAD", base / "state", "tests")
        tree = leaf_test_design._private_repository(self.root, commit, directory / "tree")
        accepted, rejected, _, _ = leaf_test_design.design_tests(
            tree, commit, plan_capabilities(tree, self.manifest(), excluded=[]), ["a"],
            validity.validate_policy({"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": True}),
            leaf_test_design._template(template), directory, identity, runner, None, 1, time.time() + 600)
        self.assertEqual((accepted, [(item["path"].rsplit("/", 1)[1], item["reasons"]) for item in rejected]), ([], [
            ("test_box.py", ["no_behavioral_knockout_failure",
                             leaf_test_design.SHARED_NOTE % "shared.py:Box.a_get, shared.py:a_one, shared.py:a_two"])]))

    def test_a_function_defined_under_except_or_finally_is_the_leafs_too(self):
        text = ("try:\n    from fast import a_load\nexcept ImportError:\n    def a_load(value):\n        return value\n"
                "finally:\n    def a_last(value):\n        return value\n\n\ndef b_load(value):\n    return value\n")
        module = ast.parse(text)
        chosen = validity._named_functions(module, ["a_load", "a_last"])
        self.assertEqual(len(chosen), 2)
        knocked = loaded(validity.written(validity._Knockout().knock(module, chosen)))
        for name in ("a_load", "a_last"):
            with self.assertRaisesRegex(NotImplementedError, "nanolize knockout"):
                getattr(knocked, name)(1)
        self.assertEqual(knocked.b_load(3), 3)

    def test_a_slowdown_leaves_what_another_capabilitys_async_function_defines(self):
        # An async function is never slowed itself, and a plain function it defines is: where the async
        # function is the leaf's. One that another capability's async function defines is as it is written.
        text = ("async def a_wait():\n    def a_inner():\n        return 1\n    return a_inner()\n\n\n"
                "async def b_wait():\n    def b_inner():\n        return 2\n    return b_inner()\n")
        module = ast.parse(text)
        slowdown = validity._Slowdown(1.0)
        slowed = validity.written(slowdown.slow(module, validity._named_functions(module, ["a_wait"])))
        self.assertEqual(slowdown.bodies, 1)
        self.assertIn("    def b_inner():\n        return 2\n", slowed)
        self.assertNotIn("    def a_inner():\n        return 1\n", slowed)

    def test_a_slowdown_slows_the_same_functions(self):
        module = ast.parse(SHARED)
        chosen = validity._named_functions(module, ["a_one", "a_two", "Box.a_get"])
        slowdown = validity._Slowdown(1.0)
        text = validity.written(slowdown.slow(module, chosen))
        self.assertEqual((slowdown.bodies, text.count("_nanolize_slow_exit(_nanolize_started)")), (4, 5))  # a_two's twice() too
        slowed = loaded(text)
        self.assertEqual((slowed.TABLE, slowed.a_one(1), slowed.a_two(2), slowed.b_one(1), slowed.Box().a_get()),
                         ({"a": 2, "b": 20}, 2, 4, 20, "a"))
        for name, wrapped in (("a_one", True), ("a_two", True), ("b_one", False), ("b_two", False), ("_helper", False),
                              ("unstated", False)):
            self.assertEqual("_nanolize_started" in getattr(slowed, name).__code__.co_varnames, wrapped, name)
        self.assertEqual(["_nanolize_started" in method.__code__.co_varnames
                          for method in (slowed.Box.a_get, slowed.Box.b_get, slowed.Lid.a_get)], [True, False, False])
        # The criterion trial of a benchmark file of a leaf that has a file of its own is given the same files
        # and functions as the knockout. A leaf without one is given nothing, with the contract as without:
        # no benchmark is written for it (performance_targets), and one that came here is not measured.
        asked, arms = [], []
        def batch(root, original, third, files, sources, *rest):
            asked.append((third, sources))
            arms.append(original)
            return {}, {"kind": "local"}, "budget_exhausted"
        path = "tests/nanolize_contracts/%s/bench_one.py"
        files = [{"path": path % leaf, "capability": leaf, "functions": [{"name": "bench_one", "measures": "One call."}],
                  "check": performance.benchmark_check(TEMPLATE, [sys.executable, "-B"], "performance-%s-1" % leaf, leaf, path % leaf)}
                 for leaf in ("a", "b")]
        with patch.object(performance, "_batch", batch):
            performance.trial(self.root, self.plan(), files, QUICK, {"light_seconds": 60}, time.time() + 60)
            performance.trial(self.root, self.plan(contract=False), files, QUICK, {"light_seconds": 60}, time.time() + 60)
        # The original's arm of a design's trial names what the job's baseline recorded of the entries the
        # original's preparation left (a generated module), so that its exports are lent them; without a
        # record the arm is as it was.
        self.assertEqual([sorted(arm) for arm in arms], [["commit", "root"]] * 2)
        left = [{"path": "generated.py", "kind": "file", "sha256": "0" * 64, "bytes": 1}]
        with patch.object(performance, "_batch", lambda root, original, *rest: (arms.append(original), ({}, {"kind": "local"}, "budget_exhausted"))[1]):
            performance.trial(self.root, self.plan(), files, QUICK, {"light_seconds": 60}, time.time() + 60, prepared=left)
        self.assertEqual(arms[-1]["prepared"], left)
        functions, factor = ["Box.a_get", "a_one", "a_two"], performance.slowdown_factor(QUICK)
        self.assertEqual(asked, [({"slow": factor, "only": {"a": {"shared.py": functions}}}, {"a": ["own.py", "shared.py"], "b": []}),
                                 ({"slow": factor}, {"a": ["own.py"], "b": []})])


# A project whose workloads take the time they say (test_performance_measure.STEADY): one module, shared by
# two capabilities, with a function of each, and a module that is the first capability's alone.
WORK = ("from pkg import steady\n\n\ndef work_a():\n    steady.spend(0.02)\n\n\ndef work_b():\n    steady.spend(0.02)\n")
BENCH = '''from pkg import steady

steady.install()  # before the project is imported: what is loaded from here on reads this clock

from pkg import shared  # noqa: E402


def bench_mine():
    """A call of 0.02 seconds in a function of this leaf, in the file it shares."""
    shared.work_a()


def bench_other():
    """A call of 0.02 seconds in a function of the other leaf, in the same file."""
    shared.work_b()
'''
BENCH_PATH = "tests/nanolize_contracts/%s/bench_shared.py"


class SharedFileTrialTests(unittest.TestCase):
    def test_a_leaf_with_a_file_of_its_own_is_slowed_in_its_functions_of_a_shared_file_too(self):
        # Before: a slowdown slowed the files that are the leaf's alone, so a benchmark that spends its time
        # in a function of the leaf in a file it shares could not be a criterion (slowdown_not_detected).
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "tree"
        files = {"pkg/__init__.py": "", "pkg/own.py": "def own_a():\n    return 1\n", "pkg/shared.py": WORK,
                 "pkg/steady.py": STEADY, BENCH_PATH % "a": BENCH, BENCH_PATH % "b": BENCH}
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        for argv in (["init", "-q", "."], ["add", "-A"],
                     ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "original"]):
            run(*argv, cwd=root)
        nodes = [{"id": "a", "files": ["pkg/own.py", "pkg/shared.py"], "parent": None},
                 {"id": "b", "files": ["pkg/shared.py"], "parent": None}]
        plan = {"selection": {"kept": ["a", "b"]}, "capabilities": nodes, "inventory": sorted(files)[:4],
                "manifest": {"capabilities": [
                    {"id": "a", "surface": "external", "interface": ["Public callable pkg.shared.work_a()",
                                                                     "Public callable pkg.own.own_a()"]},
                    {"id": "b", "surface": "external", "interface": ["Public callable pkg.shared.work_b()"]}]}}
        functions = [{"name": "bench_mine", "measures": "A call of 0.02 seconds in a function of this leaf, in the file it shares."},
                     {"name": "bench_other", "measures": "A call of 0.02 seconds in a function of the other leaf, in the same file."}]
        asked = [{"path": BENCH_PATH % leaf, "capability": leaf, "functions": functions,
                  "check": performance.benchmark_check(TEMPLATE, [sys.executable, "-B"], "performance-%s-1" % leaf, leaf,
                                                       BENCH_PATH % leaf)} for leaf in ("a", "b")]
        mine, other = performance.trial(root, plan, asked, QUICK, {"light_seconds": 60}, time.time() + 600)["files"]
        cases = {case["function"]: (case["criterion"], case.get("reason"), case.get("slowed_percent")) for case in mine["cases"]}
        self.assertEqual((mine["reason"], cases), (None, {"bench_mine": (True, None, 100.0),
                                                          "bench_other": (False, "slowdown_not_detected", 0.0)}))
        # A leaf whose only code is its functions in the shared file is not slowed, as before: it has no
        # benchmark in a job (leaf_test_design.performance_targets), and one that is tried says why.
        self.assertEqual((other["reason"], [case["reason"] for case in other["cases"]]),
                         ("no_exclusive_python_source", ["no_exclusive_python_source"] * 2))
        # Without the contract the leaf's own file alone is slowed, as it was.
        bare = {key: value for key, value in plan.items() if key != "manifest"}
        mine, = performance.trial(root, bare, asked[:1], QUICK, {"light_seconds": 60}, time.time() + 600)["files"]
        self.assertEqual((mine["reason"], [(case["criterion"], case.get("reason")) for case in mine["cases"]]),
                         (None, [(False, "slowdown_not_detected")] * 2))


class DefinitionTests(unittest.TestCase):
    """graph_contract.definitions: where the source defines a name of a contract."""

    FILES = {
        "pkg/__init__.py": ("from .core import read, Reader\nfrom ._util import clamp as limit\nfrom . import report\n"
                            "from .loop import *\nimport os\nVERSION = '1'\nalias = read\n"),
        "pkg/core.py": ("from ._util import clamp\n\n\ndef read(config, key):\n    return config[key]\n\n\n"
                        "class Reader(dict):\n    def load(self, name):\n        return clamp(len(name))\n\n"
                        "    def _hidden(self):\n        pass\n\n    @property\n    def size(self):\n        return 1\n\n"
                        "    class Inner:\n        def deep(self):\n            pass\n\n"
                        "    if True:\n        def guarded(self):\n            pass\n"),
        "pkg/_util.py": "def clamp(value, low=0, high=10):\n    return max(low, min(high, value))\n",
        "pkg/report.py": "def render(rows):\n    return str(rows)\n\n\nclass Table(dict):\n    pass\n",
        "pkg/loop.py": "__all__ = ['spin']\n\n\ndef spin():\n    pass\n\n\ndef hidden():\n    pass\n",
        "pkg/a.py": "from .b import ring\n", "pkg/b.py": "from .a import ring\n",
        "pkg/broken.py": "def (:\n"}

    def test_a_name_is_followed_to_the_statement_that_defines_it(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for name, text in self.FILES.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        names = ["pkg.read", "pkg.Reader", "pkg.Reader.load", "pkg.Reader.size", "pkg.Reader._hidden", "pkg.Reader.Inner.deep",
                 "pkg.Reader.guarded", "pkg.limit", "pkg.core.read", "pkg.report.render", "pkg.report.Table", "pkg.spin",
                 # No statement of the source defines these as a function or a class.
                 "pkg", "pkg.core", "pkg.report", "pkg.VERSION", "pkg.alias", "pkg.os", "pkg.os.getcwd", "pkg.hidden",
                 "pkg.Reader.keys", "pkg.read.inner", "pkg.a.ring", "pkg.broken.name", "pkg.nothing", "other.read", "read"]
        found = graph_contract.definitions(root, set(self.FILES), names, graph_contract.module_evidence(names))
        self.assertEqual(found, {
            "pkg.read": ("pkg/core.py", ("read",), "function"),               # through the package that passes it on
            "pkg.Reader": ("pkg/core.py", ("Reader",), "class"),
            "pkg.Reader.load": ("pkg/core.py", ("Reader", "load"), "function"),
            "pkg.Reader.size": ("pkg/core.py", ("Reader", "size"), "function"),  # a property is a function of the class
            "pkg.Reader._hidden": ("pkg/core.py", ("Reader", "_hidden"), "function"),
            "pkg.Reader.Inner.deep": ("pkg/core.py", ("Reader", "Inner", "deep"), "function"),
            "pkg.Reader.guarded": ("pkg/core.py", ("Reader", "guarded"), "function"),
            "pkg.limit": ("pkg/_util.py", ("clamp",), "function"),             # under the name its file gives it
            "pkg.core.read": ("pkg/core.py", ("read",), "function"),
            "pkg.report.render": ("pkg/report.py", ("render",), "function"),
            "pkg.report.Table": ("pkg/report.py", ("Table",), "class"),
            "pkg.spin": ("pkg/loop.py", ("spin",), "function")})                # through a star import, as it exports


if __name__ == "__main__":
    unittest.main()
