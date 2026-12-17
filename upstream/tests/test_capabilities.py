# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify budgets against actual source units, closure and frozen check scopes."""

import copy
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from nanolize import scopes
from nanolize.capabilities import (
    _plan_from_inventory,
    classify_checks,
    discover_capabilities,
    plan_capabilities,
    replan,
    source_inventory,
)


class CapabilityPlanningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nanolize-capabilities-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, lines in [
            ("core.py", 5),
            ("shared.py", 10),
            ("big.py", 40),
            ("small.py", 10),
            ("deep.py", 5),
            ("unmapped.py", 3),
        ]:
            (self.root / name).write_text("# source\n" * lines)
        self.manifest = {
            "schema_version": 1,
            "name": "Small engine",
            "goal": "Generate useful output",
            "capabilities": [
                {"id": "app", "label": "Workflow", "required": True},
                {
                    "id": "core",
                    "label": "Core",
                    "parent": "app",
                    "required": True,
                    "paths": ["core.py"],
                },
                {
                    "id": "shared",
                    "label": "Common runtime",
                    "parent": "app",
                    "paths": ["shared.py"],
                },
                {
                    "id": "big",
                    "label": "Large extension",
                    "parent": "app",
                    "depends_on": ["shared"],
                    "paths": ["big.py"],
                },
                {
                    "id": "small",
                    "label": "Small extension",
                    "parent": "app",
                    "depends_on": ["shared"],
                    "paths": ["small.py"],
                },
                {
                    "id": "deep",
                    "label": "Derived extension",
                    "parent": "small",
                    "paths": ["deep.py"],
                },
            ],
            "checks": [
                {"name": "base", "argv": [sys.executable, "-c", "pass"], "capabilities": ["core"]},
                {
                    "name": "extensions",
                    "argv": [sys.executable, "-c", "pass"],
                    "capabilities": ["big", "small"],
                },
                {
                    "name": "small",
                    "argv": [sys.executable, "-c", "pass"],
                    "capabilities": ["small"],
                    "role": "contract",
                },
            ],
        }

    def plan(self, **kwargs):
        return plan_capabilities(self.root, self.manifest, **kwargs)

    def test_a_plan_is_complete_where_its_selection_does_not_use_what_could_not_be_parsed(self):
        # mypy: test-data/unit/lib-stub/blocker.pyi is source by its name and written not to parse. The plan
        # of every selection was incomplete for it. A plan now keeps what its snapshot was incomplete for and
        # is complete where its selection's run uses none of those files.
        import os
        import subprocess
        from nanolize.capabilities import held_findings, replan, unused_lines
        (self.root / "stubs").mkdir()
        (self.root / "stubs" / "blocker.py").write_text("def broken(\n")
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        from nanolize.repository import fingerprint
        finding = {"code": "unparsable", "path": "stubs/blocker.py", "kind": "source", "blocking": True,
                   "message": "Python analysis unavailable for stubs/blocker.py: SyntaxError",
                   # what was read of the file: a candidate's finding is the original's own where it is the same
                   "sha256": fingerprint(b"def broken(\n")}
        out = plan_capabilities(self.root, self.manifest, excluded=["stubs"])
        self.assertEqual((out["complete"], out["findings"], held_findings(out)), (True, [finding], []))
        self.assertTrue(out["size_measurement"]["complete"])  # its bytes were read and are counted
        self.assertEqual(out["warnings"], [finding["message"]])  # the inventory's warnings, as they were
        self.assertEqual(unused_lines(out), [
            "Not read or not parsed when the original was read, and no reason against this selection, which does "
            "not use it: stubs/blocker.py."])
        kept = plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual((kept["complete"], held_findings(kept), unused_lines(kept)), (False, [finding], []))
        # A file that no capability owns is kept with every selection.
        del self.manifest["capabilities"][-1]
        unowned = plan_capabilities(self.root, self.manifest, excluded=["big"])
        self.assertEqual((unowned["complete"], held_findings(unowned)), (False, [finding]))
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        # A saved plan is recomputed from its own frozen inputs, its findings among them, and for another
        # selection it is decided again.
        frozen = lambda plan: {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(replan(out), frozen(out))
        self.assertEqual(replan(out, excluded=[]), frozen(kept))
        # A plan of a complete snapshot has no such key, like every plan saved before findings were recorded.
        (self.root / "stubs" / "blocker.py").write_text("VALUE = 1\n")
        plain = plan_capabilities(self.root, self.manifest, excluded=["stubs"])
        self.assertNotIn("findings", plain)
        self.assertEqual(replan(plain), frozen(plain))
        earlier = {**frozen(out), "complete": False}
        del earlier["findings"]  # as an earlier version saved it: incomplete for every selection
        self.assertEqual(replan(earlier), earlier)
        # A link that leads nowhere: used where it is a test's or a dependency file's, where it may be production
        # source of a capability that is kept or of none, or where a check that is not retired names it.
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        for name in ("tests/data/gone.bin", "stubs/gone.py", "loose.py", "notes/gone.txt", "data/gone.bin"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            os.symlink("nowhere", self.root / name)
        self.manifest["checks"].append({"name": "data", "argv": [sys.executable, "-c", "pass", "data"],
                                        "capabilities": ["core"]})
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        linked = plan_capabilities(self.root, self.manifest, excluded=["stubs"])
        self.assertEqual(sorted(item["path"] for item in linked["findings"]),
                         ["data/gone.bin", "loose.py", "notes/gone.txt", "stubs/gone.py", "tests/data/gone.bin"])
        self.assertEqual(sorted(item["path"] for item in held_findings(linked)),
                         ["data/gone.bin", "loose.py", "tests/data/gone.bin"])
        self.assertFalse(linked["complete"])
        self.assertEqual(unused_lines(linked), [
            "Not read or not parsed when the original was read, and no reason against this selection, which does "
            "not use them: notes/gone.txt, stubs/gone.py."])
        self.assertTrue(linked["size_measurement"]["complete"])  # a link that leads nowhere has no bytes to count

    def test_a_carried_file_that_does_not_parse_is_used_by_the_selections_that_carry_it(self):
        # Review A-2 (mypy's shape): a stub that does not parse is carried. The verifier puts a carried file into
        # every candidate of a selection that carries it, each candidate's snapshot is then incomplete for it and
        # every comparison unverified: so the plan of such a selection is held to the file before a job starts.
        from nanolize.capabilities import held_findings, unused_lines
        (self.root / "stubs").mkdir()
        (self.root / "stubs" / "blocker.py").write_text("def broken(\n")
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "parent": "app", "paths": ["stubs"]})
        left_out = plan_capabilities(self.root, self.manifest, excluded=["stubs"])
        self.assertEqual((left_out["complete"], held_findings(left_out)), (True, []))
        carried = plan_capabilities(self.root, {**self.manifest, "carry": ["stubs/blocker.py"]}, excluded=[])
        self.assertEqual((carried["complete"], [item["path"] for item in held_findings(carried)], unused_lines(carried)),
                         (False, ["stubs/blocker.py"], []))
        # A carried file goes with its capability: the selection that leaves the stubs out does not carry the
        # file, no candidate of it holds it, and nothing is held. (Before, the file was carried whatever was
        # selected, and the plan of this selection was held to it.)
        without = plan_capabilities(self.root, {**self.manifest, "carry": ["stubs/blocker.py"]}, excluded=["stubs"])
        self.assertNotIn("stubs/blocker.py", without["selection"]["retained_files"])
        self.assertEqual((without["selection"]["carry_left_out"], without["complete"], held_findings(without)),
                         (["stubs/blocker.py"], True, []))
        # A carried file that parses, beside one that is left out and does not: nothing is held.
        (self.root / "stubs" / "table.py").write_text("VALUE = 1\n")
        other = plan_capabilities(self.root, {**self.manifest, "carry": ["stubs/table.py"]}, excluded=["stubs"])
        self.assertEqual((other["complete"], held_findings(other)), (True, []))

    def test_plan_is_read_only_and_discovery_does_not_execute_source(self):
        marker = self.root / "imported"
        (self.root / "unmapped.py").write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        )
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        discovered, plan = discover_capabilities(self.root), self.plan()
        self.assertTrue(discovered["requires_agent_mapping"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})
        self.assertFalse(marker.exists())
        self.assertEqual(plan, self.plan())
        json.dumps(plan, allow_nan=False)

    def test_each_stage_is_nested_and_keeps_all_dependencies(self):
        plan = self.plan()
        mapping = {n["id"]: n for n in plan["capabilities"]}
        previous = set(mapping)
        previous_lines = plan["baseline"]["source_lines"]
        for stage in plan["steps"]:
            kept = set(stage["kept"])
            self.assertLessEqual(kept, previous)
            self.assertLessEqual(stage["source_lines"], previous_lines)
            for key in kept:
                node = mapping[key]
                self.assertLessEqual(set(node["depends_on"]), kept)
                if node["parent"]:
                    self.assertIn(node["parent"], kept)
            previous, previous_lines = kept, stage["source_lines"]

    def test_shared_paths_are_counted_once_and_marginal_cost_is_real(self):
        self.manifest["capabilities"][3]["paths"].append("shared.py")
        self.manifest["capabilities"][4]["paths"].append("shared.py")
        plan = self.plan(excluded=["big", "deep"])
        self.assertEqual(plan["baseline"]["source_lines"], 73)
        self.assertEqual(plan["selection"]["source_lines"], 28)
        self.assertIn("shared.py", plan["selection"]["retained_files"])

    def test_core_and_unmapped_source_define_budget_floor(self):
        plan = self.plan()
        self.assertEqual(plan["status"], "rewrite_planned")
        self.assertEqual(plan["minimum"]["source_lines"], 8)
        self.assertEqual(plan["minimum"]["kept"], ["app", "core"])
        self.assertEqual(plan["protected_files"], ["unmapped.py"])

    def test_locked_capability_brings_its_ancestors_and_dependencies(self):
        plan = self.plan(locked=["deep"])
        self.assertTrue(
            {"app", "core", "deep", "small", "shared"} <= set(plan["selection"]["kept"])
        )
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.plan(locked=["deep"], excluded=["shared"])

    def test_manual_exclusion_removes_reverse_dependents(self):
        plan = self.plan(retain_percent=100, excluded=["shared"])
        self.assertEqual(plan["selection"]["kept"], ["app", "core"])
        self.assertEqual(set(plan["selection"]["removed"]), {"shared", "small", "big", "deep"})

    def test_dependency_cycles_are_atomic_not_infinite(self):
        self.manifest["capabilities"][2]["depends_on"] = ["big"]
        plan = self.plan(excluded=["big"])
        for stage in plan["steps"]:
            self.assertEqual("big" in stage["kept"], "shared" in stage["kept"])
        self.assertLessEqual(len(plan["steps"]), 7)

    def test_mixed_checks_need_adaptation_and_retired_is_never_passed(self):
        plan = self.plan(excluded=["big", "deep"])
        self.assertEqual([c["name"] for c in plan["checks"]["retained"]], ["base", "small"])
        self.assertEqual([c["name"] for c in plan["checks"]["needs_adaptation"]], ["extensions"])
        tiny = self.plan()
        self.assertEqual([c["name"] for c in tiny["checks"]["retired"]], ["extensions", "small"])
        self.assertEqual(tiny["unverified_capabilities"], [])
        empty = classify_checks(plan["manifest"]["checks"], [])
        self.assertEqual(empty["retained"], [])

    def test_no_checks_is_visible_as_missing_coverage(self):
        self.manifest["checks"] = []
        plan = self.plan(retain_percent=100, excluded=[])
        self.assertEqual(
            plan["unverified_capabilities"], ["big", "core", "deep", "shared", "small"]
        )

    def test_source_budget_includes_cuda_and_real_test_time_production_module(self):
        (self.root / "native.cu").write_text("// kernel\nint x;\n")
        (self.root / "setup.py").write_text("# packaging code\n")
        (self.root / "pkg").mkdir()
        (self.root / "pkg/test_time_augmentation.py").write_text("def augment(x):\n    return x\n")
        (self.root / "pkg/test_inner.py").write_text("import unittest\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/test_core.py").write_text("assert True\n")
        inventory = source_inventory(self.root)
        self.assertEqual(inventory["native.cu"]["lines"], 2)
        self.assertEqual(inventory["pkg/test_time_augmentation.py"]["lines"], 2)
        self.assertIn("setup.py", inventory)
        self.assertNotIn("pkg/test_inner.py", inventory)
        self.assertNotIn("tests/test_core.py", inventory)

    def test_a_metal_shader_is_in_the_source_inventory_and_a_capability_can_own_it(self):
        # Field: seven Metal kernels of a real project were missing from the inventory, so the
        # capabilities that named them owned nothing of them.
        (self.root / "kernels").mkdir()
        (self.root / "kernels/Add.metal").write_text("#include <metal_stdlib>\nkernel void add() {}\n")
        self.assertEqual(source_inventory(self.root)["kernels/Add.metal"]["lines"], 2)
        self.manifest["capabilities"][1]["paths"].append("kernels")
        plan = self.plan(retain_percent=100, excluded=[])
        self.assertEqual(next(node["files"] for node in plan["capabilities"] if node["id"] == "core"),
                         ["core.py", "kernels/Add.metal"])
        self.assertNotIn("kernels/Add.metal", plan["protected_files"])
        self.assertIn("Non-Python source is inventoried only; no semantic analysis: .metal",
                      discover_capabilities(self.root)["limitations"])

    def test_go_ruby_java_and_cpp_tests_are_not_source(self):
        names = ["handler_test.go", "str_cat_test.cc", "foo_spec.rb", "spec/helper.rb", "src/main/java/FooTest.java"]
        for name in names:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("x\n")
        discovered = discover_capabilities(self.root)
        self.assertEqual(set(names) - set(discovered["test_files"]), set())
        self.assertEqual(set(names) & set(discovered["inventory"]), set())

    def test_non_python_source_is_named_as_inventoried_only(self):
        (self.root / "server.go").write_text("package main\n")
        self.assertIn("Non-Python source is inventoried only; no semantic analysis: .go",
                      discover_capabilities(self.root)["limitations"])

    def test_package_roots_and_project_scripts_come_from_the_layout(self):
        (self.root / "python/foo").mkdir(parents=True)
        (self.root / "python/foo/__init__.py").write_text("")
        (self.root / "python/foo/cli.py").write_text("from foo.engine import run\n")
        (self.root / "python/foo/engine.py").write_text("def run():\n    pass\n")
        (self.root / "run.py").write_text("from python.foo.engine import run\n")  # python/ as a namespace package
        (self.root / "pyproject.toml").write_text('[project]\nname = "foo"\n[project.scripts]\nfoo = "foo.cli:main"\n')
        found = discover_capabilities(self.root)
        targets = {item["path"]: item["local_targets"] for item in found["static_evidence"]["imports"]}
        self.assertEqual((targets["python/foo/cli.py"], targets["run.py"]), (["python/foo/engine.py"],) * 2)
        self.assertIn({"path": "python/foo/cli.py", "reason": "pyproject.toml [project.scripts]"},
                      found["entrypoints"]["candidates"])

    def test_a_plan_carries_which_files_of_the_inventory_import_each_other(self):
        # Before: a plan held no import information, and the scopes of a job are cut from the plan alone: a
        # group too large for one scope was cut by its files in path order, so the part with a package's
        # __init__.py was written before the parts with the modules that file imports.
        (self.root / "pkg").mkdir()
        (self.root / "pkg/__init__.py").write_text("from .zeta import last\nfrom . import alpha\nimport os\n")
        (self.root / "pkg/alpha.py").write_text("from pkg.zeta import last\nfrom . import VERSION\nimport pkg.alpha\n"
                                                "from missing import gone\n")
        (self.root / "pkg/zeta.py").write_text("from tests import helper\n\ndef last():\n    pass\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/__init__.py").write_text("")
        (self.root / "tests/helper.py").write_text("import core\n")  # a test file: no file of the inventory
        self.manifest["capabilities"].append({"id": "pkg", "label": "Package", "parent": "app", "paths": ["pkg"]})
        plan = self.plan(excluded=[])
        # Files of the inventory alone, each named once, no file for itself, none that imports nothing of it.
        self.assertEqual(plan["file_imports"], {"pkg/__init__.py": ["pkg/alpha.py", "pkg/zeta.py"],
                                                "pkg/alpha.py": ["pkg/__init__.py", "pkg/zeta.py"]})
        self.assertNotIn("tests/helper.py", plan["inventory"])
        json.dumps(plan, allow_nan=False)
        # The table is one of a plan's frozen inputs: a saved plan is recomputed with the table it carries,
        # and a plan saved before plans carried one is recomputed without, so both still equal what was saved.
        saved = {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(replan(saved), saved)
        earlier = {key: value for key, value in saved.items() if key != "file_imports"}
        self.assertEqual(replan(earlier), earlier)
        for table in ({"pkg/alpha.py": ["pkg/gone.py"]}, {"gone.py": ["core.py"]}, {"core.py": ["core.py"]},
                      {"core.py": []}, {"core.py": ["small.py", "big.py"]}, {"core.py": ["big.py", "big.py"]},
                      {"core.py": "big.py"}, {"core.py": [["big.py"]]}, ["core.py"]):
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, "file_imports names"):
                replan({**saved, "file_imports": table})
        # The package is cut where it is too large for one scope, here a file a part: zeta.py, which the others
        # import, comes first, then the two that import each other (before: __init__.py, alpha.py, zeta.py).
        cut = [scope["files"] for scope in scopes._scopes(plan, max_tokens=1) if scope["capabilities"] == ["pkg"]]
        self.assertEqual(cut, [["pkg/zeta.py"], ["pkg/__init__.py"], ["pkg/alpha.py"]])
        self.assertEqual([scope["files"] for scope in scopes._scopes(earlier, max_tokens=1) if scope["capabilities"] == ["pkg"]],
                         [["pkg/__init__.py"], ["pkg/alpha.py"], ["pkg/zeta.py"]])

    def test_frozen_inventory_recomputes_after_valid_source_removal(self):
        plan = self.plan()
        (self.root / "big.py").unlink()
        frozen = _plan_from_inventory(
            plan["root"],
            plan["manifest"],
            plan["inventory"],
            plan["git_head"],
            plan["complete"],
            plan["warnings"],
            plan["retain_percent"],
            plan["locked"],
            plan["excluded"],
            size_measurement=plan.get("size_measurement"),
            file_imports=plan["file_imports"],  # a frozen input since plans carry the original's import table
            scopes=plan["scopes"],  # and so is how the plan says its scopes are cut
        )
        # API identity is attached by the public operation, not recomputed by
        # deterministic frozen inventory replay (which may run on another host).
        from nanolize.operations import operation_contract_digest
        self.assertEqual(plan["operation_contract_digest"], operation_contract_digest())
        self.assertEqual({key: value for key, value in plan.items()
                          if key != "operation_contract_digest"}, frozen)
        with self.assertRaisesRegex(ValueError, "does not exist"):
            self.plan()

    def test_manifest_errors_and_bad_requests_are_actionable(self):
        for retain in [True, float("nan"), float("inf"), -1, 101, "50"]:
            with self.subTest(retain=retain), self.assertRaises(ValueError):
                self.plan(retain_percent=retain)
        for mutation in [
            lambda m: m["capabilities"][0].update(parent="core"),
            lambda m: m["capabilities"][0].update(parent=""),
            lambda m: m["capabilities"][0].update(required="yes"),
            lambda m: m["capabilities"][1].update(paths=["../outside.py"]),
            lambda m: m["capabilities"][1].update(paths=["no-file.py"]),
            lambda m: m["capabilities"][1].update(paths=["core.py", "./core.py"]),
            lambda m: m["capabilities"][1].update(depends_on=["missing"]),
            lambda m: m["checks"][0].update(role=[]),
            lambda m: m["checks"][0].update(capabilities=["missing"]),
        ]:
            manifest = copy.deepcopy(self.manifest)
            mutation(manifest)
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                plan_capabilities(self.root, manifest)
        for field in ["locked", "excluded"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.plan(**{field: False})

    def test_symlink_selector_is_rejected_without_following_target(self):
        (self.root / "alias.py").symlink_to("core.py")
        self.manifest["capabilities"][1]["paths"] = ["alias.py"]
        with self.assertRaisesRegex(ValueError, "symbolic"):
            self.plan()

    def test_empty_repository_has_no_division_by_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = {
                "schema_version": 1,
                "name": "Empty",
                "goal": "Inspect only",
                "capabilities": [{"id": "root", "label": "Empty", "required": True}],
            }
            plan = plan_capabilities(directory, manifest, retain_percent=1)
            self.assertEqual(plan["status"], "rewrite_planned")
            self.assertEqual(plan["selection"]["source_lines"], 0)
            self.assertEqual(plan["selection"]["retained_percent"], 100)


class StatedCutTests(unittest.TestCase):
    """A plan made now says how its scopes are cut, and warns of capabilities that build on each other in a circle."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="nanolize-cut-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, text in {"src/codec.cpp": '#include "codec.h"\n# include "tables.h"\n#include <vector>\nint f();\n',
                           "src/codec.h": '#include "../include/api.h"\n', "include/api.h": "int f();\n",
                           "include/tables.h": "int t();\n", "tool.py": "import os\n"}.items():
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_text(text)
        self.manifest = {"schema_version": 1, "name": "Codec", "goal": "Encode", "checks": [], "capabilities": [
            {"id": "codec", "label": "Codec", "required": True, "paths": ["src", "include"], "depends_on": ["tool"]},
            {"id": "tool", "label": "Tool", "paths": ["tool.py"], "depends_on": ["codec"]}]}

    def test_a_plan_says_its_rule_its_limit_and_what_its_c_files_include(self):
        from nanolize import scopes
        plan = plan_capabilities(self.root, self.manifest, excluded=[])
        # Beside the file a name is found first, then as a path, then where one file of the inventory ends with it;
        # a system header is no file of the repository.
        self.assertEqual(plan["scopes"], {"rule": scopes.RULE, "max_tokens": scopes.MAX_TOKENS, "includes": {
            "src/codec.cpp": ["include/tables.h", "src/codec.h"], "src/codec.h": ["include/api.h"]}})
        self.assertEqual(plan["file_imports"], {})  # the table every other reader has stays Python's and Node's
        # Before, the manifest's order decided without a word which capability of a circle is written first.
        self.assertEqual([text for text in plan["warnings"] if "circle" in text], [
            "These capabilities build on each other in a circle (parent, depends_on; capabilities that share a file "
            "count as one), so the manifest's order decides which of them is written first: codec, tool"])
        # A saved plan equals its recomputation, and a plan that is made again for an earlier one says nothing new.
        clean = {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(replan(clean), clean)
        earlier = plan_capabilities(self.root, self.manifest, excluded=[], _says_cut=False)
        self.assertNotIn("scopes", earlier)
        self.assertEqual([text for text in earlier["warnings"] if "circle" in text], [])
        self.assertEqual(replan({key: value for key, value in earlier.items() if key != "operation_contract_digest"}),
                         {key: value for key, value in earlier.items() if key != "operation_contract_digest"})


    def test_an_include_is_read_by_the_one_rule_for_includes_and_c_is_what_the_languages_table_says(self):
        # The cut had a reading of its own: only a quoted name was an include, a name was the one file of the
        # inventory that ends with it whatever the name, and C was a list of suffixes in lower case.
        for name, text in {
                "src/lib.cpp": '#include <api.h>\n#include "string.h"\n#include <string.h>\n#include "util.h"\n'
                               '  #  include "detail/impl.hpp"\n// #include "tables.h"\n#include <vector>\n'
                               '#include "blur.metal"\n#include "lib.cpp"\n',
                "src/blur.metal": "kernel void blur() {}\n",
                "src/detail/impl.hpp": '#include "../kernel.cuh"\n#include "limits.h"\n',
                "src/detail/limits.h": "int l();\n", "src/kernel.cuh": "int k();\n",
                "src/kernel.cu": '#include "kernel.cuh"\n', "src/OLD.C": '#include "kernel.cuh"\n',
                "common/string.h": "int s();\n", "a/util.h": "int a();\n", "b/util.h": "int b();\n",
                # A file beside the including one is the one the language takes, whatever else ends with the name;
                # and a line of a file that is no C names nothing, whatever it looks like.
                "src/near.h": "int n();\n", "other/near.h": "int o();\n", "src/near.cpp": '#include "near.h"\n',
                "tool.py": 'import os\n#include "src/codec.h"\n'}.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        manifest = {**self.manifest, "capabilities": [
            {**self.manifest["capabilities"][0], "paths": ["src", "include", "common", "a", "b", "other"]},
            self.manifest["capabilities"][1]]}
        plan = plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(plan["scopes"]["includes"], {
            # A CUDA file and a file whose suffix is in capitals are C++ as the table has it.
            "src/OLD.C": ["src/kernel.cuh"], "src/kernel.cu": ["src/kernel.cuh"],
            "src/codec.cpp": ["include/tables.h", "src/codec.h"], "src/codec.h": ["include/api.h"],
            # A standard header's name is the project's file only beside the including file.
            "src/detail/impl.hpp": ["src/detail/limits.h", "src/kernel.cuh"],
            # A bracketed include of the project's header counts. "string.h" is the compiler's, though one file
            # of the project ends with it; "util.h" is in two directories; a comment is no include, and neither
            # is a file's include of itself. A file beside it that is no C is what the language takes all the same.
            "src/lib.cpp": ["include/api.h", "src/blur.metal", "src/detail/impl.hpp"],
            "src/near.cpp": ["src/near.h"]})
        # What a plan carries of its cut is held when the plan is read again: a table that names a file outside
        # the inventory, a rule this version does not cut by, and a limit that is no number are each refused.
        # Before, only the table was held.
        clean = {key: value for key, value in plan.items() if key != "operation_contract_digest"}
        self.assertEqual(replan(clean), clean)
        for scopes_block, words in (
                ({**plan["scopes"], "includes": {"src/near.cpp": ["nowhere.h"]}}, "file_imports names"),
                ({**plan["scopes"], "includes": {"src/near.cpp": ["src/near.cpp"]}}, "file_imports names"),
                ({**plan["scopes"], "rule": 3}, "cut by rule 3"),
                ({key: value for key, value in plan["scopes"].items() if key != "rule"}, "cut by rule None"),
                ({**plan["scopes"], "max_tokens": "72000"}, "the most tokens a scope holds"),
                ({**plan["scopes"], "max_tokens": 0}, "the most tokens a scope holds"),
                ({key: value for key, value in plan["scopes"].items() if key != "max_tokens"}, "the most tokens a scope holds"),
                ({**plan["scopes"], "order": "path"}, "the most tokens a scope holds")):
            with self.assertRaises(ValueError) as refused:
                replan({**clean, "scopes": scopes_block})
            self.assertIn(words, str(refused.exception))

    def test_a_plan_that_is_made_again_for_a_job_keeps_the_rule_and_the_limit_its_plan_states(self):
        from nanolize import scopes
        with unittest.mock.patch.object(scopes, "MAX_TOKENS", 5000):
            first = plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual((first["scopes"]["rule"], first["scopes"]["max_tokens"]), (scopes.RULE, 5000))
        # A later version's limit is another: the job's next plan states the first plan's, and is cut by it.
        # Before, it was stamped with the constants of the version that made it.
        later = plan_capabilities(self.root, self.manifest, excluded=[], _says_cut=first["scopes"])
        self.assertEqual(later["scopes"], first["scopes"])
        self.assertNotEqual(plan_capabilities(self.root, self.manifest, excluded=[])["scopes"]["max_tokens"], 5000)
        # A plan that does not say how it is cut is made again without it, as before.
        self.assertNotIn("scopes", plan_capabilities(self.root, self.manifest, excluded=[], _says_cut=False))
        # The rule is handed on as the limit is: a job whose plan states a rule this version does not have is
        # refused its next plan by the number. With this version's number in its place, the next plan would be
        # one of rule 2 without a word.
        with self.assertRaises(ValueError) as refused:
            plan_capabilities(self.root, self.manifest, excluded=[], _says_cut={**first["scopes"], "rule": 3})
        self.assertIn("cut by rule 3", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
