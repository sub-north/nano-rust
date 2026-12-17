# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real frozen checks and static scope evidence for reusable scoped verification."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import capability_verification as scoped
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities, source_inventory
from nanolize.check_scope import inspect_check_scope

# Runs one unittest node silently, so its empty output is a stable behavior contract.
RUN_NODE = ("import io, sys, unittest; result = unittest.TextTestRunner(stream=io.StringIO()).run("
            "unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])); sys.exit(not result.wasSuccessful())")


class ScopeEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        (self.root / "retired").mkdir()
        (self.root / "retired/__init__.py").write_text("VALUE = 1\n" + "# optional code\n" * 100)
        (self.root / "retired/setup.py").write_text("# optional component build\n")
        (self.root / "tests").mkdir()
        (self.root / "tests/__init__.py").write_text("")
        (self.root / "tests/test_core.py").write_text(
            "import unittest\nfrom core import run\n"
            "class CoreTest(unittest.TestCase):\n"
            "    def test_run(self):\n        self.assertEqual(run(3), 6)\n"
        )
        (self.root / "tests/test_projects.py").write_text(
            "import unittest\nclass Projects(unittest.TestCase):\n"
            "    def test_keep(self):\n        from core import run\n        self.assertEqual(run(3), 6)\n"
            "    def test_mixed(self):\n        import retired\n        from core import run\n"
            "        self.assertEqual(run(3), 6)\n        self.assertEqual(retired.VALUE, 1)\n"
        )
        self.manifest = {
            "schema_version": 1,
            "name": "Scoped evidence",
            "goal": "Keep computation",
            "capabilities": [
                {"id": "app", "label": "Application", "required": True},
                {
                    "id": "core",
                    "label": "Compute",
                    "parent": "app",
                    "required": True,
                    "paths": ["core.py"],
                },
                {"id": "extra", "label": "Optional plugin", "parent": "app", "paths": ["retired"]},
            ],
            "checks": [self.check()],
        }

    def check(self, name="core", node="tests/test_core.py::CoreTest::test_run", **changes):
        check = {
            "name": name,
            "argv": [sys.executable, "-B", "-c", RUN_NODE, "tests.test_core.CoreTest.test_run"],
            "capabilities": ["core"],
            "test_nodes": [node],
            "compare": "output",
        }
        check.update(changes)
        return check

    def plan(self):
        return plan_capabilities(self.root, self.manifest)

    def baseline(self):
        return scoped.capture_capability_baseline(self.root, self.plan(), allow_execution=True)

    def verify(self, baseline):
        return scoped.verify_capability_scope(
            self.root, baseline["baseline_path"], allow_execution=True
        )

    def test_method_scope_does_not_include_other_test_method_imports(self):
        self.manifest["checks"] = [self.check(node="tests/test_projects.py::Projects::test_keep")]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"], [])
        self.assertFalse(any(i["module"] == "retired" for i in evidence["checks"][0]["imports"]))
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_projects.py::Projects::test_mixed"]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["code"], "check_scope_mapping_incomplete")
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])

    def test_class_node_inspects_all_test_methods(self):
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_projects.py::Projects"]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])

    def test_local_inherited_method_keeps_class_and_constructor_scope(self):
        (self.root / "tests/test_inherited.py").write_text(
            "import unittest\nimport module_level\n"
            "class InstanceModelTest:\n"
            "    import base_class_scope\n"
            "    def __init__(self):\n        import constructor_scope\n"
            "    def test_empty_data(self):\n        from core import run\n"
            "    def test_other(self):\n        import retired\n"
            "class DetectorTest(InstanceModelTest, unittest.TestCase):\n"
            "    import child_class_scope\n"
            "    def test_sibling(self):\n        import retired\n"
        )
        node = "tests/test_inherited.py::DetectorTest::test_empty_data"
        self.manifest["checks"] = [self.check(node=node)]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"], [])
        self.assertEqual(evidence["checks"][0]["test_nodes"], [node])
        modules = {item["module"] for item in evidence["checks"][0]["imports"]}
        self.assertTrue({"module_level", "base_class_scope", "child_class_scope",
                         "constructor_scope", "core"} <= modules)
        self.assertNotIn("retired", modules)

    def test_inherited_constructor_import_cannot_hide_retired_scope(self):
        (self.root / "tests/test_inherited.py").write_text(
            "class Base:\n"
            "    def __init__(self):\n        import retired\n"
            "    def test_run(self):\n        import core\n"
            "class Child(Base):\n    pass\n"
        )
        self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child::test_run")]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["code"], "check_scope_mapping_incomplete")
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])

    def test_class_selector_includes_inherited_test_bodies(self):
        (self.root / "tests/test_inherited.py").write_text(
            "class Base:\n    def test_optional(self):\n        import retired\n"
            "class Child(Base):\n    def test_core(self):\n        import core\n"
        )
        self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child")]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["code"], "check_scope_mapping_incomplete")
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])

    def test_subclass_override_shadows_inherited_test_and_constructor(self):
        (self.root / "tests/test_inherited.py").write_text(
            "class Base:\n"
            "    import base_class_scope\n"
            "    def __init__(self):\n        import retired\n"
            "    def test_run(self):\n        import retired\n"
            "class Child(Base):\n"
            "    def __init__(self):\n        import current_constructor\n"
            "    def test_run(self):\n        import core\n"
        )
        self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child::test_run")]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"], [])
        modules = {item["module"] for item in evidence["checks"][0]["imports"]}
        self.assertTrue({"base_class_scope", "current_constructor", "core"} <= modules)
        self.assertNotIn("retired", modules)

    def test_local_diamond_uses_python_method_resolution_order(self):
        (self.root / "tests/test_inherited.py").write_text(
            "class Base:\n    def test_run(self):\n        import retired\n"
            "class Left(Base):\n    pass\n"
            "class Right(Base):\n    def test_run(self):\n        import core\n"
            "class Child(Left, Right):\n    pass\n"
        )
        self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child::test_run[value]")]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"], [])
        self.assertFalse(any(item["module"] == "retired" for item in evidence["checks"][0]["imports"]))

    def test_unknown_or_imported_base_does_not_supply_a_test_definition(self):
        for declaration in ("class Child(External):\n    pass\n",
                            "class Child(Unknown):\n    pass\n",
                            "class Child(External, Local):\n    pass\n"):
            with self.subTest(declaration=declaration):
                (self.root / "tests/test_inherited.py").write_text(
                    "from absent_module import External\n"
                    "class Local:\n    def test_run(self):\n        import core\n" + declaration
                )
                self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child::test_run")]
                evidence = inspect_check_scope(self.root, self.plan())
                self.assertEqual(evidence["issues"][0]["code"], "check_scope_invalid")

    def test_cyclic_local_bases_and_noncallable_override_are_invalid(self):
        for source in (
            "class Child(Child):\n    pass\n",
            "class Base(Child):\n    def test_run(self):\n        import core\n"
            "class Child(Base):\n    pass\n",
            "class Base:\n    def test_run(self):\n        import core\n"
            "class Child(Base):\n    test_run = None\n",
            "class Base:\n    def test_run(self):\n        import core\n"
            "Base = external_factory()\nclass Child(Base):\n    pass\n",
        ):
            with self.subTest(source=source):
                (self.root / "tests/test_inherited.py").write_text(source)
                self.manifest["checks"] = [self.check(node="tests/test_inherited.py::Child::test_run")]
                evidence = inspect_check_scope(self.root, self.plan())
                self.assertEqual(evidence["issues"][0]["code"], "check_scope_invalid")

    def test_static_inspection_resolves_literal_package_dir_without_execution(self):
        (self.root / "setup.py").write_text(
            "from setuptools import setup\nPROJECTS = {'host.projects.extra': 'retired'}\n"
            "setup(package_dir=PROJECTS)\n"
            "from pathlib import Path\nPath('setup-executed').touch()\n"
        )
        (self.root / "tests/test_alias.py").write_text(
            "from pathlib import Path\nPath('test-executed').touch()\n"
            "def test_plugin():\n    from host.projects import extra\n"
        )
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_alias.py::test_plugin"]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])
        self.assertFalse((self.root / "setup-executed").exists())
        self.assertFalse((self.root / "test-executed").exists())

    def test_shared_source_does_not_imply_every_owner_is_used(self):
        self.manifest["capabilities"][2]["paths"].append("core.py")
        self.assertEqual(inspect_check_scope(self.root, self.plan())["issues"], [])

    def test_bad_method_and_symlink_are_not_read_as_valid_scope(self):
        self.manifest["checks"][0]["test_nodes"] = ["tests/test_projects.py::Projects::missing"]
        self.assertEqual(
            inspect_check_scope(self.root, self.plan())["issues"][0]["code"], "check_scope_invalid"
        )
        plan = self.plan()
        (self.root / "tests/alias.py").symlink_to(self.root / "tests/test_core.py")
        self.manifest["checks"][0]["test_nodes"] = ["tests/alias.py::CoreTest::test_run"]
        with self.assertRaises(ValueError):
            self.plan()
        plan["manifest"]["checks"][0]["test_nodes"] = ["tests/alias.py::CoreTest::test_run"]
        self.assertEqual(
            inspect_check_scope(self.root, plan)["issues"][0]["code"], "check_scope_invalid"
        )

    def test_inferred_pytest_node_is_static_and_never_collected(self):
        self.manifest["checks"][0].pop("test_nodes")
        self.manifest["checks"][0]["argv"] = [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_projects.py::Projects::test_mixed",
        ]
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["capabilities"], ["extra"])

    def test_mislabelled_retained_check_is_not_executed_at_capture_or_verify(self):
        self.manifest["checks"] = [
            self.check(
                node="tests/test_projects.py::Projects::test_mixed",
                argv=[
                    sys.executable,
                    "-c",
                    "from pathlib import Path; Path('wrong-check-ran').touch()",
                ],
            )
        ]
        with self.assertRaisesRegex(ValueError, "check_scope_mapping_incomplete"):
            self.baseline()
        self.assertFalse((self.root / "wrong-check-ran").exists())

    def test_adaptation_is_linked_and_frozen_on_original(self):
        original = self.check(
            "mixed", "tests/test_projects.py::Projects::test_mixed", capabilities=["core", "extra"]
        )
        adapted = self.check("retained-adaptation", role="adapted", adapts="mixed")
        self.manifest["checks"] = [original, adapted]
        original_bytes = (self.root / "tests/test_projects.py").read_bytes()
        baseline = self.baseline()
        shutil.rmtree(self.root / "retired")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["checks"][0]["scope"], "needs_adaptation")
        self.assertEqual(result["checks"][0]["status"], "unverified")
        self.assertEqual(result["checks"][1]["adapts"], "mixed")
        self.assertEqual(result["checks"][1]["status"], "passed")
        self.assertEqual((self.root / "tests/test_projects.py").read_bytes(), original_bytes)

    def test_adapted_check_without_provenance_is_blocked(self):
        self.manifest["checks"][0]["role"] = "adapted"
        evidence = inspect_check_scope(self.root, self.plan())
        self.assertEqual(evidence["issues"][0]["code"], "check_scope_invalid")

    def test_retired_scope_inspection_gap_does_not_poison_retained_baseline(self):
        self.manifest["checks"].append(
            self.check(
                "retired-check",
                "tests/test_projects.py::Projects::missing",
                capabilities=["extra"],
            )
        )
        baseline = self.baseline()
        self.assertEqual(baseline["verification_status"], "ready")
        self.assertTrue(baseline["scope_evidence"]["issues"])
        shutil.rmtree(self.root / "retired")
        self.assertEqual(self.verify(baseline)["status"], "checks_passed")

    def test_fixed_baseline_failure_is_visible_but_not_equivalence_pass(self):
        (self.root / "core.py").write_text("def run(value):\n    return value\n")
        baseline = self.baseline()
        (self.root / "core.py").write_text("def run(value):\n    return value * 2\n")
        result = self.verify(baseline)
        check = result["checks"][0]
        self.assertEqual(
            (check["baseline"]["status"], check["current"]["status"]), ("failed", "passed")
        )
        self.assertEqual(check["status"], "fixed_baseline_failure")
        self.assertEqual(check["equivalence_status"], "unproven")
        self.assertEqual(result["tests"]["passed"], 0)
        self.assertEqual(result["tests"]["fixed_baseline_failure"], 1)
        self.assertEqual(result["status"], "unverified")
        core = next(c for c in result["capability_results"] if c["id"] == "core")
        self.assertEqual(core["check_status"], "fixed_baseline_failure")
        self.assertEqual(core["candidate_status"], "passed")

    def test_dependency_issue_does_not_hide_a_real_retained_regression(self):
        (self.root / "requirements.txt").write_text("example==1\n")
        baseline = self.baseline()
        (self.root / "requirements.txt").write_text("example==2\n")
        (self.root / "core.py").write_text("def run(value):\n    return value * 3\n")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "regressed")
        core = next(c for c in result["capability_results"] if c["id"] == "core")
        self.assertEqual(core["status"], "regressed")
        self.assertEqual(core["check_status"], "regressed")
        self.assertEqual(result["dependency_changes"][0]["kind"], "unknown_dependency_change")

    def test_retired_build_removal_is_distinct_from_live_build_edit(self):
        baseline = self.baseline()
        shutil.rmtree(self.root / "retired")
        result = self.verify(baseline)
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(
            result["dependency_changes"][0]["kind"], "approved_retired_component_removal"
        )
        self.assertFalse(any(i["code"] == "dependencies_changed" for i in result["issues"]))

    def test_live_build_change_is_a_review_record(self):
        (self.root / "setup.py").write_text("# original build\n")
        self.manifest["capabilities"][1]["paths"].append("setup.py")
        baseline = self.baseline()
        (self.root / "setup.py").write_text("# candidate build\n")
        result = self.verify(baseline)
        self.assertEqual(result["dependency_changes"][0]["kind"], "build_change")
        self.assertTrue(result["packaging_validation"]["dependency_changes_require_review"])
        self.assertEqual(result["checks"][0]["status"], "passed")

    def test_retained_component_dependency_change_has_owner_and_stays_unverified(self):
        (self.root / "component").mkdir()
        (self.root / "component/runtime.py").write_text("VALUE = 1\n")
        (self.root / "component/requirements.txt").write_text("example==1\n")
        self.manifest["capabilities"][1]["paths"].append("component")
        baseline = self.baseline()
        (self.root / "component/requirements.txt").write_text("example==2\n")
        result = self.verify(baseline)
        change = result["dependency_changes"][0]
        self.assertEqual(change["kind"], "retained_dependency_change")
        self.assertEqual(change["capabilities"], ["core"])

    def test_shared_build_removal_is_not_approved_as_retirement(self):
        self.manifest["capabilities"][1]["paths"].append("retired/setup.py")
        baseline = self.baseline()
        (self.root / "retired/setup.py").unlink()
        result = self.verify(baseline)
        self.assertFalse(result["dependency_changes"][0]["approved"])

    def test_source_and_contract_fingerprints_bind_real_candidate(self):
        baseline = self.baseline()
        result = self.verify(baseline)
        self.assertEqual(
            result["candidate_source_sha256"], legacy._digest(source_inventory(self.root))
        )
        snapshot = scoped.collect_snapshot(self.root)
        expected = {
            name: entry["sha256"]
            for name, entry in snapshot["files"].items()
            if entry["kind"] in {"source", "test", "dependency"}
        }
        self.assertEqual(result["candidate_contract_sha256"], legacy._digest(expected))
        self.assertEqual(result["repository_id"], snapshot["repository_id"])
        self.assertIn("tests/test_core.py", result["verification_input_paths"])


if __name__ == "__main__":
    unittest.main()
