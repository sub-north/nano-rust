# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regressions of discovery and contract conversion: what a conversion reads of a project's tests
before any job (graph_contract, recovered_tests), the knowledge a manifest is built with
(knowledge, knowledge_operations) and the pytest configuration a repository is read with."""
import ast
import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import capabilities, graph_contract, recovered_tests, repository as repository_module
from test_recovered_tests import MANIFEST, PROJECT, TESTS, pytest_run, recorded, repository

ALONE = {**MANIFEST, "checks": MANIFEST["checks"][:1]}  # no kept check lies under tests/conftest.py
PRIVATE = "from meter._util import _pad\n"
PRIVATE_TEST = "\n\ndef test_pad():\n    assert _pad('a', 2) == 'a '\n"


def check(name, path, *options, capabilities=("core",), **more):
    """A pytest check of the file ``path`` with ``options`` before it."""
    return {"name": name, "argv": [sys.executable, "-m", "pytest", *options, path], "capabilities": list(capabilities),
            **more}


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def converted(self, files, manifest, **options):
        self.root = repository(self.base, files)
        return graph_contract.convert(self.root, manifest, **options)

    def run_check(self, item):
        """Whether the manifest check ``item`` passes in the repository, and what it printed."""
        result = subprocess.run([*item["argv"], "-p", "no:cacheprovider"], cwd=self.root, capture_output=True, text=True,
                                timeout=300, env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        return result.returncode == 0, result.stdout + result.stderr


class ConftestLoadTests(Case):
    """B04: what a conftest.py runs when pytest loads it is part of every test below it."""

    def test_a_private_import_of_a_conftest_holds_back_the_tests_below_it(self):
        conftest = ("import pytest\n" + PRIVATE + "\n\n@pytest.fixture\ndef total():\n    return 3\n\n\n"
                    "@pytest.fixture\ndef padded():\n    return _pad('a', 2)\n")
        manifest, report = self.converted({**PROJECT, "tests/tests_meter.py": TESTS, "tests/conftest.py": conftest}, ALONE)
        split = recorded(manifest)
        # Before: test_format_interval was recovered, and failed "ImportError while loading conftest" once a
        # rewrite renamed _pad, which the contract does not state.
        self.assertEqual({name for name, test in split.items() if test["disposition"] == "recovered"}, set())
        self.assertEqual(split["test_format_interval"]["disposition"], "migrate")
        self.assertEqual(split["test_format_interval"]["reason"],
                         "The conftest.py above it, in what runs for every test or in a fixture the test takes, "
                         "imports the private name meter._util._pad.")
        self.assertEqual(report["recovered_files"]["written"], [])
        self.assertFalse([entry for node in manifest["capabilities"] for entry in node.get("interface", [])
                          if "_pad" in entry])

    def test_what_a_conftest_evaluates_when_it_is_loaded_counts_and_a_fixture_body_does_not(self):
        top = "import pytest\nimport meter\n\n\n@pytest.fixture\ndef total():\n    return 3\n"
        for label, extra in (
                ("decorator", "\n\n@pytest.fixture(params=[meter._util._pad('a', 2)])\ndef padded(request):\n"
                              "    return request.param\n"),
                ("default", "\n\n@pytest.fixture\ndef padded(width=meter._util._pad('a', 2)):\n    return width\n"),
                ("assignment", "\n\nPADDED = meter._util._pad('a', 2)\n"),
                ("called helper", "\n\ndef width():\n    return meter._util._pad('a', 2)\n\n\nWIDTH = width()\n")):
            with self.subTest(label):
                manifest, _ = self.converted({**PROJECT, "tests/tests_meter.py": TESTS, "tests/conftest.py": top + extra},
                                             ALONE)
                split = recorded(manifest)
                self.assertEqual(split["test_format_interval"]["disposition"], "migrate")
                self.assertIn("meter._util", split["test_format_interval"]["reason"])
                (self.base / "repo").rename(self.base / ("repo-" + label.replace(" ", "-")))
        # A fixture's body runs only for the tests that take it: the others are recovered.
        body = top + "\n\n@pytest.fixture\ndef padded():\n    return meter._util._pad('a', 2)\n"
        manifest, _ = self.converted({**PROJECT, "tests/tests_meter.py": TESTS, "tests/conftest.py": body}, ALONE)
        self.assertEqual(recorded(manifest)["test_format_interval"]["disposition"], "recovered")
        passed, output = pytest_run(self.root, "tests/test_nanolize_recovered_tests_meter_2.py")
        self.assertTrue(passed, output)


class RelativeImportTests(Case):
    """B05: a private name a test imports relatively is as private as one it imports by its full name."""

    BASE = {"pkg/__init__.py": "from .core import f\n__all__ = ['f']\n",
            "pkg/core.py": "def f():\n    return _g() + 1\n\n\ndef _g():\n    return 1\n",
            "pkg/tests/__init__.py": ""}
    BODY = "\n\ndef test_f():\n    assert f() == 2\n\n\ndef test_g():\n    assert _g() == 1\n"
    MANIFEST = {"schema_version": 1, "name": "P", "goal": "g", "capabilities": [
        {"id": "app", "label": "App", "required": True},
        {"id": "core", "label": "Core", "parent": "app", "description": "Adds.", "paths": ["pkg/core.py", "pkg/__init__.py"]}],
        "checks": [check("core tests", "pkg/tests/test_core.py")]}

    def test_a_relative_import_of_a_private_name_leaves_its_check_out_as_an_absolute_one_does(self):
        found = {}
        for label, text in (("absolute", "from pkg.core import f, _g\n" + self.BODY),
                            ("relative", "from ..core import f, _g\n" + self.BODY),
                            ("module", "from .. import core\n\n\ndef test_f():\n    assert core.f() == 2\n\n\n"
                                       "def test_g():\n    assert core._g() == 1\n")):
            with self.subTest(label):
                result, report = self.converted({**self.BASE, "pkg/tests/test_core.py": text}, self.MANIFEST)
                found[label] = report["checks_left_out"], graph_contract.names(result)
                self.assertEqual(report["checks_left_out"], {"core tests": ["pkg.core._g"]})
                self.assertEqual(report["checks_not_inspected"], [])
                self.assertEqual(recorded(result, "core tests")["test_f"]["disposition"], "recovered")
                self.assertEqual(recorded(result, "core tests")["test_g"]["disposition"], "internal")
                written = "pkg/tests/test_nanolize_recovered_test_core.py"
                self.assertNotIn("_g", (self.root / written).read_text())
                passed, output = pytest_run(self.root, written)
                self.assertTrue(passed, output)
                (self.base / "repo").rename(self.base / ("repo-" + label))
        # The contract is the same whichever way the tests spell the import.
        self.assertEqual(found["relative"], found["absolute"])

    def test_the_reading_resolves_a_relative_import_against_the_package_of_the_file(self):
        bound = {"pkg": {"f", "core"}, "pkg.core": {"f", "_g"}}
        for text, package, expected in (
                ("from ..core import f, _g\n", "pkg.tests", {"pkg.core._g": "import"}),
                ("from .. import core\ncore._g()\n", "pkg.tests", {"pkg.core._g": "attribute"}),
                ("from .core import _g\n", "pkg", {"pkg.core._g": "import"}),
                ("from . import helpers\nhelpers._x()\n", "pkg.tests", {}),     # the tests' own module
                ("from ...core import _g\n", "pkg.tests", {}),                   # beyond the top: no module
                ("from ..core import f, _g\n", None, {})):                       # in no package
            with self.subTest(text=text, package=package):
                self.assertEqual(graph_contract.private_structure(ast.parse(text), {"pkg"}, {"pkg.f"}, None, bound,
                                                                  {"pkg.tests", "pkg.tests.helpers"}, package=package),
                                 expected)
        self.assertEqual(graph_contract.uses("from ..core import f, _g\n", {"pkg"}, package="pkg.tests"),
                         {"pkg.core.f", "pkg.core._g"})
        self.assertEqual(graph_contract.uses("from ..core import f\n", {"pkg"}), set())
        # The reading that test designs are held to still refuses a relative import, wherever it leads.
        self.assertIn(graph_contract.RELATIVE, graph_contract.uses("from ..core import f\n", {"pkg"}, strict=True,
                                                                     package="pkg.tests"))
        self.assertEqual([graph_contract.package_of(path, {"pkg/__init__.py", "pkg/tests/__init__.py", path})
                          for path in ("pkg/tests/test_core.py", "pkg/tests/__init__.py", "tests/test_x.py")],
                         ["pkg.tests", "pkg.tests", None])

    def test_a_test_side_module_that_imports_a_project_name_relatively_is_followed(self):
        files = {**self.BASE, "pkg/tests/__init__.py": "from ..core import _g as hidden\n",
                 "pkg/tests/test_core.py": "from pkg import f\nfrom . import hidden\n\n\ndef test_f():\n"
                                           "    assert f() == hidden() + 1\n"}
        root = repository(self.base, files)
        tree = ast.parse(files["pkg/tests/test_core.py"])
        every, sides = set(files), {name: text for name, text in files.items() if name.startswith("pkg/tests/")}
        self.assertEqual(graph_contract.test_side_aliases("pkg/tests/test_core.py", tree, sides.get, {"pkg"},
                                                          packages=lambda path: graph_contract.package_of(path, every)),
                         {"hidden": "pkg.core._g"})
        self.assertEqual(graph_contract.test_side_aliases("pkg/tests/test_core.py", tree, sides.get, {"pkg"}), {})
        _, report = graph_contract.convert(root, self.MANIFEST)
        # The package's __init__.py imports the private name relatively: shared by every test below it.
        self.assertEqual(report["checks_kept_with_names_stated"], {"core tests": ["pkg.core._g"]})

    def test_the_freeze_audit_reads_a_relative_import_as_the_conversion_does(self):
        from nanolize.leaf_assignment import static_evidence
        root = repository(self.base, {**self.BASE, "pkg/tests/test_core.py": "from ..core import f, _g\n" + self.BODY})
        kept, _ = graph_contract.convert(root, self.MANIFEST, keep_checks=True)
        plan = capabilities.plan_capabilities(root, kept, excluded=[])
        checks = {item["name"]: item for item in plan["manifest"]["checks"]}
        info, _ = static_evidence(root, plan, checks, {"provenance_ref": None}, {"core"})
        self.assertIn("structure_coupled_test", info["core tests"]["mapping_warnings"])
        self.assertEqual(info["core tests"]["structure_symbols"], ["pkg.core._g"])


class WrittenPathTests(Case):
    """B32: two written files never share a path, and one check runs each."""

    def test_a_file_named_like_another_files_second_part_gets_a_path_of_its_own(self):
        other = ("from meter import format_interval\n" + PRIVATE + "\n\ndef test_fi():\n"
                 "    assert format_interval(0) == '00:00'\n" + PRIVATE_TEST)
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"].append(check("meter1 tests", "tests/tests_meter_1.py"))
        result, report = self.converted({**PROJECT, "tests/tests_meter.py": TESTS, "tests/tests_meter_1.py": other}, manifest)
        made = report["checks_recovered"]
        files = [item["file"] for item in made.values()]
        self.assertEqual(len(files), len(set(files)), made)
        self.assertEqual(sorted(report["recovered_files"]["written"]), sorted(files))
        # Each check's file is written from the file it says, and holds the tests its record gives it.
        for name, item in made.items():
            text = (self.root / item["file"]).read_text()
            self.assertEqual(recovered_tests.written_from(text), item["from"])
            for entry in result["original_checks"]:
                for test in entry["tests"]:
                    if test.get("check") == name:
                        self.assertEqual(test["id"].split("::", 1)[0], item["from"])
                        self.assertIn("def " + test["id"].rsplit("::", 1)[1] + "(", text)
        # The single file of tests_meter_1.py keeps the name it always had; the parts of tests_meter.py say which they are.
        self.assertEqual(made["recovered-tests_meter_1"]["file"], "tests/test_nanolize_recovered_tests_meter_1.py")
        self.assertEqual(sorted(item["file"] for name, item in made.items() if item["from"] == "tests/tests_meter.py"),
                         ["tests/test_nanolize_recovered_tests_meter_1_of_2.py",
                          "tests/test_nanolize_recovered_tests_meter_2_of_2.py"])
        for item in result["checks"]:
            if recovered_tests.is_recovered_check(item):
                passed, output = self.run_check(item)
                self.assertTrue(passed, output)
        # Converting again finds the files it wrote as they stand.
        _, again = graph_contract.convert(self.root, manifest)
        self.assertEqual(sorted(again["recovered_files"]["unchanged"]), sorted(files))

    def test_a_manifest_whose_recovered_checks_share_a_file_is_refused(self):
        result, _ = self.converted({**PROJECT, "tests/tests_meter.py": TESTS}, MANIFEST)
        twins = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
        twins[1]["test_nodes"] = list(twins[0]["test_nodes"])
        with self.assertRaisesRegex(ValueError, "run the same recovered test file"):
            capabilities.plan_capabilities(self.root, result, excluded=[])


class ImplicitUseTests(Case):
    """B33: what a framework or an import runs without the test naming it stays with the test."""

    def test_a_hook_a_base_class_calls_by_name_and_an_overridden_run_are_written(self):
        files = {**PROJECT, "tests/__init__.py": "",
                 "tests/helpers.py": ("import unittest\n\n\nclass DataTestCase(unittest.TestCase):\n    @classmethod\n"
                                      "    def setUpClass(cls):\n        super().setUpClass()\n        cls.setUpTestData()\n"),
                 "tests/test_things.py": (
                     "from meter import Meter\n" + PRIVATE + "from tests.helpers import DataTestCase\n\n\n"
                     "class ThingTests(DataTestCase):\n    @classmethod\n    def setUpTestData(cls):\n"
                     "        cls.meter = Meter(5)\n\n    def run(self, result=None):\n        self.ran = True\n"
                     "        return super().run(result)\n\n    def test_total(self):\n"
                     "        self.assertEqual(self.meter.total, 5)\n        self.assertTrue(self.ran)\n\n"
                     "    def test_pad(self):\n        self.assertEqual(_pad('a', 2), 'a ')\n")}
        manifest = {**MANIFEST, "checks": [check("things", "tests/test_things.py")]}
        result, report = self.converted(files, manifest)
        self.assertEqual(recorded(result, "things")["ThingTests::test_total"]["disposition"], "recovered")
        text = (self.root / "tests/test_nanolize_recovered_test_things.py").read_text()
        self.assertIn("def setUpTestData", text)
        self.assertIn("def run", text)
        passed, output = pytest_run(self.root, "tests/test_nanolize_recovered_test_things.py")
        self.assertTrue(passed, output)

    def test_a_class_without_a_base_keeps_what_pytest_calls_and_drops_what_nothing_names(self):
        text = ("import pytest\n\n\nclass TestA:\n    def pytest_generate_tests(self, metafunc):\n"
                "        metafunc.parametrize('x', [1])\n\n    def helper(self):\n        return 2\n\n"
                "    def test_a(self, x):\n        assert x == 1\n")
        module = recovered_tests.Module(text)
        written, _ = module.render(module.closure([module.tests[0]]))
        self.assertIn("def pytest_generate_tests", written)
        self.assertNotIn("def helper", written)

    def test_an_import_kept_for_what_importing_does_is_written(self):
        plugins = "from .registry import register\nfrom .cli import main\n\nregister('shout', main)\n"
        files = {**PROJECT,
                 "meter/registry.py": "_REGISTRY = {}\n\n\ndef register(name, fn):\n    _REGISTRY[name] = fn\n\n\n"
                                      "def lookup(name):\n    return _REGISTRY.get(name)\n",
                 "tests/test_registry.py": ("import meter.plugins  # noqa: F401  registers the plugins\n"
                                            "from meter.registry import lookup\n" + PRIVATE
                                            + "\n\ndef test_registered():\n    assert lookup('shout')(['a']) == 'A'\n"
                                            + PRIVATE_TEST)}
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"][1]["paths"] += ["meter/registry.py", "meter/plugins.py"]
        manifest["checks"] = [check("registry", "tests/test_registry.py")]
        # The module is in the contract: the test comes back with the import it needs.
        result, _ = self.converted({**files, "meter/plugins.py": plugins + "__all__ = ['main']\n"}, manifest)
        self.assertEqual(recorded(result, "registry")["test_registered"]["disposition"], "recovered")
        text = (self.root / "tests/test_nanolize_recovered_test_registry.py").read_text()
        self.assertIn("import meter.plugins", text)
        passed, output = pytest_run(self.root, "tests/test_nanolize_recovered_test_registry.py")
        self.assertTrue(passed, output)
        # It is not: the test needs a module beyond the contract, which a rewrite may leave out. Before, it was
        # recovered without the import and failed on the original.
        (self.base / "repo").rename(self.base / "in-contract")
        result, report = self.converted({**files, "meter/plugins.py": plugins}, manifest)
        self.assertEqual(recorded(result, "registry")["test_registered"]["disposition"], "migrate")
        self.assertEqual(recorded(result, "registry")["test_registered"]["names"], ["meter.plugins"])
        self.assertEqual(report["recovered_files"]["written"], [])
        # An import named nowhere else in the file is there for what importing does; one a test uses goes with it.
        module = recovered_tests.Module("import json\nimport os\nfrom meter import Meter\n\n\ndef test_a():\n"
                                        "    assert Meter\n\n\ndef test_b():\n    assert os.sep\n")
        written, _ = module.render(module.closure([module.tests[0]]))
        self.assertEqual(written, "import json\nfrom meter import Meter\n\n\ndef test_a():\n    assert Meter\n")


class CommandTests(unittest.TestCase):
    """B34: a recovered check's command is its original's, with the file it runs in place of the original's."""

    def test_every_option_keeps_its_value_whatever_the_option(self):
        python = [sys.executable, "-m", "pytest"]
        source, target = "tests/test_capture.py", "tests/test_nanolize_recovered_test_capture.py"
        tracked = recovered_tests.places({source, "tests/test_other.py", "tests/conftest.py", "setup.cfg"})
        for given, expected in (
                (["--show-capture", "no", source], ["--show-capture", "no", target]),
                (["--durations-min", "1.0", "-q", source], ["--durations-min", "1.0", "-q", target]),
                (["--ds", "project.settings", "--reruns", "3", source], ["--ds", "project.settings", "--reruns", "3", target]),
                (["-k", "not slow", "-m", "fast", source], ["-k", "not slow", "-m", "fast", target]),
                (["tests", "--rootdir", "."], [target, "--rootdir", "."]),
                ([source + "::test_a", source + "::test_b", "tests/test_other.py"], [target]),
                (["--deselect", source + "::test_a", source], ["--deselect", target + "::test_a", target]),
                (["-c", "setup.cfg", "-p", "no:cacheprovider", "."], ["-c", "setup.cfg", "-p", "no:cacheprovider", target])):
            with self.subTest(given=given):
                self.assertEqual(recovered_tests.command(python + given, source, target, tracked), python + expected)
        self.assertIsNone(recovered_tests.command(["tox", "-e", "py"], source, target, tracked))

    def test_a_recovered_check_runs_under_pytest_with_an_option_pytest_alone_knows(self):
        with tempfile.TemporaryDirectory() as base:
            files = {**PROJECT, "tests/test_capture.py": ("from meter import format_interval\n" + PRIVATE
                                                          + "\n\ndef test_zero():\n    assert format_interval(0) == '00:00'\n"
                                                          + PRIVATE_TEST)}
            manifest = {**MANIFEST, "checks": [check("capture", "tests/test_capture.py", "--show-capture", "no")]}
            root = repository(base, files)
            result, report = graph_contract.convert(root, manifest)
            (made,) = [item for item in result["checks"] if recovered_tests.is_recovered_check(item)]
            self.assertEqual(made["argv"][-3:], ["--show-capture", "no", "tests/test_nanolize_recovered_test_capture.py"])
            run = subprocess.run([*made["argv"], "-p", "no:cacheprovider"], cwd=root, capture_output=True, text=True,
                                 timeout=300, env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


class OwnFileTests(Case):
    """B57: a test that finds something by its own file's name is not written into a file of another name."""

    def test_a_path_built_from_the_files_own_name_holds_a_test_back_and_one_from_its_directory_does_not(self):
        data = ("import json\nfrom pathlib import Path\nfrom meter import format_interval\n" + PRIVATE
                + "\nCASES = json.loads(Path(__file__).with_suffix('.json').read_text())\n"
                "HERE = Path(__file__).resolve().parent\n\n\n"
                "def test_cases():\n    for seconds, text in CASES:\n        assert format_interval(seconds) == text\n\n\n"
                # It reads the project too: a test that reads no name of the contract shows no capability and is
                # not recovered whatever it reads beside it (main's rule, recovered_tests.NO_EVIDENCE).
                "def test_beside():\n    assert format_interval(json.loads((HERE / 'cases.json').read_text())[0]) == '00:01'\n\n\n"
                "def test_stem(request):\n    assert request.path.stem == 'test_data' and format_interval(0)\n"
                + PRIVATE_TEST)
        files = {**PROJECT, "tests/test_data.json": '[[61, "01:01"], [0, "00:00"]]\n', "tests/cases.json": "[1]\n",
                 "tests/test_data.py": data}
        manifest = {**MANIFEST, "checks": [check("data", "tests/test_data.py",
                                                 inputs=["tests/test_data.json", "tests/cases.json"])]}
        result, _ = self.converted(files, manifest)
        split = recorded(result, "data")
        self.assertEqual(split["test_cases"]["disposition"], "migrate")
        self.assertEqual(split["test_cases"]["reason"],
                         "The test, or what it uses of its file, finds something by its own test file's name "
                         "(__file__), which another file's name does not find.")
        self.assertEqual(split["test_cases"]["names"], [])
        self.assertEqual(split["test_stem"]["disposition"], "migrate")
        self.assertEqual(split["test_beside"]["disposition"], "recovered")
        passed, output = pytest_run(self.root, "tests/test_nanolize_recovered_test_data.py")
        self.assertTrue(passed, output)


class InheritedTestTests(Case):
    """B58: a test a collected class inherits from a class of its file is one of that class's tests."""

    TEXT = ("from meter import Meter\n" + PRIVATE + "\n\nclass TestBase:\n    total = 1\n\n"
            "    def test_total(self):\n        assert Meter(self.total).total == self.total\n\n\n"
            "class TestFive(TestBase):\n    total = 5\n\n    def test_pad(self):\n        assert _pad('a', 2) == 'a '\n\n\n"
            "class Mixin:\n    def test_mixed(self):\n        assert Meter(2).total == 2\n\n\n"
            "class TestMixed(Mixin):\n    pass\n")

    def test_the_tests_a_class_inherits_are_its_own_in_the_order_pytest_collects_them(self):
        module = recovered_tests.Module(self.TEXT)
        self.assertEqual([name for name, _, _ in module.tests],
                         ["TestBase::test_total", "TestFive::test_total", "TestFive::test_pad", "TestMixed::test_mixed"])
        inherited = next(test for test in module.tests if test[0] == "TestFive::test_total")
        self.assertEqual(module.node(inherited).name, "test_total")
        written, _ = module.render(module.closure([inherited]))
        self.assertIn("class TestFive(TestBase):\n    total = 5\n", written)
        self.assertIn("def test_total", written)
        self.assertNotIn("_pad", written)

    def test_an_inherited_test_is_recorded_and_runs_in_the_written_file(self):
        manifest = {**MANIFEST, "checks": [check("inherit", "tests/test_inherit.py")]}
        result, report = self.converted({**PROJECT, "tests/test_inherit.py": self.TEXT}, manifest)
        split = recorded(result, "inherit")
        self.assertEqual(list(split), ["TestBase::test_total", "TestFive::test_total", "TestFive::test_pad",
                                       "TestMixed::test_mixed"])
        self.assertEqual({name: test["disposition"] for name, test in split.items()},
                         {"TestBase::test_total": "recovered", "TestFive::test_total": "recovered",
                          "TestFive::test_pad": "internal", "TestMixed::test_mixed": "recovered"})
        written = "tests/test_nanolize_recovered_test_inherit.py"
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only", written],
                             cwd=self.root, capture_output=True, text=True, timeout=300,
                             env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual([line for line in run.stdout.splitlines() if "::" in line],
                         [written + "::" + name for name in ("TestBase::test_total", "TestFive::test_total",
                                                             "TestMixed::test_mixed")])
        passed, output = pytest_run(self.root, written)
        self.assertTrue(passed, output)


class AdaptedCheckTests(Case):
    """B59: a check that leaves with the one it adapts states no name in the contract."""

    def test_a_name_an_adapted_check_reaches_is_not_stated_when_it_leaves(self):
        files = {"pkg/__init__.py": "from .core import f\nfrom .extra import g\n__all__ = ['f', 'g']\n",
                 "pkg/core.py": "def f():\n    return _g() + _h()\n\n\ndef _g():\n    return 1\n\n\ndef _h():\n    return 1\n",
                 "pkg/extra.py": "def g():\n    return 2\n",
                 "tests/test_a.py": "from pkg import f, g\nfrom pkg.core import _g\n\n\ndef test_f():\n"
                                    "    assert f() == 2 and g() == 2\n\n\ndef test_g():\n    assert _g() == 1\n",
                 "tests/test_b.py": ("from unittest import mock\nimport pkg\n\n\ndef test_f_patched():\n"
                                     "    with mock.patch('pkg.core._h', return_value=5):\n        assert pkg.f() == 6\n")}
        manifest = {"schema_version": 1, "name": "P", "goal": "g", "capabilities": [
            {"id": "app", "label": "App", "required": True},
            {"id": "core", "label": "Core", "parent": "app", "description": "Adds.", "paths": ["pkg/core.py", "pkg/__init__.py"]},
            {"id": "extra", "label": "Extra", "parent": "app", "description": "Two.", "paths": ["pkg/extra.py"]}],
            "checks": [check("X", "tests/test_a.py", capabilities=("core", "extra")),
                       check("Y", "tests/test_b.py", role="adapted", adapts="X")]}
        result, report = self.converted(files, manifest, recover=False)
        self.assertEqual(report["checks_left_out"], {"X": ["pkg.core._g"], "Y": ["adapts a check that was left out"]})
        self.assertEqual(report["checks_kept_with_names_stated"], {})
        self.assertNotIn("_h", " ".join(graph_contract.names(result)))
        # Where the check it adapts stays, the name is stated as before.
        kept = copy.deepcopy(manifest)
        kept["checks"][0]["argv"][-1] = "tests/test_kept.py"
        (self.root / "tests/test_kept.py").write_text("from pkg import f, g\n\n\ndef test_f():\n    assert f() + g() == 4\n")
        result, report = graph_contract.convert(self.root, kept, recover=False)
        self.assertEqual(report["checks_kept_with_names_stated"], {"Y": ["pkg.core._h"]})
        self.assertIn("pkg.core._h", graph_contract.names(result))


class MalformedManifestTests(Case):
    """B63: a manifest whose checks or capabilities are no objects is refused with a reason, not a traceback."""

    def test_a_check_or_capability_that_is_no_object_is_refused(self):
        self.root = repository(self.base, {**PROJECT, "tests/tests_meter.py": TESTS})
        for label, change in (("a check that is text", lambda manifest: manifest["checks"].append("oops")),
                              ("checks that are an object", lambda manifest: manifest.update(checks={"a": 1})),
                              ("a capability that is text", lambda manifest: manifest["capabilities"].append("oops"))):
            with self.subTest(label):
                manifest = copy.deepcopy(MANIFEST)
                change(manifest)
                with self.assertRaisesRegex(ValueError, "must be an object|must be a list"):
                    graph_contract.convert(self.root, manifest, recover=False)
                with self.assertRaisesRegex(ValueError, "must be an object|must be a list"):
                    graph_contract.propose(self.root, manifest)


class InlineSourceTests(Case):
    """B96: code an interpreter is given after -Bc or -Ic is read as after -c."""

    def test_combined_flags_carry_code_like_c(self):
        for flags in ("-c", "-Bc", "-Ic", "-IBc"):
            self.assertEqual(graph_contract.inline_sources({"argv": ["python", flags, "import meter"]}), ["import meter"])
        self.assertEqual(graph_contract.inline_sources({"argv": ["python", "-B", "script.py", "-c", "x"]}), ["x"])

    def test_a_check_with_combined_flags_is_inspected_and_what_it_uses_is_in_the_contract(self):
        code = "import meter.std; assert meter.std.format_interval(0) == '00:00'"
        for flags in ("-c", "-Bc"):
            with self.subTest(flags):
                manifest = {**MANIFEST, "checks": [{"name": "smoke", "argv": [sys.executable, flags, code],
                                                    "capabilities": ["core"]}, MANIFEST["checks"][1]]}
                result, report = self.converted({**PROJECT}, manifest)
                self.assertEqual(report["checks_not_inspected"], [])
                self.assertEqual(report["checks_recorded_as_contracts"], ["smoke"])
                self.assertIn("meter.std.format_interval", graph_contract.names(result))
                (self.base / "repo").rename(self.base / ("repo" + flags))


class UncommittedTests(Case):
    """B95: a project that is a directory of a larger repository has its written files committed alike."""

    def test_a_changed_written_file_is_listed_in_a_project_below_the_top_of_the_repository(self):
        top = self.base / "top"
        for name, text in {**PROJECT, "tests/tests_meter.py": TESTS}.items():
            (top / "project" / name).parent.mkdir(parents=True, exist_ok=True)
            (top / "project" / name).write_text(text)
        (top / "README").write_text("a repository holding a project\n")
        # On an input branch, where a conversion writes its files (input_branch).
        for argv in (["init", "-q", "--initial-branch=nanolize/input-0a1b2c3d"], ["config", "user.name", "Owner"],
                     ["config", "user.email", "owner@example.test"], ["add", "."], ["commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=top, check=True, capture_output=True)
        root = top / "project"
        _, report = graph_contract.convert(root, MANIFEST)
        written = report["recovered_files"]["written"]
        self.assertEqual(report["recovered_files"]["commit"], written)
        self.assertNotIn("ignored", report["recovered_files"])
        subprocess.run(report["recovered_files"]["command"], shell=True, cwd=root, check=True, capture_output=True)
        self.assertEqual(graph_contract._uncommitted(root, written), ([], []))
        (root / written[0]).write_text((root / written[0]).read_text() + "\n# changed\n")
        self.assertEqual(graph_contract._uncommitted(root, written), ([written[0]], []))
        # Committed, it is restored from the commit, not removed.
        self.assertEqual(graph_contract._discard_command(root, [written[0]]),
                         "git reset -q -- " + written[0] + " && git checkout -- " + written[0])


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def test_b60_a_graph_contract_manifest_takes_no_enrichment(self):
        from nanolize.knowledge_operations import build_agent_knowledge
        root = repository(self.base, {"pkg/__init__.py": "from .core import value\n",
                                      "pkg/core.py": "def value():\n    return 7\n",
                                      "pkg/extra.py": "def extra():\n    return 8\n"})
        manifest = {"schema_version": 1, "name": "Graph", "goal": "Return values.", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["pkg/core.py", "pkg/__init__.py"],
             "description": "Returns seven.", "surface": "external", "interface": ["Public callable pkg.value() -> int"]},
            {"id": "extra", "label": "Extra", "paths": ["pkg/extra.py"], "description": "Returns eight.", "surface": "internal"}],
            "checks": []}
        built = build_agent_knowledge(root, copy.deepcopy(manifest))["manifest"]
        capabilities.plan_capabilities(root, built)  # without an enrichment the written manifest plans
        for enrichment in ({"schema_version": 1, "overview": "Return values to callers."},
                           {"schema_version": 1, "evidence": [{"id": "obs", "kind": "observation", "description": "Seen."}]},
                           {"schema_version": 1, "contracts": [{
                               "id": "api.result", "capabilities": ["core"], "kind": "interface", "status": "reviewed",
                               "statement": "Produce one integer result.", "evidence_ids": [], "details": {}}]}):
            with self.subTest(enrichment=sorted(enrichment)):
                with self.assertRaisesRegex(ValueError, "graph-contract manifest takes no enrichment"):
                    build_agent_knowledge(root, copy.deepcopy(manifest), enrichment=enrichment)

    def test_b61_a_dependency_the_manifest_no_longer_declares_is_required_no_more(self):
        from nanolize import rewrite
        from nanolize.knowledge import build_knowledge, compile_knowledge
        from nanolize.understanding import bind_understanding
        import understanding_fixture
        root = repository(self.base, {"pkg/__init__.py": "", "pkg/core.py": "def value():\n    return 7\n",
                                      "pkg/report.py": "from .fmt import fmt\n\ndef report():\n    return fmt(7)\n",
                                      "pkg/fmt.py": "def fmt(x):\n    return str(x)\n"})
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        # The structure index of the project: report.py imports fmt and calls it.
        index = understanding_fixture.written_index(
            self.base / "index.db", root, head, {"value": ("pkg/core.py", 1), "report": ("pkg/report.py", 3), "fmt": ("pkg/fmt.py", 1)},
            [("pkg/report.py", "pkg/fmt.py", "imports", "import", 1), ("pkg/report.py", "fmt", "imports", "import", 1),
             ("report", "fmt", "calls", "import", 4)])
        manifest = {"schema_version": 1, "name": "Graph", "goal": "Return values.", "capabilities": [
            {"id": "core", "label": "Core", "paths": ["pkg/core.py", "pkg/__init__.py"], "required": True},
            {"id": "report", "label": "Report", "paths": ["pkg/report.py"], "depends_on": ["fmt"]},
            {"id": "fmt", "label": "Formatting", "paths": ["pkg/fmt.py"]}],
            "checks": [{"name": "smoke", "argv": [sys.executable, "-c", "import pkg.core"], "capabilities": ["core"]}]}
        bound = bind_understanding(root, manifest, index)
        self.assertEqual(bound["status"], "bound", bound)
        manifest = bound["manifest"]
        self.assertEqual([(item["source"], item["target"], item["counts"]) for item in manifest["understanding"]["relations"]],
                         [("report", "fmt", {"imports": 2, "calls": 1})])
        # The owner drops the dependency. The block's relationship is what the original's code does and no
        # requirement: no capability owns another file, so the manifest stays bound, and its plan leaves
        # the formatting out without a conflict.
        edited = copy.deepcopy(manifest)
        next(node for node in edited["capabilities"] if node["id"] == "report")["depends_on"] = []
        plan = capabilities.plan_capabilities(root, edited, excluded=["fmt"])
        self.assertEqual(plan["excluded"], ["fmt"])
        self.assertEqual(plan["selection"]["kept"], ["core", "report"])
        self.assertEqual(compile_knowledge(plan)["blocking_issues"], [])
        rewrite.contract(plan)
        # The dependency the manifest still declares stays a requirement, and leaving its target out takes
        # the capability that needs it out too.
        self.assertEqual(compile_knowledge(capabilities.plan_capabilities(root, manifest, excluded=[]))["blocking_issues"], [])
        self.assertEqual(capabilities.plan_capabilities(root, manifest, excluded=["fmt"])["selection"]["kept"], ["core"])
        library = build_knowledge(capabilities.plan_capabilities(root, manifest, excluded=[])["manifest"])
        self.assertEqual([(item["source"], item["target"]) for item in library["relations"] if item["kind"] == "required"],
                         [("report", "fmt")])
        self.assertEqual([(item["source"], item["target"], item["status"]) for item in library["relations"]
                          if item["kind"] == "related"], [("report", "fmt", "extracted")])
        self.assertEqual([item["kind"] for item in build_knowledge(plan["manifest"])["relations"]], ["related"])

    def test_b62_records_of_two_capabilities_about_one_carried_file_stay_apart(self):
        from nanolize import rewrite
        from nanolize.knowledge import build_knowledge, carried_contracts, compile_knowledge
        root = repository(self.base, {"core.py": "def value():\n    return 7\n", "optional.py": "def extra():\n    return 8\n",
                                      "data/table.csv": "a,b\n1,2\n",
                                      "tests/test_core.py": "from core import value\n\ndef test_value():\n    assert value() == 7\n"})
        manifest = {"schema_version": 1, "name": "Carried", "goal": "Return values.", "carry": ["data/table.csv"],
                    "capabilities": [
                        {"id": "core", "label": "Core", "required": True, "paths": ["core.py"], "description": "Returns seven."},
                        {"id": "optional", "label": "Optional", "paths": ["optional.py"], "description": "Returns eight."}],
                    "checks": [{"name": "core-check", "argv": [sys.executable, "-m", "pytest", "tests/test_core.py"],
                                "capabilities": ["core"]},
                               {"name": "optional-check", "argv": [sys.executable, "-c", "pass"], "capabilities": ["optional"]}]}
        enrichment = {"schema_version": 1, "contracts": [
            {"id": "core.table", "capabilities": ["core"], "kind": "data", "status": "reviewed", "evidence_ids": [],
             "statement": "The rows of data/table.csv give the first column a.", "details": {}},
            {"id": "optional.table", "capabilities": ["optional"], "kind": "data", "status": "reviewed", "evidence_ids": [],
             "statement": "The second column of data/table.csv is b.", "details": {}}]}
        manifest["knowledge"] = build_knowledge(capabilities.plan_capabilities(root, manifest, excluded=[])["manifest"],
                                                enrichment)
        plan = capabilities.plan_capabilities(root, manifest, excluded=["optional"])
        package = compile_knowledge(plan)
        self.assertEqual(package["blocking_issues"], [])
        carried = [item for item in package["contracts"] if item["statement"].startswith("Carried file data/table.csv")]
        self.assertEqual([item["capabilities"] for item in carried], [["core"]])
        rewrite.contract(plan)
        # One record for each list of capabilities, each counting its own records.
        found = carried_contracts(manifest["knowledge"]["contracts"], ["data/table.csv"], ["data/table.csv", "core.py"])
        added = [item for item in found if item["statement"].startswith("Carried file")]
        self.assertEqual([(item["capabilities"], "1 record that" in item["statement"]) for item in added],
                         [(["core"], True), (["optional"], True)])
        self.assertEqual(len({item["id"] for item in added}), 2)


class PytestConfigurationTests(unittest.TestCase):
    """B97: the configuration pytest reads is the one a repository is read with."""

    def test_a_pytest_ini_without_a_section_is_the_configuration_and_an_empty_one(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            (root / "pytest.ini").write_text("# marks the rootdir; settings live in setup.cfg (stale)\n")
            (root / "setup.cfg").write_text("[metadata]\nname = net\n\n[tool:pytest]\npython_files = check_*.py\n")
            self.assertEqual(repository_module.pytest_collection(root), ([], set()))
            (root / "pytest.ini").unlink()
            self.assertEqual(repository_module.pytest_collection(root), (["check_*.py"], set()))
            # A .pytest.ini without the section is no configuration to pytest: it reads on.
            (root / ".pytest.ini").write_text("# nothing\n")
            self.assertEqual(repository_module.pytest_collection(root), (["check_*.py"], set()))


if __name__ == "__main__":
    unittest.main()
