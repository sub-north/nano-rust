# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a conversion and the freeze audit read a test file: a string that is data in a comparison is
no use of the name it spells, and a name that a test takes from its own package is followed to the
name of the project it stands for."""
import ast
import subprocess
import tempfile
import unittest
from pathlib import Path

from nanolize import capabilities, graph_contract, leaf_test_design
from nanolize.leaf_assignment import static_evidence

MODULES = {"pkg": {"Version", "parse", "_structures"}, "pkg._structures": {"Infinity"}, "pkg.version": {"Version"}}
EXTERNAL = ["pkg.Version", "pkg.parse"]
# packaging: a designed test asserted that the Sphinx configuration lists a private type among the
# references it does not check. The string is data: the test compares it and resolves nothing.
DATA = ('import runpy\n\n\ndef test_the_documentation_ignores_the_private_types():\n'
        '    settings = runpy.run_path("docs/conf.py")\n'
        '    assert ("py:class", "pkg._structures.Infinity") in settings["nitpick_ignore"]\n'
        '    assert settings["nitpick_ignore"][0] == ("py:class", "pkg._structures.Infinity")\n')

TOMLI = {
    "tomli/__init__.py": 'from ._parser import loads\n\n__all__ = ["loads"]\n',
    "tomli/_parser.py": 'def loads(text):\n    key, _, value = text.partition(" = ")\n    return {key: int(value)}\n',
    # tomli: by changing this one line, the tests run against another module name.
    "tests/__init__.py": '__all__ = ("tomllib",)\n\nimport tomli as tomllib\n',
    "tests/test_data.py": 'from . import tomllib\n\n\ndef test_loads():\n    assert tomllib.loads("a = 1") == {"a": 1}\n',
    "tests/test_misc.py": ('from . import tomllib\n\n\ndef test_the_parser_is_a_file():\n'
                           '    assert tomllib._parser.__file__\n\n\n'
                           'def test_loads_again():\n    assert tomllib.loads("b = 2") == {"b": 2}\n'),
}
MANIFEST = {"schema_version": 1, "name": "Tomli", "goal": "Read TOML.", "capabilities": [
    {"id": "app", "label": "Application", "required": True},
    {"id": "core", "label": "Parsing", "parent": "app", "required": True, "description": "Parses a document.",
     "paths": ["tomli/__init__.py", "tomli/_parser.py"]}],
    "checks": [
        {"name": "data", "argv": ["python", "-m", "pytest", "tests/test_data.py"], "capabilities": ["core"]},
        {"name": "misc", "argv": ["python", "-m", "pytest", "tests/test_misc.py"], "capabilities": ["core"]}]}


def repository(base, files):
    """A committed repository of ``files``, checked out on an input branch: where a conversion
    writes the test files it recovers (input_branch)."""
    root = Path(base) / "repo"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for argv in (["init", "-q", "--initial-branch=nanolize/input-0a1b2c3d"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
        subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
    return root


class DataStringTests(unittest.TestCase):
    def strict(self, source):
        return sorted(graph_contract.outside(graph_contract.uses(source, {"pkg"}, strict=True, modules=MODULES), EXTERNAL))

    def test_a_string_that_is_compared_spells_a_name_without_using_it(self):
        self.assertEqual(self.strict(DATA), [])
        self.assertEqual(leaf_test_design._contract_reasons(DATA, {"pkg"}, EXTERNAL, MODULES), [])
        # A literal that a name is bound to once and that is only compared is data too.
        self.assertEqual(self.strict('EXPECTED = [("py:class", "pkg._structures.Infinity")]\n\n\ndef test_a(found):\n'
                                     '    assert found == EXPECTED\n'), [])
        self.assertEqual(graph_contract.private_structure(ast.parse(DATA), {"pkg"}, EXTERNAL, bound=MODULES), {})

    def test_a_string_that_something_may_look_up_is_still_a_use(self):
        for source in (
                'import importlib\n\n\ndef test_a():\n    importlib.import_module("pkg._structures")\n',
                'from unittest import mock\n\n\ndef test_a():\n    with mock.patch("pkg._structures.Infinity"):\n        pass\n',
                'import sys\n\n\ndef test_a():\n    assert sys.modules["pkg._structures"]\n',
                'import pytest\n\n\n@pytest.mark.parametrize("name", ["pkg._structures.Infinity"])\ndef test_a(name):\n    pass\n',
                # Bound once and compared, but also handed to a call: not data.
                'import importlib\nNAME = "pkg._structures"\n\n\ndef test_a(found):\n    assert found == NAME\n'
                '    importlib.import_module(NAME)\n',
                # Bound twice: not one literal.
                'NAME = "pkg._structures"\nNAME = "pkg._structures.Infinity"\n\n\ndef test_a(found):\n    assert found == NAME\n'):
            with self.subTest(source=source):
                self.assertTrue(self.strict(source))
        self.assertEqual(leaf_test_design._contract_reasons(
            'import importlib\n\n\ndef test_a():\n    importlib.import_module("pkg._structures")\n', {"pkg"}, EXTERNAL, MODULES)[0],
            "outside_external_contract")
        found = graph_contract.private_structure(ast.parse(
            'import importlib\n\n\ndef test_a():\n    importlib.import_module("pkg._structures")\n'), {"pkg"}, EXTERNAL, bound=MODULES)
        self.assertEqual(found, {"pkg._structures": "spelled"})

    def test_a_kept_check_that_asserts_on_such_data_has_no_private_name_stated_for_it(self):
        with tempfile.TemporaryDirectory() as base:
            root = repository(base, {
                "pkg/__init__.py": 'from .version import Version\n\n__all__ = ["Version"]\n',
                "pkg/version.py": "class Version:\n    pass\n", "pkg/_structures.py": "class Infinity:\n    pass\n",
                "docs/conf.py": 'nitpick_ignore = [("py:class", "pkg._structures.Infinity")]\n',
                "tests/test_docs.py": "from pkg import Version\n" + DATA})
            manifest = {"schema_version": 1, "name": "P", "goal": "Versions.", "capabilities": [
                {"id": "app", "label": "Application", "required": True},
                {"id": "core", "label": "Versions", "parent": "app", "required": True, "description": "Versions.",
                 "paths": ["pkg/__init__.py", "pkg/version.py", "pkg/_structures.py"]}],
                "checks": [{"name": "docs", "argv": ["python", "-m", "pytest", "tests/test_docs.py"], "capabilities": ["core"]}]}
            result, report = graph_contract.convert(root, manifest)
            self.assertEqual((report["checks_left_out"], report["checks_kept_with_names_stated"]), ({}, {}))
            self.assertNotIn("pkg._structures.Infinity", graph_contract.names(result))


class TestSideAliasTests(unittest.TestCase):
    def aliases(self, files, path="tests/test_a.py", unresolved=None):
        return graph_contract.test_side_aliases(path, ast.parse(files[path]), files.get, {"tomli"}, unresolved)

    def test_a_name_a_test_package_binds_to_the_project_is_followed(self):
        test = {"tests/test_a.py": "from . import tomllib\nfrom .helpers import parser, make, lib as other\n"}
        self.assertEqual(self.aliases({**test, "tests/__init__.py": "import tomli as tomllib\n",
                                       "tests/helpers.py": ("from tomli import _parser as lib\nfrom . import tomllib\n"
                                                            "parser = tomllib._parser\n\n\ndef make():\n    return 1\n")}),
                         {"tomllib": "tomli", "parser": "tomli._parser", "other": "tomli._parser"})
        # Found from the repository's root as well, and by the name importorskip is given.
        self.assertEqual(self.aliases({"tests/test_a.py": "from tests.support import lib, plain\n",
                                       "tests/support.py": "import pytest\nlib = pytest.importorskip('tomli._parser')\nplain = 3\n"}),
                         {"lib": "tomli._parser"})
        # With a fallback beside it, the name is the project's.
        self.assertEqual(self.aliases({"tests/test_a.py": "from . import tomllib\n", "tests/__init__.py": (
            "try:\n    import tomllib\nexcept ImportError:\n    import tomli as tomllib\n")}), {"tomllib": "tomli"})
        # A module of the tests is no alias, and neither is what the project itself is imported as.
        self.assertEqual(self.aliases({"tests/test_a.py": "from . import helpers\nfrom tomli import loads\n",
                                       "tests/__init__.py": "", "tests/helpers.py": "import tomli as helpers\n"}), {})

    def test_what_cannot_be_followed_is_named(self):
        unresolved = set()
        files = {"tests/test_a.py": "from .helpers import made, starred, plain, both\n",
                 "tests/helpers.py": ("from tomli import *\nimport tomli\nimport tomli._parser\nmade = tomli.loads('a = 1')\nplain = 1\n"
                                      "both = tomli\nboth = tomli._parser\n")}
        self.assertEqual(self.aliases(files, unresolved=unresolved), {})
        self.assertEqual(unresolved, {"tests/helpers.py: made", "tests/helpers.py: starred", "tests/helpers.py: both"})


class ConversionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = repository(temporary.name, TOMLI)

    def test_a_private_name_reached_through_the_test_packages_own_name_leaves_the_check_out(self):
        # tomli: tomllib._parser.__file__ was not seen as private access, and the check was kept in silence.
        result, report = graph_contract.convert(self.root, MANIFEST, recover=False)
        self.assertEqual(report["checks_left_out"], {"misc": ["tomli._parser", "tomli._parser.__file__"]})
        self.assertEqual([check["name"] for check in result["checks"]], ["data"])
        self.assertNotIn("test_side_names_not_followed", report)
        (entry,) = result["original_checks"]
        self.assertEqual({test["id"].split("::")[1]: test["coupled"] for test in entry["tests"]},
                         {"test_the_parser_is_a_file": True, "test_loads_again": False})
        # Taken apart, the test that uses the public name through the tests' own name comes back.
        result, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["checks_split"]["misc"], {"kept": 0, "recovered": 1, "migrate": 0, "internal": 1,
                                                          "not_behavior": 0, "checks": ["recovered-test_misc"]})
        written = (self.root / "tests/test_nanolize_recovered_test_misc.py").read_text()
        self.assertIn("def test_loads_again", written)
        self.assertNotIn("_parser", written)
        self.assertEqual(report["checks_recovered"]["recovered-test_misc"]["capabilities"], ["core"])

    def test_the_freeze_audit_follows_the_same_name(self):
        kept, report = graph_contract.convert(self.root, MANIFEST, keep_checks=True)
        plan = capabilities.plan_capabilities(self.root, kept, excluded=[])
        checks = {check["name"]: check for check in plan["manifest"]["checks"]}
        info, _ = static_evidence(self.root, plan, checks, {"provenance_ref": None}, {"core"})
        self.assertEqual({name: "structure_coupled_test" in item["mapping_warnings"] for name, item in info.items()},
                         {"data": False, "misc": True})
        self.assertEqual(info["misc"]["structure_symbols"], ["tomli._parser"])

    def test_a_name_that_cannot_be_followed_is_in_the_report(self):
        (self.root / "tests/__init__.py").write_text("import importlib\n\ntomllib = importlib.import_module('tom' + 'li')\n")
        result, report = graph_contract.convert(self.root, MANIFEST)
        self.assertEqual(report["test_side_names_not_followed"], ["tests/__init__.py: tomllib"])
        self.assertEqual(report["checks_left_out"], {})  # nothing is seen through that name: a reviewer has to look


if __name__ == "__main__":
    unittest.main()
