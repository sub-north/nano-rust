# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""graph_contract: a manifest whose capabilities declare an external contract. Its author is given
the graph and that contract instead of a detailed library, its checks are behavior tests that
enter through the contract, and a manifest that declares none reads as it always did."""
import copy
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_execution as execution_fixture
import test_leaf_test_design as design_fixture
from test_leaf_test_validity import POLICY
from nanolize import (capabilities, cli, effort_runner, execution_readiness, graph_contract, knowledge,
                      leaf_test_design, prompts, rewrite, rewrite_policy, scopes)
from nanolize.leaf_coverage import leaf_coverage
from nanolize.leaf_test_validity import validate_policy

PACKAGE = {
    "pkg/__init__.py": 'from .core import read, Reader\nfrom ._util import clamp as limit\n\n__all__ = ["read", "Reader", "limit"]\n',
    "pkg/core.py": ("from ._util import clamp\n\n\ndef read(config: dict, key: str, default=None) -> object:\n"
                    "    return config.get(key, default)\n\n\nclass Reader(dict):\n    def __init__(self, source):\n"
                    "        self.source = source\n\n    def load(self, name: str) -> int:\n        return clamp(len(name))\n\n"
                    "    def _hidden(self):\n        pass\n\n    @property\n    def size(self):\n        return 1\n"),
    "pkg/_util.py": "def clamp(value, low=0, high=10):\n    return max(low, min(high, value))\n",
    "pkg/report.py": ("import argparse\n\n\ndef render(rows, *, width=80):\n    return str(rows)[:width]\n\n\n"
                      "def helper():\n    return 1\n\n\nif __name__ == '__main__':\n    parser = argparse.ArgumentParser()\n"
                      "    parser.add_argument('--width', type=int)\n    parser.add_argument('rows')\n"),
    "tests/test_core.py": "from pkg import read\n\n\ndef test_read():\n    assert read({'a': 1}, 'a') == 1\n",
    "tests/test_util.py": "from pkg._util import clamp\n\n\ndef test_clamp():\n    assert clamp(99) == 10\n",
    "tests/test_report.py": "import pkg.report as report\n\n\ndef test_render():\n    assert report.render([1]) == '[1]'\n",
}
MANIFEST = {"schema_version": 1, "name": "Settings", "goal": "Read settings.", "capabilities": [
    {"id": "app", "label": "Application", "required": True},
    {"id": "core", "label": "Reading", "parent": "app", "required": True, "description": "Reads a setting with a default.",
     "paths": ["pkg/core.py", "pkg/__init__.py"]},
    {"id": "util", "label": "Clamping", "parent": "app", "description": "Keeps a number in a range.", "paths": ["pkg/_util.py"]},
    {"id": "report", "label": "Report", "parent": "app", "description": "Renders rows.", "paths": ["pkg/report.py"],
     "depends_on": ["core"]}],
    "checks": [
        {"name": "core tests", "argv": ["python", "-m", "pytest", "tests/test_core.py"], "capabilities": ["core"]},
        {"name": "util tests", "argv": ["python", "-m", "pytest", "tests/test_util.py"], "capabilities": ["util"]},
        {"name": "report tests", "argv": ["python", "-m", "pytest", "tests/test_report.py"], "capabilities": ["report"]}]}
READ = "Public callable pkg.read(config: dict, key: str, default=None) -> object"
TEMPLATE = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}


def tables_offered(report):
    """The data tables a conversion's report offers to carry: the entries of ``carry_candidates`` of that kind."""
    return [item["paths"][0] for item in report["carry_candidates"] if item["kind"] == "data_table"]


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


class Project(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-graph-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = repository(self.base, PACKAGE)
        self.graph, self.report = graph_contract.convert(self.root, MANIFEST)

    def plan(self, manifest=None, **options):
        return capabilities.plan_capabilities(self.root, self.graph if manifest is None else manifest,
                                              **{"excluded": [], **options})

    def node(self, name, manifest=None):
        return next(node for node in (manifest or self.graph)["capabilities"] if node["id"] == name)


class ProposalTests(Project):
    def test_a_capability_s_interface_is_what_public_modules_export(self):
        self.assertEqual(self.node("core")["interface"], [
            READ, "Public class pkg.Reader (bases: dict)", "Public callable pkg.Reader.__init__(self, source)",
            "Public callable pkg.Reader.load(self, name: str) -> int", "Public name pkg.Reader.size"])
        # A private module's name is proposed where a public one re-exports it, for the capability that defines it.
        self.assertEqual((self.node("util")["surface"], self.node("util")["interface"]),
                         ("external", ["Public callable pkg.limit(value, low=0, high=10)"]))
        # No __all__: what a test uses, and the program with its options.
        self.assertEqual(self.node("report")["interface"], [
            "Program pkg/report.py: command-line options --width", "Public callable pkg.report.render(rows, *, width=80)"])
        self.assertEqual((self.node("app")["surface"], self.node("app")["interface"]), ("internal", []))

    def test_an_internal_capability_of_a_converted_manifest_lists_an_empty_interface(self):
        # bidict, detectron2: scripts that read every capability's interface stopped with KeyError: 'interface'
        # on an internal one. The empty list means what its absence meant.
        self.assertEqual([node["interface"] for node in self.graph["capabilities"] if node["surface"] == "internal"], [[]])
        self.assertTrue(all("interface" in node for node in self.graph["capabilities"]))
        bare = copy.deepcopy(self.graph)
        self.node("app", bare).pop("interface")
        self.assertEqual(self.plan(bare), self.plan())  # the same manifest: its digest, its contract, its knowledge
        self.assertNotIn("interface", self.node("app", self.plan()["manifest"]))
        self.assertEqual(graph_contract.convert(self.root, self.graph)[0]["capabilities"], self.graph["capabilities"])

    def test_checks_of_internal_names_are_left_out_and_reported(self):
        self.assertEqual([check["name"] for check in self.graph["checks"]], ["core tests", "report tests"])
        self.assertEqual(self.report["checks_left_out"], {"util tests": ["pkg._util.clamp"]})
        self.assertEqual((self.report["external_capabilities"], self.report["internal_capabilities"],
                          self.report["interface_entries"], self.report["external_capabilities_without_check"]),
                         (3, 1, 8, ["util"]))
        kept, _ = graph_contract.convert(self.root, MANIFEST, keep_checks=True)
        self.assertEqual(len(kept["checks"]), 3)

    COUPLED = {
        # bidict: a test read and replaced a private hook of an exported class (BidictBase._write).
        "tests/test_hook.py": ("from pkg import Reader\n\n\ndef test_hook(monkeypatch):\n    calls = []\n"
                               "    monkeypatch.setattr(Reader, '_hidden', lambda self: calls.append(1))\n"
                               "    assert Reader._hidden\n"),
        # packaging: a private method mocked on an instance, a private name by the string a mock is
        # given, and private names that came through a helper test module.
        "tests/test_instance.py": ("from unittest import mock\nimport pkg\n\n\ndef test_it():\n    reader = pkg.Reader('x')\n"
                                   "    with mock.patch.object(reader, '_hidden'):\n        assert reader.load('ab') == 2\n"),
        "tests/test_string.py": ("from unittest import mock\nfrom pkg import read\n\n\ndef test_it():\n"
                                 "    with mock.patch('pkg.core._cache', {}):\n        assert read({}, 'a', 1) == 1\n"),
        "tests/helpers.py": "from pkg._util import clamp\n\n\ndef top():\n    return clamp(99)\n",
        "tests/test_helper.py": ("from pkg import read\nfrom .helpers import top\n\n\ndef test_it():\n"
                                 "    assert read({}, 'a', top()) == 10\n"),
        "tests/deep/conftest.py": ("import pytest\nimport pkg.core\n\n\n@pytest.fixture(autouse=True)\ndef clean():\n"
                                   "    pkg.core._seen = []\n"),
        "tests/deep/test_under.py": "from pkg import read\n\n\ndef test_it():\n    assert read({}, 'a', 1) == 1\n",
        # None of these is private structure: an instance's public members, a dunder, a public attribute
        # of the contract that a test sets, a namedtuple's own methods, another project's private names,
        # and asking whether a private name is there (hasattr, getattr with a default).
        "tests/test_public.py": ("import os\nimport pkg\n\n\ndef test_it(monkeypatch):\n    reader = pkg.Reader('x')\n"
                                 "    assert reader.load('ab') == 2 and reader.size == 1 and reader.__class__ is pkg.Reader\n"
                                 "    reader.source = 'y'\n    monkeypatch.setattr(pkg.Reader, 'size', 2)\n"
                                 "    assert pkg.read({}, 'a', 1)._asdict if False else os._exit\n"
                                 "    assert not hasattr(pkg.Reader, '_seen') and getattr(pkg.Reader, '_count', None) is None\n"),
    }

    def test_a_check_coupled_to_private_structure_is_left_out_as_the_freeze_audit_would_flag_it(self):
        root = repository(self.base / "coupled", {**PACKAGE, **self.COUPLED,
                                                  "pkg/core.py": PACKAGE["pkg/core.py"] + "\n_cache = {}\n"})
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"] += [{"name": name, "argv": ["python", "-m", "pytest", "tests/" + name + ".py"],
                                "capabilities": ["core"]}
                               for name in ("test_hook", "test_instance", "test_string", "test_helper", "deep/test_under",
                                            "test_public")]
        result, report = graph_contract.convert(root, manifest)
        # Certain coupling in a check's own code leaves the check out: a private import (packaging: one that
        # comes through a helper test module the check imports), a private attribute read off an imported name.
        self.assertEqual(report["checks_left_out"], {"util tests": ["pkg._util.clamp"], "test_helper": ["pkg._util.clamp"]})
        # Inferred coupling keeps the check and states the name where it belongs, in words an author reads:
        # a private method mocked on an instance, a name spelled in the string a mock is given (packaging).
        # So does whatever a file shared with other tests uses, in any form: a conftest.py above the test.
        # A check is judged against the contract as it stands in the end: test_hook reads Reader._hidden off
        # the class for certain (bidict), but test_instance had that name stated, so it is kept too.
        self.assertEqual([check["name"] for check in result["checks"]],
                         ["core tests", "report tests", "test_hook", "test_instance", "test_string", "deep/test_under",
                          "test_public"])
        self.assertEqual(report["checks_kept_with_names_stated"],
                         {"test_instance": ["pkg.Reader._hidden"], "test_string": ["pkg.core._cache"],
                          "deep/test_under": ["pkg.core._seen"]})
        self.assertNotIn("checks_kept_with_names_not_stated", report)
        # An entry stands after those of the name it is a member of, not at the end of the capability.
        self.assertEqual(self.node("core", result)["interface"][4:], [
            "Public name pkg.Reader.size",
            "Public name pkg.Reader._hidden (an attribute of its instances: a kept check of the original reads or replaces it)",
            "Public name pkg.core._cache (a kept check of the original reads or replaces it under this name)",
            "Public name pkg.core._seen (a kept check of the original reads or replaces it under this name)"])
        # Without the check that had the name stated, the one that certainly reads it is left out (bidict).
        alone = copy.deepcopy(manifest)
        alone["checks"] = [check for check in alone["checks"] if check["name"] != "test_instance"]
        self.assertEqual(graph_contract.convert(root, alone)[1]["checks_left_out"],
                         {"util tests": ["pkg._util.clamp"], "test_hook": ["pkg.Reader._hidden"],
                          "test_helper": ["pkg._util.clamp"]})
        # Converting the result again changes nothing.
        self.assertEqual(graph_contract.convert(root, result)[0], result)
        self.assertNotIn("test_", " ".join(self.node("core", result)["interface"]))
        external = graph_contract.names(result)
        stated = {"pkg.Reader._hidden", "pkg.core._cache", "pkg.core._seen"}
        self.assertLessEqual(stated, set(external))
        self.plan(result)
        # Each file by the one definition, against the contract as it was proposed.
        import ast
        from nanolize.leaf_assignment import static_evidence
        proposed = set(external) - stated
        bound = graph_contract.module_names(root, {"pkg/__init__.py", "pkg/core.py", "pkg/_util.py", "pkg/report.py"})
        found = {name: graph_contract.private_structure(ast.parse(text), {"pkg"}, proposed, graph_contract.classes(result), bound)
                 for name, text in self.COUPLED.items()}
        self.assertEqual(found, {
            "tests/test_hook.py": {"pkg.Reader._hidden": "attribute"}, "tests/test_instance.py": {"pkg.Reader._hidden": "instance"},
            "tests/test_string.py": {"pkg.core._cache": "spelled"}, "tests/helpers.py": {"pkg._util.clamp": "import"},
            "tests/test_helper.py": {}, "tests/deep/conftest.py": {"pkg.core._seen": "attribute"},
            "tests/deep/test_under.py": {}, "tests/test_public.py": {}})
        # A check's own files are all read, however many; the files they bring are bounded.
        many = {"tests/test_%03d.py" % index: "from tests import shared_%03d\n" % index for index in range(300)}
        shared = {"tests/shared_%03d.py" % index: "" for index in range(300)}
        reached = graph_contract._reached(sorted(many), {**many, **shared, "tests/conftest.py": ""})
        self.assertEqual((reached[:300], len(reached)), (sorted(many), 300 + graph_contract.MAX_HELPERS))

        def audit(manifest):
            """{warning: the checks it is given to}, of the three warnings about private structure."""
            plan = capabilities.plan_capabilities(root, manifest, excluded=[])
            checks = {check["name"]: check for check in plan["manifest"]["checks"]}
            info, _ = static_evidence(root, plan, checks, {"provenance_ref": None}, {"core", "util", "report"})
            return {code: {name for name, item in info.items() if code in item["mapping_warnings"]}
                    for code in ("structure_coupled_test", "inferred_structure_coupling", "inherited_structure_coupling")}, info

        # The freeze audit reads the files conversion read and flags, by the same definition, only checks that
        # conversion leaves out and none of those it kept: a name the contract states is no private structure.
        # So test_hook, kept here, is not flagged either: another kept check had its name stated.
        kept, _ = graph_contract.convert(root, manifest, keep_checks=True)
        audited, _ = audit(kept)
        self.assertEqual(audited, {"structure_coupled_test": {"util tests", "test_helper"},
                                   "inferred_structure_coupling": set(), "inherited_structure_coupling": set()})
        self.assertEqual(audited["structure_coupled_test"], set(report["checks_left_out"]))
        # A manifest that states none of the names (one converted before conversion stated them, or one whose
        # owner declared the contract): only a certain form in a check's own code keeps it from counting as a
        # leaf's test. An inferred form, and whatever a shared conftest.py uses, is a warning that leaves it valid.
        bare = copy.deepcopy(kept)
        self.node("core", bare)["interface"] = [entry for entry in self.node("core", bare)["interface"]
                                                if "kept check" not in entry]
        audited, info = audit(bare)
        self.assertEqual(audited, {"structure_coupled_test": {"util tests", "test_helper", "test_hook"},
                                   "inferred_structure_coupling": {"test_instance", "test_string"},
                                   "inherited_structure_coupling": {"deep/test_under"}})
        self.assertEqual((info["test_hook"]["structure_symbols"], info["test_instance"]["structure_symbols"],
                          info["deep/test_under"]["structure_symbols"]),
                         (["pkg.Reader._hidden"], ["pkg.Reader._hidden"], ["pkg.core._seen"]))
        from nanolize.leaf_test_validity import test_problems
        observed = {"baseline_passed": True, "stability": "stable"}
        knocked = {"outcome": "killed", "kill_kind": "behavior"}
        self.assertEqual([test_problems({**info[name], **observed}, knocked)
                          for name in ("test_hook", "test_instance", "deep/test_under")], [["private_structure"], [], []])
        # A capability whose contract its owner declared stands: the name is reported, not stated.
        owned = copy.deepcopy(manifest)
        self.node("core", owned)["interface"] = [READ, "Public class pkg.Reader (bases: dict)"]
        result, report = graph_contract.convert(root, owned)
        self.assertEqual(self.node("core", result)["interface"], [READ, "Public class pkg.Reader (bases: dict)"])
        self.assertEqual(report["checks_kept_with_names_not_stated"],
                         {"test_instance": ["pkg.Reader._hidden"], "test_string": ["pkg.core._cache"],
                          "deep/test_under": ["pkg.core._seen"]})
        # A manifest that declares no contract is audited as it always was.
        self.assertEqual(audit(manifest)[0]["structure_coupled_test"], {"util tests", "test_hook"})

    def test_what_a_reading_takes_for_private_structure(self):
        import ast
        external = {"pkg.read", "pkg.Reader", "pkg.Reader.load", "pkg.Point", "pkg.DEFAULTS", "pkg.config", "pkg.app", "pkg.Color"}
        known = {"pkg.Reader", "pkg.Point", "pkg.Color"}
        bound = {"pkg": {"read", "Reader", "Point", "DEFAULTS", "config", "app", "core", "report", "Color", "_util"},
                 "pkg.core": {"Reader", "read", "_cache", "_seen", "time"}, "pkg.report": {"render", "helper"},
                 "pkg._util": {"clamp"}, "pkg.i18n": {"_"}}
        tests = {"pkg.tests", "pkg.tests._helpers"}

        def found(text, contract=external, **options):
            options = {"classes": known, "bound": bound, "tests": tests, **options}
            return graph_contract.private_structure(ast.parse(text), {"pkg"}, contract, **options)

        # None of these is private structure, though each was once held against a check for certain:
        nothing = {
            "a namedtuple's own methods, on a class or a constant the test imported":
                "from pkg import DEFAULTS, Point\nassert Point._fields and Point._make([1, 2]) and DEFAULTS._replace(x=3)._asdict()\n",
            "an Enum's own names": "from pkg import Color\nassert Color._member_map_ and Color.RED._value_ == 1 and Color._missing_\n",
            "a translation function called _": "from pkg.i18n import _\nassert _('x')\n",
            "a fixture named like the import": "from pkg import app\n\ndef test_a(app):\n    assert app._got_first_request is False\n",
            "a local variable named like the import":
                "from pkg import config\n\ndef test_a(tmp_path):\n    config = load_other(tmp_path)\n    assert config._sections\n",
            "a loop variable named like the import":
                "from pkg import read\n\ndef test_a():\n    for read in items():\n        read._count\n",
            "a name the module binds again": "from pkg import config\nconfig = make()\nconfig._sections\n",
            "a helper module of the package's own tests": "from pkg.tests._helpers import make\nimport pkg.tests._helpers as h\nh._x\n",
            "a string that merely starts like a module":
                "import logging\nlogging.getLogger('pkg._audit')\nassert kind == 'pkg._never_existed'\n",
            "a dunder, a test's own attribute, another project's private name":
                "import pkg, os\npkg.__version__; pkg.Reader.__init__; os._exit\nclass T:\n    def test(self):\n        self._r = 1\n",
            "asking whether a name is there": "import pkg\nhasattr(pkg.Reader, '_x'); getattr(pkg.Reader, '_y', None)\n",
            "what a function returns": "import pkg\nassert pkg.read({}, 'a')._inner\nthing = pkg.read({}, 'b')\nthing._inner\n",
        }
        for label, text in nothing.items():
            with self.subTest(label):
                self.assertEqual(found(text), {})
        # Certain forms.
        self.assertEqual(found("import pkg.core as m\nm._cache\nfrom pkg import core\ncore._seen.clear()\npkg = 1\n"),
                         {"pkg.core._cache": "attribute", "pkg.core._seen": "attribute"})
        # A private module is no end: its member is named. A private attribute is named up to itself,
        # without dunder parts.
        private = "from pkg._util import clamp, other\nimport pkg._util as u\nu._deeper.x\nimport pkg._util\n"
        self.assertEqual(found(private), {"pkg._util.clamp": "import", "pkg._util.other": "import", "pkg._util": "import",
                                          "pkg._util._deeper": "attribute"})
        # Stating one member states neither the others nor what lies behind the module.
        self.assertEqual(found(private, external | {"pkg._util.clamp"}),
                         {"pkg._util.other": "import", "pkg._util._deeper": "attribute"})
        self.assertEqual(found("import pkg\nreader = pkg.Reader('x')\nassert reader.__class__._pool is None\nreader._file.write('x')\n"
                               "pkg.Reader._pool.clear()\n"),
                         {"pkg.Reader._pool": "attribute", "pkg.Reader._file": "instance"})
        # Inferred forms: a name beside an object, a name spelled in a string that the project binds, an
        # attribute the test replaces outside the contract.
        self.assertEqual(found("import pkg\nfrom unittest import mock\n\ndef test_it(monkeypatch):\n"
                               "    monkeypatch.setattr(pkg.report, 'helper', None)\n    pkg.report.width = 3\n"
                               "    mock.patch('pkg.report.render')\n    value = getattr(pkg.Reader, '_count')\n"
                               "    monkeypatch.setattr('pkg.core._seen', 'text')\n    mock.patch('pkg._util.clamp')\n"
                               "    mock.patch('pkg.core.time.sleep')\n    importlib.import_module('pkg._util')\n"
                               "    mock.patch('pkg.core.open')\n"),
                         {"pkg.report.helper": "named", "pkg.report.width": "assigned", "pkg.report.render": "spelled",
                          "pkg.Reader._count": "named", "pkg.core._seen": "spelled", "pkg._util.clamp": "spelled",
                          "pkg.core.time.sleep": "spelled", "pkg._util": "spelled", "pkg.core.open": "spelled"})
        # Without the table of what the project's modules bind no string is looked at.
        self.assertEqual(found("from unittest import mock\nmock.patch('pkg.core._cache')\n", bound=None), {})
        # An instance is one of a class the contract lists.
        self.assertEqual(found("import pkg\nthing = pkg.config()\nthing._x\n"), {})
        # An import brings the nearest file of its name, never a namesake further up that it does not import.
        files = {"tests/unit/test_x.py": "import helpers\n", "tests/unit/helpers.py": "", "tests/helpers.py": "",
                 "helpers.py": "", "tests/integration/helpers.py": ""}
        self.assertEqual(graph_contract._reached(["tests/unit/test_x.py"], files), ["tests/unit/test_x.py", "tests/unit/helpers.py"])

    def test_a_private_module_the_contract_lists_stands_for_its_members_to_both_judges(self):
        # The gates of a designed test took a member of a private module that the contract lists, and designer
        # and reviewer read that a listed class or module stands for its members. The judge of an original test
        # called the same name private: an original test that did what a designed test may do was left out of a
        # conversion and could not count as a leaf's test.
        import ast
        from nanolize import design_static
        # The table of the project's modules, as module_names makes it of the Python files: pkg._impl.fast is a
        # compiled module, which is no such file, so the table holds the name the package binds and no module;
        # pkg._speedups is another, of which the table holds nothing but that name.
        bound = {"pkg": {"run", "core", "_util", "_other", "_impl", "_speedups"}, "pkg.core": {"_Reader", "Reader", "Color"},
                 "pkg._util": {"clamp", "other", "_hidden", "_Helper"},
                 "pkg._other": {"thing"}, "pkg._impl": {"top", "api", "fast", "_deep"}, "pkg._impl.api": {"go"},
                 "pkg._impl._deep": {"x"}}
        module, member, package = ["pkg.run", "pkg._util"], ["pkg.run", "pkg._util.clamp"], ["pkg.run", "pkg._impl"]

        def original(text, contract):
            """What the judge of an original test finds private in ``text``."""
            return graph_contract.private_structure(ast.parse(text), set(bound), contract, bound=bound)

        def designed(text, contract):
            """The codes by which the gates of a designed test refuse ``text``: the static gate's, then the contract's."""
            reasons = (design_static.static_reasons(text, frozenset({"pkg"}), contract)
                       + leaf_test_design._contract_reasons(text, {"pkg"}, contract, bound))
            return [reason for reason in reasons if reason.isidentifier()]

        def texts(name, module=None):
            """A test that calls ``name`` as an attribute of ``module`` (what holds its last part, where none is
            given), and one that imports from ``module`` the first name behind it and calls ``name`` through that."""
            module = module or name.rpartition(".")[0]
            behind = name[len(module) + 1:]
            return (("attribute", "import %s\n\n\ndef test_it():\n    assert %s(3) == 3\n" % (module, name)),
                    ("import", "from %s import %s\n\n\ndef test_it():\n    assert %s(3) == 3\n"
                     % (module, behind.partition(".")[0], behind)))

        for label, contract, name, codes in (
                ("the module is listed: a member of it", module, "pkg._util.clamp", []),
                # Listing one member lists neither the module nor its other members.
                ("one member is listed: another member", member, "pkg._util.other", ["outside_external_contract"]),
                # A listed module does not stand for a member that is private itself.
                ("the module is listed: a private member of it", module, "pkg._util._hidden", ["private_name"]),
                ("a member of a private module that is not listed", module, "pkg._other.thing",
                 ["private_name", "outside_external_contract"]),
                # A listed private package stands for what it binds and for its submodules with what they hold,
                # whether the table of modules holds a submodule or not; not for a submodule that is private itself.
                ("the package is listed: a name it binds", package, "pkg._impl.top", []),
                ("the package is listed: a member of a submodule", package, "pkg._impl.api.go", []),
                ("the package is listed: a member of a submodule that is no Python file", package, "pkg._impl.fast.go", []),
                ("the package is listed: a member of a private submodule", package, "pkg._impl._deep.x", ["private_name"])):
            for form, text in texts(name):
                with self.subTest(label, form=form):
                    found = original(text, contract)
                    self.assertEqual(designed(text, contract), codes)
                    # In these cases one question has one answer: a name the gates of a designed test take is
                    # no private structure of an original test, and a name they refuse is found, in the form the
                    # test uses it in. (Not in every case: where the two judges differ is stated after the loop.)
                    self.assertEqual((found.get(name), bool(found)), (form, True) if codes else (None, False))
        # The judges do not answer alike everywhere, and did not before a listed module stood for its members.
        # Among the ways in which they differ, as the docstring of private_structure says them, cases of each kind,
        # stated as they are. How far a listed name reaches: behind a private module the table holds the member is
        # asked; any other private name is given up to itself by the original's judge, and where the contract
        # lists it, or a listed name lies in it, nothing behind it is asked, while the static gate asks every
        # private part of a name and the contract's gate every name that is not listed, above or under a listed one.
        for label, contract, name, module, private, codes in (
                ("the listed module is no Python file: a private member of it", ["pkg.run", "pkg._speedups"],
                 "pkg._speedups._hidden", None, False, ["private_name"]),
                ("a private class of the listed module is listed: a private member of it",
                 ["pkg.run", "pkg._util", "pkg._util._Helper"], "pkg._util._Helper._cache", "pkg._util", False, ["private_name"]),
                ("one member of a private class is listed: a private member of the class",
                 ["pkg.run", "pkg._util._Helper.run"], "pkg._util._Helper._cache", "pkg._util", False,
                 ["private_name", "outside_external_contract"]),
                ("one member of a private class is listed: another member of the class",
                 ["pkg.run", "pkg._util._Helper.run"], "pkg._util._Helper.other", "pkg._util", False,
                 ["outside_external_contract"]),
                ("a private class of a public module is listed: a private member of it",
                 ["pkg.run", "pkg.core._Reader"], "pkg.core._Reader._pool", "pkg.core", False, ["private_name"]),
                # The other way round: where the contract lists the package at the top beside one member of a
                # private module, the gates of a designed test take another member of that module (each private
                # part lies in a listed name, and the name lies in the listed package); the original's judge names it.
                ("the top package and one member are listed: another member", ["pkg", "pkg._util.clamp"],
                 "pkg._util.other", None, True, []),
                # What a private part is: a name of the form _x_ (an Enum's own) is none to the original's judge
                # and a private name to the static gate; so are the lone _ and a namedtuple's method at a name's end.
                ("an Enum's own name behind a listed class", ["pkg.run", "pkg.core.Color"],
                 "pkg.core.Color.RED._value_", "pkg.core", False, ["private_name"]),
                # Which use is read as a listed name: the original's judge leaves the dunder parts out of a chain
                # and finds the listed private attribute; the static gate reads the name as the text has it. So it
                # is with an instance the test made and with a relative import, which that judge follows.
                ("a dunder part in the chain to a listed private attribute",
                 ["pkg.run", "pkg.core.Reader", "pkg.core.Reader._pool"], "pkg.core.Reader.__class__._pool", "pkg.core",
                 False, ["private_name"])):
            for form, text in texts(name, module):
                with self.subTest(label, form=form):
                    # The whole answer of each judge: nothing at all where the original's judge takes the name.
                    self.assertEqual((original(text, contract), designed(text, contract)),
                                     ({name: form} if private else {}, codes))

    def test_a_name_that_a_test_puts_together_in_a_string_is_read_as_the_string_it_spells(self):
        # tomli: a test imported a private module by importlib.import_module(f"{tomllib.__name__}._types"). Only
        # a string constant was read as a name, so the test was recovered as one of the public interface, and
        # the check written for it held every candidate to that private module.
        import ast
        external = {"pkg.read", "pkg.Reader"}
        bound = {"pkg": {"read", "Reader", "core", "_util"}, "pkg.core": {"Reader", "read", "_cache"}, "pkg._util": {"clamp"}}

        def found(text, **options):
            tree = ast.parse("import importlib, sys\nfrom unittest import mock\nimport pkg\n" + text)
            return graph_contract.private_structure(tree, {"pkg"}, external, {"pkg.Reader"}, **{"bound": bound, **options})

        spellings = {
            "an f-string": 'importlib.import_module(f"{pkg.__name__}._util")\n',
            "a concatenation": 'importlib.import_module(pkg.__name__ + "._util")\n',
            "a percent format": 'importlib.import_module("%s._util" % pkg.__name__)\n',
            "a percent format of several values": 'importlib.import_module("%s.%s" % (pkg.__name__, "_util"))\n',
            "str.format": 'importlib.import_module("{}._util".format(pkg.__name__))\n',
            "str.format by position and by name": 'importlib.import_module("{0}.{last}".format(pkg.__name__, last="_util"))\n',
            "str.join": 'importlib.import_module(".".join([pkg.__name__, "_util"]))\n',
            "a name relative to a package": 'importlib.import_module("._util", package=pkg.__name__)\n',
            "a name relative to a package given by position": 'importlib.util.find_spec("._util", pkg.__name__)\n',
            "a variable that is bound once": 'name = pkg.__name__ + "._util"\nimportlib.import_module(name)\n',
            "a part that is a variable of the module": ('base = pkg.__name__\n\n\ndef test_a():\n'
                                                        '    importlib.import_module(f"{base}._util")\n'),
            "the subscript of sys.modules": 'assert sys.modules[pkg.__name__ + "._util"]\n',
            "constants alone": 'importlib.import_module("pkg." + "_util")\n',
        }
        for label, text in spellings.items():
            with self.subTest(label):
                self.assertEqual(found(text), {"pkg._util": "spelled"})
        # The calls that take a name in a string read one that is put together like one that is written out.
        self.assertEqual(found('getattr(pkg, "_" + "util")\nmock.patch(f"{pkg.__name__}.core._cache")\n'
                               'attribute = "_cache"\nsetattr(pkg.core, attribute, {})\n'),
                         {"pkg._util": "named", "pkg.core._cache": "spelled"})
        # One string is one name: the parts it is put together from are not names of their own.
        self.assertEqual(found('importlib.import_module(pkg.__name__ + "._util" + ".clamp")\n'), {"pkg._util.clamp": "spelled"})
        nothing = {
            "data in a comparison": ('assert name == f"{pkg.__name__}._util"\n'
                                     'assert name in (pkg.__name__ + "._util", "%s._util" % pkg.__name__)\n'),
            "a message": 'raise ValueError(f"{pkg.__name__}._util failed")\n',
            "a field with a conversion or a format": ('importlib.import_module(f"{pkg.__name__!r}._util")\n'
                                                      'importlib.import_module("{:>5}._util".format(pkg.__name__))\n'),
            "a class's name, which is not its dotted name": 'importlib.import_module(pkg.Reader.__name__ + "._util")\n',
            "a variable that is bound twice": ('name = "pkg."\nname = "pkg._"\nimportlib.import_module(name + "_util")\n'),
            "a parameter": 'def test_a(name):\n    importlib.import_module(name + "._util")\n',
            "a name relative to the package above, which is not followed": (
                'importlib.import_module(".._util", package="pkg.core")\n'),
            "a name the project does not bind": 'importlib.import_module(pkg.__name__ + "._never_existed")\n',
        }
        for label, text in nothing.items():
            with self.subTest(label):
                self.assertEqual(found(text), {})
                self.assertEqual(found(text, unknown=True), {})
        # A name that is only known when the test runs: nothing for a reading of a whole check or for the
        # freeze audit, which would have a name stated that nobody can state. Where one test is judged
        # (unknown), a string that starts from the project and is given to something that looks a name up
        # is a name under that module that no reading can follow.
        computed = {
            'importlib.import_module(f"pkg.{backend}")\n': "pkg",
            'pytest.importorskip(pkg.__name__ + suffix)\n': "pkg",
            '__import__("pkg.core." + name)\n': "pkg.core",
            'importlib.import_module("." + name, package=pkg.__name__)\n': "pkg",
            'target = "pkg.core.%s" % name\nmock.patch(target)\n': "pkg.core",
            'monkeypatch.setattr(f"pkg.core.{name}", None)\n': "pkg.core",
            'assert sys.modules["pkg.co" + rest]\n': "pkg",
        }
        for text, module in computed.items():
            with self.subTest(text):
                self.assertEqual(found(text), {})
                self.assertEqual(found(text, unknown=True), {module + ".(computed name)": "computed"})
        for label, text in {
                "a string that nothing looks up": 'raise ValueError(f"pkg.{name} failed")\nlabel = "pkg." + name\n',
                "a name of which nothing is known": 'importlib.import_module(name)\ngetattr(pkg, name)\n',
                "a name of another project": 'importlib.import_module("other." + name)\n',
                "a name that only starts like the project's": 'importlib.import_module("pkg" + name)\n',
                "an object and no string": 'setattr(pkg.core, name, 1)\n',
                # Review: the method of that name of any object counted, and any attribute called modules.
                "an HTTP client's patch and another object's modules": (
                    'client.patch("pkg." + path, data)\nassert registry.modules["pkg." + name]\n')}.items():
            with self.subTest(label):
                self.assertEqual(found(text, unknown=True), {})
        # Without the table of what the project's modules bind no string is looked at.
        self.assertEqual(found('importlib.import_module("pkg." + "_util")\nimportlib.import_module(f"pkg.{name}")\n',
                               bound=None, unknown=True), {})
        # A string may be put together from more parts than Python calls deep: it is read as far as
        # MAX_SPELLED parts, and beyond that it is a string that is not known.
        long = ast.parse("import pkg\nname = pkg.__name__ + '._util'\n")
        for _ in range(3000):
            long.body[1].value = ast.BinOp(left=long.body[1].value, op=ast.Add(), right=ast.Constant(value=""))
        self.assertEqual(graph_contract.private_structure(long, {"pkg"}, external, None, bound),
                         {"pkg._util": "spelled"})

    def test_a_module_or_source_that_a_test_runs_is_read_from_a_command_of_a_python_interpreter(self):
        # ``python -m pkg`` runs pkg/__main__.py: recorded as ``pkg``, the test was a check of whatever owns
        # the package's __init__.py. And any list that held "-m" and a name counted: git commit -m pkg.
        import ast
        bound = {"pkg": {"main", "cli"}, "pkg.cli": {"main"}, "pkg.__main__": {"main"}, "pkg.tool": {"run"}}

        def loaded(text):
            found = set()
            graph_contract.private_structure(ast.parse("import subprocess, sys\n" + text), {"pkg"}, {"pkg.main"}, None, bound,
                                             loaded=found)
            return found

        for text, expected in {
                "subprocess.run([sys.executable, '-m', 'pkg'])\n": {"pkg.__main__"},
                "subprocess.run([sys.executable, '-B', '-m', 'pkg.cli', '--help'])\n": {"pkg.cli"},
                "subprocess.run(['python3', '-m', 'pkg.tool'])\n": {"pkg.tool"},
                "subprocess.run(('/usr/bin/python3.11', '-m', 'pkg.tool'))\n": {"pkg.tool"},
                "run(PYTHON, '-m', 'pkg.tool')\n": {"pkg.tool"},
                "subprocess.run([sys.executable, '-c', 'from pkg.cli import main; main()'])\n": {"pkg.cli.main"},
                # Another program's flags, a module that is none of the project, and a list without an interpreter.
                "subprocess.run(['git', 'commit', '-m', 'pkg'])\n": set(),
                "subprocess.run(['tar', '-c', 'import pkg.cli'])\n": set(),
                "subprocess.run([sys.executable, '-m', 'pytest'])\n": set(),
                "options = ['-m', 'pkg.tool']\n": set(),
        }.items():
            with self.subTest(text):
                self.assertEqual(loaded(text), expected)

    def test_a_private_attribute_read_through_a_class_the_file_derives_is_read_off_the_class_of_the_project(self):
        # bidict: a test file defined ``class Computed(bidict)`` and called Computed._set_reversed(). A name was
        # followed from an import or from a variable bound to a call of one, and a class statement is neither:
        # the test was recovered, and its check needed a private method of every candidate.
        import ast
        external = {"pkg.read", "pkg.Reader", "pkg.Reader.load", "pkg.Point", "pkg.Case"}
        bound = {"pkg": {"read", "Reader", "Point", "Case"}}
        # What the project's source shows each of its classes to bind (class_members).
        binds = {"pkg.Reader": {"load", "source", "_pool", "_file"}, "pkg.Point": {"x", "_fields", "_make"},
                 "pkg.Case": {"reader"}, "pkg.Writer": {"_target"}}

        def found(text, members=binds.get):
            return graph_contract.private_structure(ast.parse(text), {"pkg"}, external, {"pkg.Reader", "pkg.Point"}, bound,
                                                    members=members)

        derived = "from pkg import Reader\n\n\nclass Sub(Reader):\n    pass\n\n\n"
        self.assertEqual(found(derived + "Sub._pool\nx = Sub()\nx._file\n"),
                         {"pkg.Reader._pool": "derived", "pkg.Reader._file": "instance"})
        both = {"pkg.Reader._pool": "derived"}
        for label, text in {
                "a class of a function": ("from pkg import Reader\n\n\ndef test_a():\n    class Local(Reader):\n        pass\n"
                                          "    Local._pool.clear()\n"),
                "a class of a class of the file": derived + "class Deeper(Sub):\n    pass\n\n\nDeeper._pool\n",
                "a base named through its module": "import pkg\n\n\nclass Sub(pkg.Reader, object):\n    pass\n\n\nSub._pool\n",
                "a name given to getattr": derived + "getattr(Sub, '_pool')\n",
                "the class's own methods": (derived.replace("    pass\n", "    def peek(self):\n        return self._pool\n\n"
                                                              "    @classmethod\n    def made(cls):\n        return cls._pool\n")),
                "super()": derived.replace("    pass\n", "    def _pool(self):\n        return super()._pool()\n"),
                "an attribute behind a dunder": derived + "Sub.__base__._pool\nSub.__dict__\n",
        }.items():
            with self.subTest(label):
                self.assertEqual(found(text), both)
        # An attribute the file binds itself is the file's own, and so is every attribute of a class of
        # which a reading does not know every base: a class from elsewhere may be what defines it.
        for label, text in {
                "an attribute the class binds in its body": derived.replace("    pass\n", "    _pool = None\n") + "Sub._pool\n",
                "an attribute a method of the class binds": (derived.replace(
                    "    pass\n", "    def __init__(self):\n        self._mine = 1\n\n    def peek(self):\n        return self._mine\n")
                    + "x = Sub()\nx._mine\n"),
                "an attribute the file assigns to the class": derived + "Sub._pool = []\nSub._pool.append(1)\n",
                "an attribute a class above it in the file binds": (
                    "from pkg import Reader\n\n\nclass Mixin:\n    _pool = []\n\n\nclass Sub(Reader, Mixin):\n    pass\n\n\nSub._pool\n"),
                "a class of no class of the project": "class Plain(dict):\n    pass\n\n\nPlain._pool\nPlain()._pool\n",
                "a base from elsewhere": derived.replace("(Reader)", "(Reader, unittest.TestCase)") + "Sub._pool\n",
                "a metaclass": derived.replace("(Reader)", "(Reader, metaclass=Meta)") + "Sub._pool\n",
                "a name the file binds twice": derived + "class Sub(dict):\n    pass\n\n\nSub._pool\n",
                "a namedtuple's own methods": "from pkg import Point\n\n\nclass Sub(Point):\n    pass\n\n\nSub._fields\nSub._make([1])\n",
                "what a call returns": derived + "Sub()._pool\n",
                "a public attribute": derived + "Sub.load\nSub.width = 3\nx = Sub()\nx.source = 1\n",
                # Review: names were stated in the contract that the project does not define. A private
                # attribute is the project's only where its class is seen to bind it.
                "the test's own marker on an instance of its class": (
                    derived.replace("    pass\n", "    def load(self, name):\n        self._calls.append(name)\n"
                                                    "        return super().load(name)\n")
                    + "def test_a():\n    x = Sub()\n    x._calls = []\n    assert x.load('a') and x._calls == ['a']\n"),
                "an attribute of a base outside the project that the project's class derives from": (
                    "from pkg import Case\n\n\nclass TestNames(Case):\n    def test_name(self):\n"
                    "        assert self._testMethodName == 'test_name'\n"),
                "an attribute the class sets by its name, or lists in its slots": (
                    derived.replace("    pass\n", "    __slots__ = ('_slot',)\n\n    def __init__(self):\n"
                                                    "        setattr(self, '_mine', 1)\n\n    def get(self):\n"
                                                    "        return self._mine, self._slot\n")),
                "a class of the project that the source does not show": (
                    "from pkg import Hidden\n\n\nclass Sub(Hidden):\n    pass\n\n\nSub._pool\n"),
        }.items():
            with self.subTest(label):
                self.assertEqual(found(text), {})
        # Without the lookup of what the project's classes bind, nothing is read through a class of the file.
        self.assertEqual(found(derived + "Sub._pool\nx = Sub()\nx._file\n", members=None), {})
        # Of two classes of the project, the one that binds the attribute is the one it is read off.
        self.assertEqual(found("from pkg import Reader, Writer\n\n\nclass Both(Reader, Writer):\n    pass\n\n\n"
                               "Both._target\nBoth._pool\n"),
                         {"pkg.Writer._target": "derived", "pkg.Reader._pool": "derived"})

    def test_what_a_class_of_the_project_binds_is_read_from_its_source(self):
        files = {
            "lib/__init__.py": "from ._base import Base, Bimap\nfrom .cases import Case\nMap = Bimap\n",
            "lib/_base.py": ("class Base:\n    _table = {}\n    __slots__ = ('_slot',)\n\n    def __init__(self):\n"
                             "        self._items, self.size = [], 0\n        setattr(self, '_named', 1)\n\n"
                             "    @classmethod\n    def _set_reversed(cls):\n        cls.rev = True\n\n\n"
                             "class Bimap(Base):\n    def put(self, key):\n        self._last = key\n"),
            "lib/cases.py": "import unittest\nfrom . import _base\n\n\nclass Case(unittest.TestCase):\n    def reader(self):\n        return 1\n",
            "lib/sub/__init__.py": "", "lib/sub/deep.py": "from .._base import Bimap as Mapping\n\n\nclass Deep(Mapping):\n    _deep = 1\n",
        }
        with tempfile.TemporaryDirectory() as base:
            for name, text in files.items():
                (Path(base) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(base) / name).write_text(text)
            sources = {}
            graph_contract.module_names(base, set(files), sources=sources)
        members = graph_contract.class_members(sources)
        own = {"_table", "__slots__", "_slot", "__init__", "_items", "size", "_named", "_set_reversed", "rev"}
        # Through the package that passes the class on, under another name, and with what its bases bind.
        self.assertEqual(members("lib._base.Base"), own)
        self.assertEqual(members("lib.Bimap"), own | {"put", "_last"})
        self.assertEqual(members("lib.Map"), members("lib.Bimap"))
        self.assertEqual(members("lib.sub.deep.Deep"), own | {"put", "_last", "_deep"})
        # A base outside the project adds nothing that is known: unittest's own attributes are not the project's.
        self.assertEqual(members("lib.Case"), {"reader"})
        # No class statement to be found: a module, a function's name, a name the project does not bind.
        self.assertEqual([members(name) for name in ("lib._base", "lib.missing.Name", "lib.Unknown", "other.Base")], [None] * 4)

    def test_a_base_that_a_class_of_the_project_names_through_a_module_is_followed(self):
        # A verifier's variation of M9: the project wrote ``class Target(base.Base)`` with ``from . import base``,
        # Base defines _hook and Target _anchor, and a test's own subclass of Target calls both. Only a base that
        # is a plain name was followed, so Target was not seen to bind _hook and the test's use of it was missed.
        import ast
        base = "class Base:\n    @classmethod\n    def _hook(cls):\n        return 7\n"
        target = "class Target(%s):\n    @classmethod\n    def _anchor(cls):\n        return 1\n\n    def public(self):\n        return 2\n"
        test = ast.parse("from pkg import Target\n\n\nclass Sub(Target):\n    pass\n\n\nSub._hook()\nSub._anchor()\n")

        def read(files):
            with tempfile.TemporaryDirectory() as root:
                for name, text in files.items():
                    (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
                    (Path(root) / name).write_text(text)
                sources = {}
                bound = graph_contract.module_names(root, set(files), sources=sources)
            return bound, graph_contract.class_members(sources)

        def found(files):
            bound, members = read({"pkg/__init__.py": "from .model import Target\n__all__ = ['Target']\n", "pkg/base.py": base, **files})
            return (graph_contract.private_structure(test, {"pkg"}, {"pkg.Target", "pkg.Target.public"}, classes={"pkg.Target"},
                                                     bound=bound, members=members), members)

        both = {"pkg.Target._anchor": "derived", "pkg.Target._hook": "derived"}
        # The module is one of the project's however the file binds it: from the package, by its full name,
        # under an alias, through the package that holds it, and where the name stands for the class itself.
        for how, model in {
                "from . import base": "from . import base\n" + target % "base.Base",
                "from pkg import base": "from pkg import base\n" + target % "base.Base",
                "import pkg.base": "import pkg.base\n" + target % "pkg.base.Base",
                "import pkg.base as b": "import pkg.base as b\n" + target % "b.Base",
                "from . import base as b": "from . import base as b\n" + target % "b.Base",
                "from pkg import base as b": "from pkg import base as b\n" + target % "b.Base",
                "import pkg": "import pkg\n" + target % "pkg.base.Base",
                "a name for the dotted one": "from . import base\nParent = base.Base\n" + target % "Parent",
                "an import with a fallback": ("try:\n    from . import base as impl\nexcept ImportError:\n    impl = None\n"
                                              + target % "impl.Base"),
                "the plain name, as before": "from .base import Base\n" + target % "Base"}.items():
            with self.subTest(how=how):
                self.assertEqual(found({"pkg/model.py": model})[0], both)
        # A base two levels up, each named through its module; and a module that lies two packages down.
        middle = {"pkg/model.py": "from . import mid\n" + target % "mid.Middle",
                  "pkg/mid.py": "import pkg.base as below\n\n\nclass Middle(below.Base):\n    _between = 1\n"}
        result, members = found(middle)
        self.assertEqual((result, members("pkg.Target")), (both, {"_anchor", "public", "_between", "_hook"}))
        deep = {"pkg/model.py": "from . import parts\n" + target % "parts.inner.core.Core", "pkg/parts/__init__.py": "",
                "pkg/parts/inner/__init__.py": "", "pkg/parts/inner/core.py": "from ...base import Base\n\n\nclass Core(Base):\n    pass\n"}
        self.assertEqual(found(deep)[0], both)
        # A module that a package passes on under another name is the module it names.
        passed = {"pkg/model.py": "from . import shapes\n" + target % "shapes.kinds.Base", "pkg/shapes.py": "from . import base as kinds\n"}
        self.assertEqual(found(passed)[0], both)
        # A package without a file of its own holds its modules all the same.
        every = {"_anchor", "public", "_hook"}
        for how, model in {"import space.base": "import space.base\n" + target % "space.base.Base",
                           "import space.base as b": "import space.base as b\n" + target % "b.Base",
                           "from space import base": "from space import base\n" + target % "base.Base",
                           "from . import base": "from . import base\n" + target % "base.Base"}.items():
            with self.subTest(how=how):
                self.assertEqual(read({"space/base.py": base, "space/model.py": model, "space/use.py": "import space.model\n"})[1](
                    "space.model.Target"), every)
        inside = {"pkg/__init__.py": "", "pkg/part/base.py": base, "pkg/use.py": "import pkg.part.base\n",
                  "pkg/model.py": "from . import part\n" + target % "part.base.Base"}
        self.assertEqual(read(inside)[1]("pkg.model.Target"), every)
        # A base from outside the project, or one this reading cannot place, adds nothing, as before: what
        # the test reads off its subclass is then no name of the project for certain.
        only = {"pkg.Target._anchor": "derived"}
        for how, model in {
                "a module outside the project": "import collections\n" + target % "collections.OrderedDict",
                "a module outside that is called like one inside": "import base\n" + target % "base.Base",
                "from a package outside": "from other import base\n" + target % "base.Base",
                "a name nothing binds": target % "base.Base",
                "a class inside a class": "class Outer:\n    class Base:\n        _hook = 1\n\n\n" + target % "Outer.Base",
                "a call": "from . import base\n" + target % "base.make()",
                "a class the module does not have": "from . import base\n" + target % "base.Missing"}.items():
            with self.subTest(how=how):
                self.assertEqual(found({"pkg/model.py": model})[0], only)
        # A package's module stands under its name in the package only where the __init__.py binds that name to nothing else.
        rebound = {"pkg/__init__.py": "from .model import Target\nbase = None\n__all__ = ['Target']\n",
                   "pkg/model.py": "import pkg\n" + target % "pkg.base.Base"}
        self.assertEqual(found(rebound)[0], only)
        # Modules that name each other's classes as bases without end are read once.
        loop = {"pkg/model.py": "from . import other\n" + target % "other.Other",
                "pkg/other.py": "from . import model\n\n\nclass Other(model.Target):\n    _other = 1\n"}
        self.assertEqual(found(loop)[1]("pkg.Target"), {"_anchor", "public", "_other"})

    def test_a_base_written_with_its_type_parameters_is_the_class_it_names(self):
        # The second review, on bidict itself: every class there is written with its type parameters
        # (``class bidict(MutableBidict[KT, VT])``), and _set_reversed is defined two classes up. A base was
        # followed only as a plain name, so bidict was not seen to bind it and a test's own subclass that calls
        # it was recovered again; bidict's own test, ``class Computed(bidict[t.Any, t.Any])``, was never read.
        import ast
        files = {
            "bidict/__init__.py": "from ._base import BidictBase\nfrom ._bidict import MutableBidict, bidict\n",
            "bidict/_base.py": ("import typing as t\n\nKT = t.TypeVar('KT')\nVT = t.TypeVar('VT')\n\n\n"
                                "class BidictBase(t.Mapping[KT, VT]):\n    @classmethod\n    def _set_reversed(cls):\n        cls.rev = True\n"),
            "bidict/_bidict.py": ("import typing as t\n\nfrom . import _base\nfrom ._base import KT, VT, BidictBase\n\n\n"
                                  "class MutableBidict(BidictBase[KT, VT], t.MutableMapping[KT, VT]):\n    pass\n\n\n"
                                  "class bidict(MutableBidict[KT, VT]):\n    pass\n\n\n"
                                  "class Through(_base.BidictBase[KT, VT]):\n    pass\n"),
            "stars/__init__.py": "from .reader import *\n",
            "stars/reader.py": "class Reader:\n    _hook = 1\n\n\nclass _Hidden:\n    _hook = 1\n",
        }
        with tempfile.TemporaryDirectory() as root:
            for name, text in files.items():
                (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(root) / name).write_text(text)
            sources = {}
            bound = graph_contract.module_names(root, set(files), sources=sources)
        members = graph_contract.class_members(sources)
        for name in ("bidict.bidict", "bidict.MutableBidict", "bidict._bidict.Through", "bidict.BidictBase"):
            with self.subTest(name=name):
                self.assertIn("_set_reversed", members(name))
        # A class that a package passes on with a star import is the class of the module it names; a private
        # name is not passed on.
        self.assertEqual((members("stars.Reader"), members("stars._Hidden")), ({"_hook"}, None))

        def found(test):
            return graph_contract.private_structure(ast.parse(test), {"bidict"}, {"bidict.bidict"}, classes={"bidict.bidict"},
                                                    bound=bound, members=members)

        read = {"bidict.bidict._set_reversed": "derived"}
        own = ("import typing as t\nfrom bidict import bidict\n\n\ndef test_set_reversed_is_idempotent():\n"
               "    class Computed(bidict[t.Any, t.Any]):\n        pass\n\n    Computed._set_reversed()\n")
        self.assertEqual(found(own), read)  # bidict's own test, as it stands in tests/test_bidict.py
        for test in ("from bidict import bidict\n\n\nclass Computed(bidict):\n    pass\n\n\nComputed._set_reversed()\n",
                     "import bidict as b\nimport typing as t\n\n\nclass Computed(b.bidict[str, int]):\n    pass\n\n\n"
                     "class Further(Computed[str, int]):\n    pass\n\n\nFurther()._set_reversed\nmade = Further()\nmade._set_reversed()\n"):
            with self.subTest(test=test):
                self.assertEqual(set(found(test)), set(read))
        # A base from elsewhere beside it still leaves the class unread, with its parameters or without.
        mixed = "import typing as t\nfrom bidict import bidict\n\n\nclass Computed(bidict[str, int], t.Generic[t.Any]):\n    pass\n\n\nComputed._set_reversed()\n"
        self.assertEqual(found(mixed), {})

    def test_a_name_the_test_file_binds_once_to_a_class_of_the_project_stands_for_it(self):
        # A verifier: ``Alias = Base`` in the test file and then ``class Local(Alias)``, which calls Base._hidden.
        # The file's names for the project were taken from its imports alone, so Local derived from nothing
        # that was known and the test was recovered as one of the public interface.
        import ast
        members = {"box.Base": {"_hidden", "public"}}.get

        def found(text):
            return graph_contract.private_structure(ast.parse(text), {"box"}, {"box.Base", "box.Base.public"}, classes={"box.Base"},
                                                    bound={"box": {"Base"}}, members=members)

        derived = {"box.Base._hidden": "derived"}
        for text in ("from box import Base\nAlias = Base\n\n\nclass Local(Alias):\n    pass\n\n\nLocal._hidden()\n",
                     "import box\nKind = box.Base\nOther = Kind\n\n\nclass Local(Other):\n    pass\n\n\nLocal._hidden()\n",
                     "from box import Base\nAlias = Base\n\n\ndef test_it():\n    class Local(Alias):\n        pass\n\n    Local._hidden()\n"):
            with self.subTest(text=text):
                self.assertEqual(found(text), derived)
        # The name itself reads like the one it stands for.
        direct = found("from box import Base\n\nBase._hidden()\n")
        self.assertEqual((set(direct), found("from box import Base\nAlias = Base\n\nAlias._hidden()\n")), ({"box.Base._hidden"}, direct))
        # Only a class: a name for anything else of the project stays a value that a string may be made of.
        named = ("import importlib\nimport box\nbase = box.__name__\n\n\ndef test_it():\n"
                 "    importlib.import_module(f'{base}._base')\n")
        self.assertEqual(graph_contract.private_structure(ast.parse(named), {"box"}, {"box.Base"}, classes={"box.Base"},
                                                          bound={"box": {"Base"}, "box._base": {"Base"}}, members=members),
                         {"box._base": "spelled"})
        # Nothing more: a name bound twice, bound to something else, bound inside a function or under a
        # condition, or a function's own variable of that name is not followed.
        for text in ("from box import Base\nAlias = Base\nAlias = object\n\n\nclass Local(Alias):\n    pass\n\n\nLocal._hidden()\n",
                     "from box import Base\nAlias = make(Base)\n\n\nclass Local(Alias):\n    pass\n\n\nLocal._hidden()\n",
                     "from box import Base\n\n\ndef test_it():\n    Alias = Base\n    Alias._hidden()\n",
                     "from box import Base\nif Base:\n    Alias = Base\n\n\nclass Local(Alias):\n    pass\n\n\nLocal._hidden()\n",
                     "from box import Base\nAlias = Base\n\n\ndef test_it(Alias):\n    Alias._hidden()\n"):
            with self.subTest(text=text):
                self.assertEqual(found(text), {})

    def test_an_instance_is_known_by_the_variable_of_the_function_that_made_it(self):
        # more-itertools: two test methods each bound a variable of their own, both called ``it``, to an
        # instance of a different class (callback_iter, serialize). Instances were tracked by the variable's
        # name over the whole file, so ``it`` stood for no one class, and the private attributes the tests
        # read off both (_executor, _iterator, _lock) were not found: kept checks needed names the contract
        # did not state. Renaming the variable in one function changed what was found in the other.
        import ast
        external = {"pkg.First", "pkg.Second", "pkg.make"}

        def found(text):
            return graph_contract.private_structure(ast.parse(text), {"pkg"}, external, {"pkg.First", "pkg.Second"},
                                                    {"pkg": {"First", "Second", "make"}})

        methods = ("import pkg\n\n\nclass Tests:\n    def test_first(self):\n        it = pkg.First()\n"
                   "        assert it._executor is None\n\n    def test_second(self):\n        with pkg.Second() as it:\n"
                   "            it._iterator = iter(())\n            assert it._lock\n")
        both = {"pkg.First._executor": "instance", "pkg.Second._iterator": "instance", "pkg.Second._lock": "instance"}
        self.assertEqual(found(methods), both)
        renamed = methods.replace("as it:", "as second:").replace("it._iterator", "second._iterator").replace("it._lock", "second._lock")
        self.assertEqual((renamed.count("second"), found(renamed)), (4, both))
        # A function's variables are its own, and the module's are every function's that binds no variable of
        # that name: a function that does (a loop, a call of something else) reads its own, and a parameter is
        # read by what the whole file binds the name to, which here is no one class.
        shared = ("import pkg\nit = pkg.First()\n\n\ndef test_shared():\n    assert it._executor\n\n\n"
                  "def test_own():\n    it = pkg.Second()\n    assert it._lock\n\n\n"
                  "def test_fixture(it):\n    assert it._fixture\n\n\n"
                  "def test_loop():\n    for it in pkg.make():\n        assert it._loop\n\n\n"
                  "def test_returned():\n    it = pkg.make()\n    assert it._returned\n")
        self.assertEqual(found(shared), {"pkg.First._executor": "instance", "pkg.Second._lock": "instance"})
        # As Python scopes names: a function inside reads the variable of the function around it, a
        # comprehension's variable is the comprehension's, and a global statement binds the module's.
        nested = ("import pkg\n\n\ndef test_inside():\n    it = pkg.First()\n    def check():\n        return it._executor\n"
                  "    assert [it for it in range(3)] and (lambda: it._count)()\n\n\n"
                  "def setup():\n    global made\n    made = pkg.Second()\n\n\ndef test_global():\n    assert made._lock\n")
        self.assertEqual(found(nested), {"pkg.First._executor": "instance", "pkg.First._count": "instance",
                                         "pkg.Second._lock": "instance"})
        # Within one scope the rule is the one it was: a variable only ever bound to a call of one class.
        for label, text in {
                "two classes in one function": "import pkg\n\ndef test_a():\n    it = pkg.First()\n    it = pkg.Second()\n    it._lock\n",
                "two classes at the module's top": "import pkg\nit = pkg.First()\nit = pkg.Second()\n\ndef test_a():\n    it._lock\n",
                "a module's name that a function binds as a global": ("import pkg\nit = pkg.First()\n\ndef setup():\n    global it\n"
                                                                      "    it = pkg.Second()\n\ndef test_a():\n    it._lock\n"),
                "a class body's name in a method": ("import pkg\n\nclass Tests:\n    it = pkg.First()\n\n"
                                                    "    def test_a(self):\n        it._executor\n"),
                "a variable that := binds again in a comprehension": ("import pkg\n\ndef test_a():\n    it = pkg.First()\n"
                                                                      "    [it := item for item in range(3)]\n    it._executor\n"),
                "a variable of the function around, bound again": ("import pkg\n\ndef test_a():\n    it = pkg.First()\n"
                                                                   "    def again():\n        nonlocal it\n        it = pkg.Second()\n"
                                                                   "    it._executor\n")}.items():
            with self.subTest(label):
                self.assertEqual(found(text), {})
        # An expression may nest deeper than Python calls (a sum of thousands of terms): it is read all the same.
        # The tree is built here, since a parser of its own sets a bound to what it takes.
        tree = ast.parse("import pkg\n\ndef test_a():\n    it = pkg.First()\n    total = it._executor\n")
        total = tree.body[1].body[1]
        for _ in range(3000):
            total.value = ast.BinOp(left=total.value, op=ast.Add(), right=ast.Constant(value=1))
        self.assertEqual(graph_contract.private_structure(tree, {"pkg"}, external, {"pkg.First"}, {"pkg": {"First"}}),
                         {"pkg.First._executor": "instance"})

    def scoped(self, text):
        """What private_structure finds in ``text``, for a contract that lists pkg.First and pkg.Second as classes."""
        import ast
        return graph_contract.private_structure(ast.parse(text), {"pkg"}, {"pkg.First", "pkg.Second", "pkg.make"},
                                                {"pkg.First", "pkg.Second"}, {"pkg": {"First", "Second", "make"}})

    def test_a_nonlocal_name_is_the_variable_of_the_function_around_that_binds_it(self):
        # A nonlocal name was given to the nearest function around, also one that binds no variable of that
        # name: the function that does bind it never saw the second class, and took its variable for an
        # instance of the first (pkg.First._x was stated for a variable that inner() had bound to pkg.Second).
        skipped = ("import pkg\n\n\ndef test_a():\n    it = pkg.First()\n    def mid():\n        def inner():\n"
                   "            nonlocal it\n            it = pkg.Second()\n            return it._z\n        inner()\n"
                   "        return it._y\n    mid()\n    it._x\n")
        self.assertEqual(self.scoped(skipped), {})
        # Bound to the one class again, the variable stays an instance of it, wherever it is read.
        self.assertEqual(self.scoped(skipped.replace("pkg.Second()", "pkg.First()")),
                         {"pkg.First._x": "instance", "pkg.First._y": "instance", "pkg.First._z": "instance"})
        # The nearest function that binds the name is the one: a variable further out is not touched.
        nearest = ("import pkg\n\n\ndef test_a():\n    it = pkg.First()\n    def mid():\n        it = pkg.Second()\n"
                   "        def inner():\n            nonlocal it\n            it = pkg.Second()\n        return it._y\n    it._x\n")
        self.assertEqual(self.scoped(nearest), {"pkg.First._x": "instance", "pkg.Second._y": "instance"})
        # No function around binds the name, which Python refuses to compile: nothing is taken for an instance.
        unbound = ("import pkg\nit = pkg.First()\n\n\ndef test_a():\n    def inner():\n        nonlocal it\n"
                   "        it = pkg.Second()\n    it._x\n")
        self.assertEqual(self.scoped(unbound), {})

    def test_a_global_or_nonlocal_statement_in_a_class_body_hands_the_name_on_as_one_in_a_function_does(self):
        # A class body's global and nonlocal statements were not read: the name it assigned was taken for the
        # class's own, so the module's variable that the statement binds was not known as an instance
        # (pkg.First._x was found before the variables were scoped, and then no longer).
        declared = ("import pkg\n\n\nclass Tests:\n    global it\n    it = pkg.First()\n    it._z\n\n"
                    "    def test_method(self):\n        it._y\n\n\ndef test_a():\n    it._x\n")
        found = {"pkg.First._x": "instance", "pkg.First._y": "instance", "pkg.First._z": "instance"}
        self.assertEqual(self.scoped(declared), found)
        # The module's variable is judged by all that binds it: here to two classes, so to none for certain.
        self.assertEqual(self.scoped(declared + "\n\nit = pkg.Second()\n"), {})
        # Without the statement the name is the class's own, which only the class body's statements see.
        self.assertEqual(self.scoped(declared.replace("    global it\n", "")), {"pkg.First._z": "instance"})
        # A nonlocal statement in a class body binds the variable of the function around the class.
        inside = ("import pkg\n\n\ndef test_a():\n    made = pkg.Second()\n    class Inner:\n        nonlocal made\n"
                  "        made = pkg.First()\n    made._w\n")
        self.assertEqual((self.scoped(inside), self.scoped(inside.replace("pkg.First()", "pkg.Second()"))),
                         ({}, {"pkg.Second._w": "instance"}))

    def test_a_parameter_is_read_by_what_the_whole_file_binds_its_name_to(self):
        # pytest's idiom: a fixture binds a variable of its own name and returns it, and a test takes the fixture
        # as a parameter. Read by its own scope a parameter is of no known class, so the attribute a kept check
        # read off it (pkg.First._x) was stated no longer, and the same where the file's only binding of the
        # name stood at the module's top.
        fixture = ("import pkg, pytest\n\n\n@pytest.fixture\ndef obj():\n    obj = pkg.First()\n    return obj\n\n\n"
                   "def test_a(obj):\n    obj._x\n")
        self.assertEqual(self.scoped(fixture), {"pkg.First._x": "instance"})
        module = ("import pkg\nit = pkg.First()\n\n\ndef test_a(it):\n    it._x\n\n\ndef test_b(*, it):\n    def inner():\n"
                  "        return it._y\n\n\ndef test_c(*it, **kept):\n    it._w\n\n\ncheck = lambda it: it._z\n")
        self.assertEqual(self.scoped(module), dict.fromkeys(
            ["pkg.First._x", "pkg.First._y", "pkg.First._w", "pkg.First._z"], "instance"))
        # The whole file has to agree: a name bound to two classes anywhere is no parameter's class, while the
        # functions that bind it themselves are still read each by its own.
        self.assertEqual(self.scoped(fixture + "\n\ndef test_b():\n    obj = pkg.Second()\n    obj._y\n"),
                         {"pkg.Second._y": "instance"})
        # A parameter that its function binds again is that function's variable like any other.
        self.assertEqual(self.scoped("import pkg\nit = pkg.First()\n\n\ndef test_a(it):\n    it = pkg.Second()\n    it._x\n"),
                         {"pkg.Second._x": "instance"})
        # A nonlocal name may be a parameter of the function around.
        self.assertEqual(self.scoped("import pkg\n\n\ndef test_a(it):\n    def inner():\n        nonlocal it\n"
                                     "        it = pkg.First()\n    it._x\n"), {"pkg.First._x": "instance"})

    def test_conversion_and_the_freeze_audit_find_what_each_test_reads_off_an_instance_of_its_own(self):
        # more-itertools: the conversion stated none of the instance attributes that two tests of one file
        # read off objects they both called ``it``, and the freeze audit saw none either.
        from nanolize.leaf_assignment import static_evidence
        files = {**PACKAGE,
                 "pkg/__init__.py": ('from .core import read, Reader, Writer\nfrom ._util import clamp as limit\n\n'
                                     '__all__ = ["read", "Reader", "Writer", "limit"]\n'),
                 "pkg/core.py": PACKAGE["pkg/core.py"] + "\n\nclass Writer:\n    def __init__(self, target):\n        self._target = target\n",
                 "tests/test_locals.py": ("import pkg\n\n\ndef test_reader():\n    it = pkg.Reader('x')\n    assert it._hidden() is None\n\n\n"
                                          "def test_writer():\n    it = pkg.Writer('y')\n    assert it._target == 'y'\n")}
        root = repository(self.base / "locals", files)
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"].append({"name": "locals", "argv": ["python", "-m", "pytest", "tests/test_locals.py"],
                                   "capabilities": ["core"]})
        stated = ["pkg.Reader._hidden", "pkg.Writer._target"]
        result, report = graph_contract.convert(root, manifest)
        with self.subTest("conversion"):
            self.assertEqual(report["checks_kept_with_names_stated"], {"locals": stated})
            attribute = " (an attribute of its instances: a kept check of the original reads or replaces it)"
            self.assertLessEqual({"Public name " + name + attribute for name in stated},
                                 set(self.node("core", result)["interface"]))

        def audit(manifest):
            plan = capabilities.plan_capabilities(root, manifest, excluded=[])
            checks = {check["name"]: check for check in plan["manifest"]["checks"]}
            found = static_evidence(root, plan, checks, {"provenance_ref": None}, {"core", "util", "report"})[0]["locals"]
            return found["mapping_warnings"], found.get("structure_symbols")

        # The audit takes a stated name as no private structure; without the entries (a manifest converted
        # before, or one whose owner declared the contract) it reads both names off the same file.
        with self.subTest("the freeze audit"):
            bare = copy.deepcopy(result)
            self.node("core", bare)["interface"] = [entry for entry in self.node("core", bare)["interface"]
                                                    if "kept check" not in entry]
            self.assertEqual((audit(result), audit(bare)), (([], None), (["inferred_structure_coupling"], stated)))

    def test_a_name_stated_for_a_kept_check_changes_no_capability_and_keeps_to_the_manifests_bounds(self):
        files = {**PACKAGE,
                 "pkg/store.py": "_backend = {}\n\n\ndef put(key, value):\n    _backend[key] = value\n",
                 "pkg/core.py": PACKAGE["pkg/core.py"] + "\nfrom . import store\n_one = _two = _three = None\n",
                 "tests/test_store.py": ("from unittest import mock\nfrom pkg import read\n\n\ndef test_it():\n"
                                         "    with mock.patch('pkg.store._backend', {}):\n        assert read({}, 'a', 1) == 1\n"),
                 "tests/test_many.py": ("from unittest import mock\nfrom pkg import read\n\n\ndef test_it():\n"
                                        "    for name in ('pkg.core._one', 'pkg.core._two', 'pkg.core._three'):\n"
                                        "        mock.patch(name)\n    assert read({}, 'a', 1) == 1\n")}
        root = repository(self.base / "stated", files)
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"].append({"id": "store", "label": "Store", "parent": "app", "description": "Keeps values.",
                                         "paths": ["pkg/store.py"]})
        self.node("core", manifest)["depends_on"] = ["store"]
        plain, _ = graph_contract.convert(root, manifest)
        manifest["checks"] += [{"name": "store", "argv": ["python", "-m", "pytest", "tests/test_store.py"], "capabilities": ["core"]},
                               {"name": "many", "argv": ["python", "-m", "pytest", "tests/test_many.py"], "capabilities": ["report"]}]
        result, report = graph_contract.convert(root, manifest)
        # An internal capability stays internal: the name of its module goes to the capability of the check
        # that needs it (it would otherwise need tests of its own, through the one private name it lists).
        self.assertEqual((self.node("store", plain)["surface"], self.node("store", result)["surface"],
                          self.node("store", result)["interface"]), ("internal", "internal", []))
        self.assertIn("Public name pkg.store._backend (a kept check of the original reads or replaces it under this name)",
                      self.node("core", result)["interface"])
        self.assertEqual(report["checks_kept_with_names_stated"],
                         {"store": ["pkg.store._backend"], "many": ["pkg.core._one", "pkg.core._three", "pkg.core._two"]})
        planned = [capabilities.plan_capabilities(root, converted, excluded=[]) for converted in (result, plain)]
        self.assertEqual(graph_contract.internal(planned[0]["manifest"]), graph_contract.internal(planned[1]["manifest"]))
        # Stated names count against the manifest's bounds like proposed ones; what does not fit is reported.
        entries = report["interface_entries"]
        with patch.object(graph_contract, "MAX_TOTAL_ENTRIES", entries - 2):
            _, bounded = graph_contract.convert(root, manifest)
        self.assertEqual((bounded["interface_entries"], bounded["checks_kept_with_names_stated"],
                          bounded["checks_kept_with_names_not_stated"]),
                         (entries - 2, {"store": ["pkg.store._backend"], "many": ["pkg.core._one"]},
                          {"many": ["pkg.core._three", "pkg.core._two"]}))

    def test_a_directory_a_check_only_names_as_input_does_not_couple_it_to_what_other_tests_use(self):
        # tqdm: every original check declared inputs ["tests"]. The freeze audit read the whole directory as
        # each check's own test code, so the private names of test files that conversion had left out were
        # held against all fifteen kept checks: no leaf had a valid test, and all of them went to test design.
        from nanolize.leaf_assignment import static_evidence
        extra = {"tests/helpers.py": "from pkg._util import clamp\n",
                 "tests/test_through.py": "from tests.helpers import clamp\nfrom pkg import read\n\n\n"
                                          "def test_through():\n    assert clamp(read({'a': 99}, 'a')) == 10\n",
                 "tests/run_all.py": "import unittest\nunittest.main(module=None, argv=['run', 'discover', '-s', 'tests'])\n",
                 "tests/nested/__init__.py": "import pkg.core\npkg.core._seen = []\n",
                 "tests/nested/test_inner.py": "from pkg import read\n\n\ndef test_inner():\n    assert read({}, 'a') is None\n"}
        root = repository(self.base / "inputs", {**PACKAGE, **extra})
        pytest = ["python", "-m", "pytest"]
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"] += [
            {"name": "through", "argv": [*pytest, "tests/test_through.py"], "capabilities": ["core"]},
            {"name": "all tests", "argv": [*pytest, "tests"], "capabilities": ["core"]},
            {"name": "own program", "argv": ["python", "tests/run_all.py"], "capabilities": ["core"]},
            {"name": "by configuration", "argv": [*pytest, "-q"], "capabilities": ["core"]},
            {"name": "all but one", "argv": [*pytest, "--ignore", "tests/test_core.py", "-p", "no:cacheprovider"],
             "capabilities": ["core"]},
            {"name": "one, deselecting another", "capabilities": ["core"],
             "argv": [*pytest, "tests/test_core.py", "--deselect", "tests/test_util.py::test_clamp",
                      "--deselect=tests/test_through.py::test_through", "--cov", "pkg"]},
            {"name": "declared nodes", "argv": pytest, "test_nodes": ["tests/test_core.py::test_read"], "capabilities": ["core"]},
            {"name": "in a package", "argv": [*pytest, "tests/nested/test_inner.py"], "capabilities": ["core"]}]
        for check in manifest["checks"]:
            check["inputs"] = ["tests"]

        def audit(manifest):
            plan = capabilities.plan_capabilities(root, manifest, excluded=[])
            checks = {check["name"]: check for check in plan["manifest"]["checks"]}
            info, _ = static_evidence(root, plan, checks, {"provenance_ref": None}, {"core", "util", "report"})
            return info, {name for name, item in info.items() if "structure_coupled_test" in item["mapping_warnings"]}

        # Kept on purpose (--keep-checks), each check is flagged for the files it runs, never for a neighbour's:
        # the file with the private import; the file that reaches it through a helper module. Where the command
        # does not say which files run, the check answers for all it declares: a directory, pytest left to its
        # configuration, pytest told only what to leave out, a program of its own (also one that lies among the
        # tests), nodes that are merely declared.
        kept, _ = graph_contract.convert(root, manifest, keep_checks=True)
        info, coupled = audit(kept)
        self.assertEqual(coupled, {"util tests", "through", "all tests", "own program", "by configuration",
                                   "all but one", "declared nodes"})
        self.assertIn("pkg._util.clamp", info["own program"]["structure_symbols"])
        # A file whose package __init__.py touches private state shares that file with its neighbours: the
        # conversion stated the name, so nothing is held against the check; without the entry it is a warning
        # that leaves the check a valid test (inherited_structure_coupling).
        self.assertIn("pkg.core._seen", graph_contract.names(kept))
        self.assertNotIn("structure_symbols", info["in a package"])
        bare = copy.deepcopy(kept)
        for node in bare["capabilities"]:
            node["interface"] = [entry for entry in node.get("interface", []) if "kept check" not in entry]
        self.assertEqual((audit(bare)[0]["in a package"]["mapping_warnings"], audit(bare)[0]["in a package"]["structure_symbols"]),
                         (["inherited_structure_coupling"], ["pkg.core._seen"]))
        # The value of an option is no file the check runs: these two run one file, whatever they name beside it.
        self.assertEqual((info["core tests"]["static_capabilities"], info["one, deselecting another"]["static_capabilities"],
                          info["report tests"]["static_capabilities"]), (["core"], ["core"], ["report"]))
        # Conversion leaves out the checks whose own files are coupled, and keeps the three that run clean files.
        # It also keeps the four of which it cannot tell what they run (what they test is not known there):
        # for those the audit stays the net, and holds everything they declare against them.
        result, report = graph_contract.convert(root, manifest)
        self.assertEqual(sorted(report["checks_left_out"]), ["all tests", "through", "util tests"])
        self.assertEqual(report["checks_kept_with_names_stated"]["in a package"], ["pkg.core._seen"])
        unknown = {"all but one", "by configuration", "declared nodes", "own program"}
        info, coupled = audit(result)
        self.assertEqual((set(info), coupled),
                         ({"core tests", "one, deselecting another", "report tests", "in a package"} | unknown, unknown))
        # A manifest that declares no contract is audited as it always was: by every file it names.
        self.assertEqual(audit(manifest)[1], {check["name"] for check in manifest["checks"]})

    def test_a_test_module_a_check_runs_by_name_is_read_as_its_test_file_though_its_name_makes_it_production_source(self):
        # bidict: "pytest microbenchmarks.py" names a file of tests that is production source by its name. The
        # freeze takes such a file as the original's test module (rewrite.run_test_modules), but conversion and
        # the freeze audit took the production source out of the files they read first: the check was listed
        # under checks_not_inspected, its provenance was unknown (no_referenced_files, check_role_mismatch), and
        # its certain use of a private name (BidictBase._write) was neither left out nor stated.
        from nanolize.leaf_assignment import static_evidence
        clean = ("import pytest\nfrom pkg import read\nfrom pkg.report import helper\n\n\n@pytest.fixture\ndef config():\n"
                 "    return {'a': helper()}\n\n\ndef test_read(benchmark, config):\n    assert benchmark(read, config, 'a') == 1\n")
        coupled = clean + "\n\ndef test_hidden(benchmark):\n    from pkg import Reader\n    assert benchmark(Reader._hidden, None) is None\n"
        root = repository(self.base / "named", {
            **PACKAGE, "microbenchmarks.py": coupled, "speed.py": clean, "bench/in_directory.py": coupled,
            # A file of tests that production source imports is part of the product, and a file without a test
            # case is no test module (pytest --doctest-modules pkg/core.py): neither is read as a test file.
            "pkg/selftest.py": coupled, "pkg/plugin.py": "from . import selftest\n"})
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        pytest = ["python", "-m", "pytest"]
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"].append({"id": "bench", "label": "Benchmarks", "parent": "app", "description": "Times reading.",
                                         "paths": ["microbenchmarks.py", "speed.py", "bench", "pkg/selftest.py", "pkg/plugin.py"]})
        manifest["checks"] += [
            {"name": "benchmarks", "argv": [*pytest, "./microbenchmarks.py", "--benchmark-disable"],
             "capabilities": ["core", "report"], "inputs": ["microbenchmarks.py"]},
            {"name": "speed", "argv": [*pytest, "speed.py::test_read"], "capabilities": ["core", "report"]},
            {"name": "a directory", "argv": [*pytest, "bench"], "capabilities": ["core"]},
            {"name": "an option's value", "argv": [*pytest, "--deselect", "microbenchmarks.py"], "capabilities": ["core"]},
            {"name": "not pytest", "argv": ["python", "microbenchmarks.py"], "capabilities": ["core"]},
            {"name": "imported by production", "argv": [*pytest, "pkg/selftest.py"], "capabilities": ["core"]},
            {"name": "doctests", "argv": [*pytest, "--doctest-modules", "pkg/core.py"], "capabilities": ["core"]}]
        unread = ["a directory", "an option's value", "doctests", "imported by production", "not pytest"]
        with self.subTest("conversion"):
            result, report = graph_contract.convert(root, manifest)
            # The file the command names is read: a certain use of a private name leaves the check out, as it
            # does for a file under tests/. Where the command names no such file itself, nothing changes.
            self.assertEqual((report["checks_left_out"], report["checks_not_inspected"]),
                             ({"util tests": ["pkg._util.clamp"], "benchmarks": ["pkg.Reader._hidden"]}, unread))
            # What such a file uses is what a user of the project uses: helper is no export of pkg.report, and
            # no file under tests/ uses it. The check that uses it is kept, with the name in the contract.
            self.assertIn("Public callable pkg.report.helper()", self.node("report", result)["interface"])
            self.assertIn("speed", [check["name"] for check in result["checks"]])
            self.assertEqual(self.node("bench", result)["surface"], "internal")  # the file states no contract of its own

        def audit(manifest):
            plan = capabilities.plan_capabilities(root, manifest, excluded=[])
            checks = {check["name"]: check for check in plan["manifest"]["checks"]}
            self.assertIn("microbenchmarks.py", plan["inventory"])  # production source for the plan and the size, as before
            return static_evidence(root, plan, checks, {"provenance_ref": head}, {"core", "util", "report", "bench"})[0]

        # The freeze audit reads the same file: the original's own, byte for byte, and coupled for certain.
        kept, _ = graph_contract.convert(root, manifest, keep_checks=True)
        for label, audited in (("contract", audit(kept)), ("no contract", audit(manifest))):
            with self.subTest(label):
                self.assertEqual({name: item["provenance"] for name, item in audited.items() if name in ("benchmarks", "speed")},
                                 {"benchmarks": "original_verified", "speed": "original_verified"})
                self.assertEqual((audited["benchmarks"]["mapping_warnings"], audited["benchmarks"]["structure_symbols"],
                                  audited["benchmarks"]["static_capabilities"]),
                                 (["structure_coupled_test"], ["pkg.Reader._hidden"], ["core", "report"]))
                self.assertEqual((audited["speed"]["mapping_warnings"], "structure_symbols" in audited["speed"]), ([], False))
                # A check whose command names no such file itself answers for no production file, as before.
                self.assertEqual({audited[name].get("provenance_reasons", [None])[-1] for name in unread}, {"no_referenced_files"})

    def test_a_test_module_a_check_runs_by_name_stays_a_module_of_the_project_to_every_other_check(self):
        # A module that one check runs by name was taken for a file of the tests by every check of the manifest.
        # A check of another file that used its private names was then kept, though the freeze keeps the module
        # as the original's only for a kept check that freezes it: with the check that names it left out, the
        # author rewrites the module, and the audit of the converted manifest flagged the check conversion had
        # kept. And a check whose test only imported a public name of such a module was held to what the module
        # itself uses, and left out with it.
        from nanolize.leaf_assignment import static_evidence
        root = repository(self.base / "module", {
            **PACKAGE, "pkg/strict.py": "__all__ = ['a']\n\n\ndef a():\n    return 1\n\n\ndef b():\n    return 2\n",
            "selfcheck.py": ("from pkg.strict import b\n\n\ndef _internal():\n    return b()\n\n\n"
                             "def test_b():\n    assert _internal() == 2\n"),
            "tests/test_other.py": "import selfcheck\n\n\ndef test_other():\n    assert selfcheck._internal() == 2\n",
            "speed.py": ("from pkg import Reader\n\n\ndef shared():\n    return 1\n\n\n"
                         "def test_hidden():\n    assert Reader._hidden and shared()\n"),
            "tests/test_shared.py": "from speed import shared\n\n\ndef test_shared():\n    assert shared() == 1\n"})
        pytest = ["python", "-m", "pytest"]
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"].append({"id": "bench", "label": "Self checks", "parent": "app", "description": "Checks itself.",
                                         "paths": ["selfcheck.py", "speed.py", "pkg/strict.py"]})
        manifest["checks"] += [{"name": name, "argv": [*pytest, path], "capabilities": ["bench"]} for name, path in (
            ("selfcheck", "selfcheck.py"), ("other", "tests/test_other.py"), ("speed", "speed.py"), ("shared", "tests/test_shared.py"))]
        with self.subTest("conversion"):
            result, report = graph_contract.convert(root, manifest)
            # Each module is read for the check that names it. To the others it is a module of the project: a
            # private name of it is one, a public name a test uses is in the contract, and what the module
            # itself uses is not theirs.
            self.assertEqual(report["checks_left_out"], {
                "util tests": ["pkg._util.clamp"], "selfcheck": ["pkg.strict.b"], "speed": ["pkg.Reader._hidden"],
                "other": ["selfcheck", "selfcheck._internal"]})
            self.assertIn("shared", [check["name"] for check in result["checks"]])
            self.assertIn("Public callable speed.shared()", self.node("bench", result)["interface"])
        with self.subTest("the freeze audit"):
            kept, _ = graph_contract.convert(root, manifest, keep_checks=True)
            plan = capabilities.plan_capabilities(root, kept, excluded=[])
            checks = {check["name"]: check for check in plan["manifest"]["checks"]}
            info, _ = static_evidence(root, plan, checks, {"provenance_ref": None}, {"core", "util", "report", "bench"})
            # The audit flags the checks conversion leaves out for private structure, and no other.
            self.assertEqual({name: item.get("structure_symbols") for name, item in info.items()
                              if "structure_coupled_test" in item["mapping_warnings"]},
                             {"util tests": ["pkg._util.clamp"], "speed": ["pkg.Reader._hidden"],
                              "other": ["selfcheck._internal"]})
            self.assertEqual([name for name in ("selfcheck", "shared") if "structure_symbols" in info[name]], [])

    def test_packaging_that_is_not_utf8_does_not_stop_the_conversion_and_its_entry_points_still_count(self):
        # A setup.cfg with a Latin-1 author made the conversion raise UnicodeDecodeError as soon as a check
        # named a production file of tests: whether packaging names the file as an entry point is read there.
        root = repository(self.base / "latin", {
            **PACKAGE, "selfcheck.py": "from pkg import read\n\n\ndef test_read():\n    assert read({'a': 1}, 'a') == 1\n"})
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"].append({"id": "bench", "label": "Self check", "parent": "app", "description": "Checks itself.",
                                         "paths": ["selfcheck.py"]})
        manifest["checks"].append({"name": "selfcheck", "argv": ["python", "-m", "pytest", "selfcheck.py"], "capabilities": ["core"]})
        author = b"[metadata]\nauthor = Jos\xe9\n"
        (root / "setup.cfg").write_bytes(author)
        self.assertEqual((rewrite._entry_points(root), graph_contract.convert(root, manifest)[1]["checks_not_inspected"]), (set(), []))
        # What such a file says is read as far as it goes: a module it names as an entry point is part of the
        # product, never a test module a check runs by name.
        (root / "setup.cfg").write_bytes(author + b"[options.entry_points]\nconsole_scripts =\n    check = selfcheck:main\n")
        self.assertEqual((rewrite._entry_points(root), graph_contract.convert(root, manifest)[1]["checks_not_inspected"]),
                         ({"selfcheck"}, ["selfcheck"]))
        (root / "setup.cfg").unlink()
        (root / "pyproject.toml").write_bytes(b"[project]\nname = 'x'\nversion = '1'\nauthors = [{name = 'Jos\xe9'}]\n"
                                              b"[project.scripts]\ncheck = 'selfcheck:main'\n")
        self.assertEqual(rewrite._entry_points(root), {"selfcheck"})
        # A file that is no text at all names nothing.
        (root / "pyproject.toml").write_bytes(b"\xff\xfe[\x00p\x00")
        (root / "setup.cfg").write_bytes(b"\xff\xfe[\x00m\x00")
        self.assertEqual(rewrite._entry_points(root), set())

    def test_no_public_name_of_a_large_module_is_dropped_from_the_contract(self):
        # more-itertools: one module exported 371 names and the proposal cut it at 300 ("truncated": {"extended": 71}),
        # which left 71 public names out of the author's contract.
        names = ["name_%03d" % index for index in range(371)]
        root = repository(self.base / "large", {
            "big/__init__.py": "".join("def %s(value):\n    return value\n\n\n" % name for name in names)
                               + "__all__ = " + repr(names) + "\n",
            "tests/test_big.py": "import big\n\n\ndef test_first():\n    assert big.name_000(1) == 1\n"})
        manifest = {"schema_version": 1, "name": "Big", "goal": "Many names.", "capabilities": [
            {"id": "extended", "label": "Extended", "required": True, "description": "Many callables.", "paths": ["big"]}],
            "checks": [{"name": "big tests", "argv": ["python", "-m", "pytest", "tests/test_big.py"],
                        "capabilities": ["extended"]}]}
        result, report = graph_contract.convert(root, manifest)
        self.assertEqual((report["truncated"], report["interface_entries"]), ({}, 371))
        self.assertEqual(len(graph_contract.names(result)), 371)
        # The manifest plans, its knowledge holds one interface record an entry, and the author's contract lists them all.
        plan = capabilities.plan_capabilities(root, result, excluded=[])
        self.assertEqual(len(rewrite.contract(plan)["capabilities"][0]["interface"]), 371)
        self.assertEqual(sum(item["kind"] == "interface" for item in knowledge.compile_knowledge(plan)["contracts"]), 371)
        # What a bound still cuts is reported, never dropped in silence, and a longer list is refused by name.
        with patch.object(graph_contract, "MAX_ENTRIES", 300):
            self.assertEqual(graph_contract.convert(root, manifest)[1]["truncated"], {"extended": 71})
            with self.assertRaisesRegex(ValueError, "at most 300 nonempty entries"):
                graph_contract.node_fields(result["capabilities"][0])

    def test_a_project_that_exports_more_than_a_manifest_holds_is_still_converted(self):
        # With 3,000 entries a capability, the entries of a manifest together could pass what its knowledge
        # holds (10,000 records), and the conversion stopped with "Invalid bounded contracts" and no manifest.
        files, nodes, checks = {}, [], []
        for module in range(12):
            names = ["name_%d_%04d" % (module, index) for index in range(900 if module else 40)]
            files["big%d/__init__.py" % module] = ("".join("def %s(value):\n    return value\n\n\n" % name for name in names)
                                                   + "__all__ = " + repr(names) + "\n")
            files["tests/test_big%d.py" % module] = "import big%d\n\n\ndef test_first():\n    assert big%d.name_%d_0000(1) == 1\n" % (
                module, module, module)
            nodes.append({"id": "cap%d" % module, "label": "Cap %d" % module, "required": True,
                          "description": "Many callables %d." % module, "paths": ["big%d" % module]})
            checks.append({"name": "big%d tests" % module, "argv": ["python", "-m", "pytest", "tests/test_big%d.py" % module],
                           "capabilities": ["cap%d" % module]})
        root = repository(self.base / "many", files)
        manifest = {"schema_version": 1, "name": "Big", "goal": "Many names.", "capabilities": nodes, "checks": checks}
        result, report = graph_contract.convert(root, manifest)
        # The largest capabilities give way first, each to the same number; a small one keeps all it has;
        # and the report says what was cut.
        sizes = {node["id"]: len(node["interface"]) for node in result["capabilities"]}
        self.assertEqual((sizes["cap0"], set(sizes.values()) - {40}), (40, {723}))
        self.assertEqual(report["truncated"], {"cap%d" % module: 177 for module in range(1, 12)})
        self.assertLessEqual(report["interface_entries"], graph_contract.MAX_TOTAL_ENTRIES)
        self.assertLess(graph_contract.MAX_TOTAL_ENTRIES, knowledge.MAX_CONTRACTS)
        # The manifest plans, and its knowledge is written.
        plan = capabilities.plan_capabilities(root, result, excluded=[])
        rewrite.make_workspace(self.base / "many-authoring", plan)
        # One capability's entries together are bounded too, by name: a list that long would plan and
        # then fail to seal ("Knowledge exceeds the size limit").
        long = [("Public name big0.name_%04d documented as %s" % (index, "word " * 380)).strip() for index in range(600)]
        with self.assertRaisesRegex(ValueError, "holds at most 1000000 characters in all: cap0"):
            graph_contract.node_fields({"id": "cap0", "interface": long})
        self.assertEqual(graph_contract._within_bounds({"cap0": long})["cap0"], 1000000 // len(long[0]))
        # A capability at that bound plans and its workspace is written.
        small = repository(self.base / "long", {name: text for name, text in files.items() if "big0" in name})
        fits = dict(manifest, capabilities=[dict(nodes[0], surface="external", interface=long[:1000000 // len(long[0])])],
                    checks=checks[:1])
        rewrite.make_workspace(self.base / "long-authoring", capabilities.plan_capabilities(small, fits, excluded=[]))

    def test_a_check_written_into_the_manifest_is_read_and_what_it_uses_is_in_the_contract(self):
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"] += [
            # Its code stands in its own command: helper is no export of pkg.report and no test file uses it.
            {"name": "report behavior", "capabilities": ["report"], "compare": "output", "argv": [
                "python", "-c", "from pkg.report import helper\nimport pkg\nprint(helper(), pkg.read({}, 'a', 1), pkg.__path__)"]},
            # A name the project only has when it runs: no reading finds it, and the check's capability states it.
            {"name": "made at run time", "capabilities": ["core"], "argv": [
                "python", "-c", "from pkg.plugins.fast import speed\nassert speed"]},
            {"name": "private behavior", "capabilities": ["util"], "argv": [
                "python", "-c", "from pkg._util import clamp\nassert clamp(99) == 10"]},
            {"name": "outside the repository", "capabilities": ["core"], "argv": ["python", "/somewhere/else/check.py"]}]
        result, report = graph_contract.convert(self.root, manifest)
        self.assertIn("Public callable pkg.report.helper()", self.node("report", result)["interface"])
        self.assertIn("Public name pkg.plugins.fast.speed", self.node("core", result)["interface"])
        # A private name such a check uses is stated too, so the check stays, and with the name in the
        # contract the test file that uses it stays as well.
        self.assertIn("Public callable pkg._util.clamp(value, low=0, high=10)", self.node("util", result)["interface"])
        self.assertEqual((sorted(report["checks_left_out"]), report["checks_not_inspected"]),
                         ([], ["outside the repository"]))
        self.assertEqual([check["name"] for check in result["checks"]],
                         ["core tests", "util tests", "report tests", "report behavior", "made at run time",
                          "private behavior", "outside the repository"])
        self.plan(result)

    def test_a_check_its_owner_wrote_is_recorded_as_a_contract_not_as_a_test_of_the_original(self):
        # No role is the original's own test, which the leaf test validity proves by the test files a check
        # names. A program its owner wrote (code in the command, a script outside the repository) has none.
        manifest = copy.deepcopy(MANIFEST)
        owner = {"in the command": ["python", "-B", "-c", "import pkg\nassert pkg.read"],
                 "a script elsewhere": ["/usr/bin/python3.11", "-B", "-X", "dev", "/somewhere/else/check.py", "--case", "read"],
                 "on standard input": ["python", "-"]}
        # Not judged, since each may run the repository's own tests: no option of theirs is program text.
        tools = {"every test": ["python", "-m", "pytest", "-q"], "a module": ["python", "-m", "pkg.report", "rows"],
                 "configured": ["pytest", "-c", "/somewhere/pytest.ini", "--rootdir", "/somewhere"],
                 "an environment": ["tox", "-e", "py311"], "a shell": ["bash", "-c", "python -m pytest tests"],
                 "a build tool": ["make", "-e", "test"], "another language": ["node", "-e", "require('./pkg')"],
                 "a script of the repository": ["python", "tests/test_core.py"]}
        manifest["checks"] += [
            *({"name": name, "capabilities": ["core"], "argv": argv, **({"stdin": "import pkg\n"} if argv[-1] == "-" else {})}
              for name, argv in owner.items()),
            *({"name": name, "capabilities": ["core"], "argv": argv} for name, argv in tools.items()),
            {"name": "said to be original", "capabilities": ["core"], "role": "original",
             "argv": ["python", "-c", "import pkg\nassert pkg.Reader"]},
            {"name": "input for a module", "capabilities": ["report"], "stdin": "rows\n", "argv": ["python", "-m", "pkg.report"]},
            # Its own program, and a test file of the repository it is bound to: that file is what the validity compares.
            {"name": "with a test file", "capabilities": ["core"], "inputs": ["tests/test_core.py"],
             "argv": ["python", "-c", "import runpy\nrunpy.run_path('tests/test_core.py')"]},
            {"name": "a contract already", "capabilities": ["core"], "role": "contract",
             "argv": ["python", "-c", "import pkg\nassert pkg.limit"]},
            # A selection that leaves one of its capabilities out needs it adapted, and an adaptation names an original.
            {"name": "of two capabilities", "capabilities": ["core", "report"],
             "argv": ["python", "-c", "import pkg\nassert pkg.read and pkg.report"]},
            # A check that another adapts stays the original that one names.
            {"name": "adapted from", "capabilities": ["core"], "argv": ["python", "-c", "import pkg\nassert pkg.read"]},
            {"name": "adapts it", "capabilities": ["core"], "role": "adapted", "adapts": "adapted from",
             "test_nodes": ["tests/test_core.py::test_read"], "argv": ["python", "-m", "pytest", "tests/test_core.py::test_read"]}]
        result, report = graph_contract.convert(self.root, manifest)
        self.assertEqual(report["checks_recorded_as_contracts"],
                         ["a script elsewhere", "in the command", "on standard input", "said to be original"])
        roles = {check["name"]: check.get("role") for check in result["checks"]}
        self.assertEqual({name: role for name, role in roles.items() if role},
                         {**dict.fromkeys(report["checks_recorded_as_contracts"], "contract"),
                          "a contract already": "contract", "adapts it": "adapted"})
        self.assertLessEqual({*tools, "input for a module", "with a test file", "of two capabilities", "adapted from",
                              "core tests", "report tests"}, set(roles))  # kept, as they were
        self.assertEqual(self.report["checks_recorded_as_contracts"], [])  # test files of the repository: originals
        self.plan(result)
        # What a build left in a directory the command names is no file of the repository.
        (self.root / "pkg" / "_fast.so").write_bytes(b"built")
        (self.root / ".git" / "info" / "exclude").write_text("*.so\n")
        manifest["checks"] = [{"name": "names a directory", "capabilities": ["core"],
                               "argv": ["python", "/somewhere/else/check.py", "pkg"]}]
        self.assertEqual(graph_contract.convert(self.root, manifest)[1]["checks_recorded_as_contracts"], ["names a directory"])

    def test_a_check_recorded_as_a_contract_is_a_valid_test_where_the_original_role_was_not_proven(self):
        from nanolize import capability_verification as scoped
        manifest = copy.deepcopy(MANIFEST)
        manifest["checks"] = [{"name": "reading", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c", "import pkg\nassert pkg.read({'a': 1}, 'a') == 1"]}]
        result, _ = graph_contract.convert(self.root, manifest)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        policy = validate_policy({"repetitions": 2, "budget_seconds": 120, "knockout_scope": "declared",
                                  "provenance_ref": head})

        def coverage(graph):
            found = scoped.capture_capability_baseline(self.root, self.plan(graph), allow_execution=True,
                                                       check_validation=policy, _require_readiness=False)["leaf_coverage"]
            return found["valid_tests"]["core"], found["why_missing"].get("core")

        self.assertEqual(coverage(result), (["reading"], None))
        declared = copy.deepcopy(result)
        declared["checks"][0]["role"] = "original"  # as the manifest stood before: a role nothing can prove
        self.assertEqual(coverage(declared), ([], ["role_not_proven"]))

    def tables(self, **files):
        """The fixture with data tables added to the report capability: ``files`` by name under pkg/."""
        for name, text in files.items():
            (self.root / "pkg" / (name + ".py")).write_text(text)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "tables"],
                       cwd=self.root, check=True)
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"][3]["paths"] += ["pkg/" + name + ".py" for name in files]
        return manifest

    TABLE = "NAMES = [\n" + "".join("    {'id': %d, 'name': 'category number %d'},\n" % (n, n) for n in range(300)) + "]\n"
    # A table with code after it, a third of the file: more than half data, far from all of it.
    MIXED = ("COLORS = [\n" + "".join("    {'id': %d, 'name': 'color number %d'},\n" % (n, n) for n in range(300)) + "]\n"
             + "".join("\n\ndef scaled_%d(value, factor=%d):\n    return value * factor + %d\n" % (n, n, n) for n in range(120)))

    def test_pure_data_tables_are_carried_and_a_table_with_code_is_only_offered(self):
        # detectron2: three category tables, 99% literal data each and 160,000 tokens together, had to be
        # named one by one with --carry, or an author wrote them from memory. A conversion carries such a
        # file itself. A file that is half code is only offered: carried, its code would be copied as it stands.
        self.assertEqual((tables_offered(self.report), self.report["carry_candidate_shares"], self.report["carried"]),
                         ([], {}, {"files": [], "tokens": 0, "share_percent": 0.0}))
        self.assertNotIn("carry", self.graph)  # nothing to carry: the manifest gets no list
        manifest = self.tables(names=self.TABLE, colors=self.MIXED)
        measured = self.plan(graph_contract.convert(self.root, manifest, carry=False)[0])["size_measurement"]
        result, report = graph_contract.convert(self.root, manifest)
        self.assertEqual(result["carry"], ["pkg/names.py"])
        carried = report["carried"]
        self.assertEqual([item["path"] for item in carried["files"]], ["pkg/names.py"])
        self.assertEqual(carried["files"][0]["tokens"], measured["inventory"]["pkg/names.py"]["tokens"])
        self.assertGreaterEqual(carried["files"][0]["data_percent"], 90)
        self.assertEqual((carried["tokens"], carried["share_percent"]),
                         (carried["files"][0]["tokens"], round(100 * carried["tokens"] / measured["total_tokens"], 1)))
        self.assertEqual((tables_offered(report), list(report["carry_candidate_shares"])),
                         (["pkg/colors.py"], ["pkg/colors.py"]))
        self.assertTrue(50 <= report["carry_candidate_shares"]["pkg/colors.py"] < 90, report["carry_candidate_shares"])
        self.assertTrue(any("--no-carry" in line for line in report["limitations"]))
        # The manifest is one a job plans: the file is left out of the measurement, as a file the owner named is.
        from nanolize.code_size import carried_files
        after = self.plan(result)["size_measurement"]
        self.assertEqual((carried_files(after), after["total_tokens"]),
                         (["pkg/names.py"], measured["total_tokens"] - carried["tokens"]))
        # The owner's own entries stand, and a file the owner already carries is neither added nor offered.
        result, report = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/report.py"]})
        self.assertEqual((result["carry"], [item["path"] for item in report["carried"]["files"]]),
                         (["pkg/names.py", "pkg/report.py"], ["pkg/names.py"]))
        result, report = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/names.py"]})
        self.assertEqual((result["carry"], report["carried"]["files"], tables_offered(report)),
                         (["pkg/names.py"], [], ["pkg/colors.py"]))
        # Converting the result again changes nothing.
        self.assertEqual(graph_contract.convert(self.root, result)[0], result)

    def test_a_table_with_code_beside_it_is_offered_and_never_carried_unasked(self):
        # Review: by the share of data alone, a package's __init__ with two project imports (99.2% data), a
        # table with the function a kept check's test calls (99.6%) and a setup.py with its setup() call
        # (99.1%) were carried. No author sees a carried file, and a draft at its path is refused: the code
        # in it could be neither written against nor replaced. Only a module that is data and nothing else
        # is carried unasked: a docstring, a __future__ import and literals assigned to names.
        def rows(name, count=300):
            return name + " = [\n" + "".join("    {'id': %d, 'name': 'row number %d'},\n" % (n, n) for n in range(count)) + "]\n"
        manifest = self.tables(
            names='"""The names."""\nfrom __future__ import annotations\n\n' + rows("NAMES")
                  + "\n__all__ = ['NAMES']\nLIMIT: int = -10\n",
            lookup=rows("TABLE") + "\n\ndef find(key):\n    return next(row for row in TABLE if row['id'] == key)\n",
            imported="from .core import read\nfrom ._util import clamp\n\n" + rows("LEVELS", 200)
                     + "\n__all__ = ['LEVELS', 'read', 'clamp']\n",
            called="from setuptools import setup\n" + rows("CLASSIFIERS", 150) + "setup(name='pkg', classifiers=CLASSIFIERS)\n",
            alias=rows("_ROWS") + "\nROWS = _ROWS\n",
            classed=rows("MEMBERS") + "\n\nclass Table:\n    rows = MEMBERS\n")
        result, report = graph_contract.convert(self.root, manifest)
        self.assertEqual((result["carry"], [item["path"] for item in report["carried"]["files"]]),
                         (["pkg/names.py"], ["pkg/names.py"]))
        offered = ["pkg/alias.py", "pkg/called.py", "pkg/classed.py", "pkg/imported.py", "pkg/lookup.py"]
        self.assertEqual((tables_offered(report), sorted(report["carry_candidate_shares"])), (offered, offered))
        self.assertTrue(all(share >= 90 for share in report["carry_candidate_shares"].values()),
                        report["carry_candidate_shares"])  # by its share each would have been carried
        # Named by its owner, such a file is carried as before.
        named, _ = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/lookup.py"]})
        self.assertEqual(named["carry"], ["pkg/lookup.py", "pkg/names.py"])

    def test_a_carried_file_s_tokens_are_those_the_measurement_counts(self):
        # Review: a latin-1 table with a coding cookie was read as UTF-8 with replacement characters, and the
        # report gave it 25,217 tokens where the measurement counts 25,067. It is decoded as it is measured.
        from nanolize.code_size import carried_tokens
        table = "# -*- coding: latin-1 -*-\nLATIN = [\n" + "".join(
            "    {'id': %d, 'name': 'r\xe9sum\xe9 num\xe9ro %d'},\n" % (n, n) for n in range(300)) + "]\n"
        (self.root / "pkg" / "latin.py").write_bytes(table.encode("latin-1"))
        # Bytes that are no text in the encoding the file declares (none: UTF-8): what it holds cannot be
        # counted as the measurement would, so it is offered and never carried unasked.
        (self.root / "pkg" / "bytes.py").write_bytes(self.TABLE.replace("category number 7'", "category \xff 7'").encode("latin-1"))
        manifest = self.tables()
        manifest["capabilities"][3]["paths"] += ["pkg/latin.py", "pkg/bytes.py"]
        result, report = graph_contract.convert(self.root, manifest)
        self.assertEqual((result["carry"], tables_offered(report)), (["pkg/latin.py"], ["pkg/bytes.py"]))
        uncarried = self.plan(graph_contract.convert(self.root, manifest, carry=False)[0])["size_measurement"]
        measured = uncarried["inventory"]["pkg/latin.py"]["tokens"]
        self.assertEqual((report["carried"]["files"][0]["tokens"], report["carried"]["tokens"]), (measured, measured))
        self.assertEqual(carried_tokens(self.root, self.plan(result)["size_measurement"]), {"tokens": measured, "files": 1})

    def test_the_author_is_told_what_each_carried_python_file_defines(self):
        # Review: with files carried by default, an author of a converted manifest learned only the path of a
        # carried file: the contract named pkg/names.py and nothing said what it defines, so the code that
        # imports from it was written by guessing. The contract lists each carried Python file's top-level
        # names: names only, never a value.
        lookup = ("import json\nfrom .core import read as reader\n\n" + self.TABLE.replace("NAMES", "TABLE")
                  + "\nLIMIT, STEP = 10, 2\n\n\ndef find(key):\n    return TABLE[key]\n\n\nclass Index:\n    size = 3\n")
        manifest = self.tables(names=self.TABLE, lookup=lookup)
        (self.root / "pkg" / "logo.bin").write_bytes(b"\x00\x01")
        self.git = lambda *arguments: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *arguments],
                                                     cwd=self.root, check=True, capture_output=True)
        self.git("add", ".")
        self.git("commit", "-qm", "a binary resource")
        result, _ = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/lookup.py", "pkg/logo.bin"]})
        self.assertEqual(result["carry"], ["pkg/logo.bin", "pkg/lookup.py", "pkg/names.py"])
        carried = rewrite.contract(self.plan(result))["carried_files"]
        self.assertEqual(carried["paths"], result["carry"])
        self.assertEqual(carried["names"], {"pkg/lookup.py": ["Index", "LIMIT", "STEP", "TABLE", "find", "json", "reader"],
                                            "pkg/names.py": ["NAMES"]})  # sorted; no file that is not Python
        self.assertNotIn("category number", json.dumps(carried))
        self.assertIn("names", carried["note"])
        # A file that is not the one the plan measured (changed since, or gone) names nothing.
        plan = self.plan(result)
        (self.root / "pkg" / "names.py").write_text("OTHER = 1\n")
        (self.root / "pkg" / "lookup.py").unlink()
        self.assertEqual(rewrite.contract(plan)["carried_files"]["names"], {})

    def test_no_carry_leaves_every_data_table_a_suggestion(self):
        manifest = self.tables(names=self.TABLE, colors=self.MIXED)
        result, report = graph_contract.convert(self.root, manifest, carry=False)
        self.assertNotIn("carry", result)
        self.assertEqual((report["carried"], tables_offered(report)),
                         ({"files": [], "tokens": 0, "share_percent": 0.0}, ["pkg/colors.py", "pkg/names.py"]))
        self.assertGreaterEqual(report["carry_candidate_shares"]["pkg/names.py"], 90)
        owned, _ = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/report.py"]}, carry=False)
        self.assertEqual(owned["carry"], ["pkg/report.py"])  # what the owner listed is carried as before
        # The command: --no-carry writes no list, the default writes one.
        source = self.base / "manifest.json"
        source.write_text(json.dumps(manifest))
        for flags, expected in ((["--no-carry"], None), ([], ["pkg/names.py"])):
            target = self.base / ("graph" + "".join(flags) + ".json")
            with patch("builtins.print") as printed:
                self.assertEqual(cli.main(["contract-propose", str(self.root), "--manifest", str(source),
                                           "--output", str(target), "--json", *flags]), 0)
            self.assertEqual(json.loads(target.read_text()).get("carry"), expected)
            # Review finding 6: with carry= not written no code is kept, and a pure data table still is. The
            # manifest says so of the file, so that a receipt reads "data table" and not "a path you named".
            self.assertEqual(json.loads(target.read_text()).get("carry_reasons"),
                             {name: "data_table" for name in expected} if expected else None)
            self.assertEqual([item["path"] for item in json.loads(printed.call_args[0][0])["carried"]["files"]],
                             expected or [])

    def test_a_carried_table_passes_what_every_carried_file_passes_and_what_does_not_fit_is_counted(self):
        manifest = self.tables(names=self.TABLE, more="MORE = [\n" + "".join(
            "    {'id': %d, 'name': 'another category %d'},\n" % (n, n) for n in range(200)) + "]\n")
        result, report = graph_contract.convert(self.root, manifest)
        self.assertEqual((result["carry"], "carry list" in report["truncated"]), (["pkg/more.py", "pkg/names.py"], False))
        # No room for both beside the owner's entry: the largest is carried, the other is counted and stays offered.
        with patch.object(capabilities, "MAX_CARRIED", 2):
            result, report = graph_contract.convert(self.root, {**manifest, "carry": ["pkg/report.py"]})
        self.assertEqual((result["carry"], report["truncated"], tables_offered(report)),
                         (["pkg/names.py", "pkg/report.py"], {"carry list": 1}, ["pkg/more.py"]))
        # Never a test file, a file the reviewed original does not hold, or one reached through a link.
        from nanolize.repository import collect_snapshot
        (self.root / "pkg" / "linked.py").symlink_to("names.py")
        snapshot = collect_snapshot(self.root)
        shares = {name: (100, 95, True) for name in ("pkg/names.py", "tests/test_names.py", "pkg/conftest.py",
                                                      "pkg/absent.py", "pkg/linked.py")}
        self.assertEqual(graph_contract._carried_data(snapshot, shares, []), (["pkg/names.py"], 0))
        self.assertEqual(graph_contract._carried_data(snapshot, {"pkg/names.py": (100, 89, True)}, []), ([], 0))
        self.assertEqual(graph_contract._carried_data(snapshot, {"pkg/names.py": (100, 99, False)}, []), ([], 0))

    def test_the_owner_s_own_declarations_stand_and_a_detailed_library_goes(self):
        mine = copy.deepcopy(MANIFEST)
        mine["capabilities"][1]["interface"] = ["Reads the setting named by the environment variable SETTINGS_FILE."]
        mine["capabilities"][2]["surface"] = "internal"
        mine["knowledge"] = {"anything": "a detailed library"}
        mine["checks"][0]["knowledge_ids"] = ["some-record"]
        result, report = graph_contract.convert(self.root, mine)
        self.assertEqual(self.node("core", result)["interface"], mine["capabilities"][1]["interface"])
        self.assertEqual(self.node("util", result)["surface"], "internal")
        # Nothing external depends on it or holds it: the report says so, for the owner to settle.
        self.assertEqual((report["internal_capabilities_not_reached"], self.report["internal_capabilities_not_reached"]),
                         (["util"], []))
        self.assertEqual(("knowledge" in result, report["knowledge_library_removed"],
                          any("knowledge_ids" in check for check in result["checks"])), (False, True, False))
        self.plan(result)  # a manifest a job can plan

    def test_the_command_writes_a_new_manifest_and_never_over_one(self):
        source, target = self.base / "manifest.json", self.base / "graph.json"
        source.write_text(json.dumps(MANIFEST))
        argv = ["contract-propose", str(self.root), "--manifest", str(source), "--output", str(target), "--json"]
        with patch("builtins.print") as printed:
            self.assertEqual(cli.main(argv), 0)
        self.assertEqual(json.loads(printed.call_args[0][0])["status"], "written")
        self.assertEqual(json.loads(target.read_text()), self.graph)
        with patch("builtins.print"):
            self.assertEqual(cli.main(argv), 2)  # the file is there

    def test_names_a_test_may_use(self):
        external = graph_contract.names(self.plan()["manifest"])
        self.assertEqual(external, ["pkg.Reader", "pkg.Reader.__init__", "pkg.Reader.load", "pkg.Reader.size",
                                    "pkg.limit", "pkg.read", "pkg.report.render"])
        used = graph_contract.uses("import pkg\nfrom pkg import read, Reader as R\nfrom pkg import report\nimport pkg.core\n"
                                   "from pkg._util import clamp\nimport os.path\n\n\ndef test_x():\n"
                                   "    assert R(1).load('a') and report.render([]) and report.helper() and pkg.core.read\n",
                                   {"pkg"})
        self.assertEqual(graph_contract.outside(used, external),
                         ["pkg._util.clamp", "pkg.core", "pkg.core.read", "pkg.report.helper"])
        self.assertIsNone(graph_contract.uses("def broken(:\n", {"pkg"}))
        # What every module has is read from the module, not from the project's internals.
        inherent = graph_contract.uses("import pkg\nfrom pkg import report\npkg.__path__.append('x')\nprint(report.__name__, pkg.read.__doc__)\n"
                                       "print(pkg.core.__file__)\n", {"pkg"})
        self.assertEqual(graph_contract.outside(inherent, external), ["pkg.core", "pkg.core.__file__"])  # pkg.core is not the contract's

    def test_ways_around_the_contract_are_names_no_contract_covers(self):
        external = graph_contract.names(self.plan()["manifest"])

        plan = self.plan()
        modules = graph_contract.module_names(self.root, set(plan["inventory"]))
        self.assertEqual((sorted(modules), modules["pkg._util"], "read" in modules["pkg.core"], "limit" in modules["pkg"]),
                         (["pkg", "pkg._util", "pkg.core", "pkg.report"], {"clamp"}, True, True))

        def beyond(source, strict=True):
            return graph_contract.outside(graph_contract.uses(source, {"pkg"}, strict=strict, modules=modules), external)
        for source, found in (
                ("import pkg\nx = getattr(pkg, 'core')\n", ["pkg.core"]),
                ("import pkg\nx = getattr(pkg, name)\n", ["pkg.(dynamic attribute)"]),
                ("import pkg\nx = vars(pkg)['core']\n", ["pkg.(dynamic attribute)"]),
                ("import pkg\nx = pkg.__dict__['core']\n", ["pkg.(dynamic attribute)"]),
                ("from pkg import *\n", ["pkg.*"]),
                ("import pkg\np = pkg\nq = p.core\nq.read({}, 'a')\n", ["pkg.core", "pkg.core.read"]),
                ("import sys\nx = sys.modules['pkg.core']\n", ["pkg.core"]),
                ("import pytest\nx = pytest.importorskip('pkg._util')\n", ["pkg._util"]),
                ("from . import helpers\n", ["(relative import)"]),
                ("from ..pkg import core\n", ["(relative import)"]),
                ("from unittest import mock\nwith mock.patch('pkg._util.clamp'):\n    pass\n", ["pkg._util.clamp"]),
                # Another name given to a project module in several tests is still that module.
                ("import pkg\n\ndef test_a():\n    mod = pkg.core\n    mod.helper()\n\ndef test_b():\n    mod = pkg.core\n"
                 "    mod.other()\n", ["pkg.core", "pkg.core.helper", "pkg.core.other"]),
                # An import's name that the test binds again cannot be told from the import: it says so.
                ("from pkg import report\nreport = {'rows': 1}\nassert report.get('rows') == 1\n",
                 ["pkg.report.(name bound again)", "pkg.report.get"]),
                ("import pkg\nfor pkg in ():\n    pass\nx = pkg._util.clamp\n",
                 ["pkg.(name bound again)", "pkg._util", "pkg._util.clamp"])):
            self.assertEqual(beyond(source), found, source)
        # A name bound in a function is also its own in the functions inside it; one a nested function
        # binds for itself does not hide the import outside it.
        self.assertEqual(beyond("import pkg\n\ndef test_a():\n    pkg = object()\n    def inner():\n        return pkg.core\n"), [])
        self.assertEqual(beyond("import pkg\n\ndef test_b():\n    def inner():\n        pkg = 1\n        return pkg\n"
                                "    return pkg._util.clamp\n"), ["pkg._util", "pkg._util.clamp"])
        # A function that rebinds the import as a global rebinds the module's name.
        self.assertEqual(beyond("import pkg\n\ndef swap():\n    global pkg\n    pkg = object()\n\nx = pkg.read\n"),
                         ["pkg.(name bound again)"])
        # Reading an original test for the proposal is lenient there: the name is the test's own.
        self.assertEqual(beyond("from pkg import report\nreport = {'rows': 1}\nassert report.get('rows') == 1\n", False), [])
        for source in ("import pkg\nassert pkg.read({}, 'a', 1) == 1 and getattr(pkg, 'limit')(5) == 5\n",
                       "from pkg import Reader\nr = Reader(1)\nassert r.load('a') == 1 and r.source == 1\n",
                       # A parameter of the import's name is the function's own; a sentence, a file's name
                       # or a dotted name of something else is no name of the project.
                       "import pkg\n\ndef helper(pkg):\n    return pkg.anything.at_all\n",
                       "import pkg\nmessage = 'pkg.core failed to load'\nnames = ['pkg.yaml', 'pkg.json', 'core.read']\n",
                       # A setting's key, a metric's name or a file's name that starts like a module binds nothing there.
                       "keys = ['pkg.lr', 'pkg.report.width', 'pkg.core.ckpt', 'pkg.data.jsonl']\n",
                       # Functions inside functions, a lambda with a comprehension and a class in a function,
                       # each binding names of its own: read without a hitch, and nothing of the project is used.
                       "import pkg\n\ndef test_z():\n    def helper(rows):\n        total = 0\n        for row in rows:\n"
                       "            total += row\n        return total\n    pick = lambda items: [item for item in items]\n"
                       "    class Box:\n        def fill(self):\n            value = 1\n            return value\n"
                       "    assert helper(pick([1])) == Box().fill()\n",
                       # A comprehension's variable is its own inside it.
                       "from pkg import report\n\ndef test_c(rows):\n    return [report.width for report in rows]\n",
                       # A name a function binds is that function's own, as Python scopes it.
                       "from pkg import report\n\ndef test_x():\n    report = {'rows': 1}\n    assert report.get('rows') == 1\n",
                       "import pkg\n\ndef test_y():\n    for pkg in ():\n        pkg.anything()\n    with open('x') as pkg:\n"
                       "        pkg.readline()\n"):
            self.assertEqual(beyond(source), [], source)
        # A program of the contract may be run by its module name.
        runnable = graph_contract.programs(plan["manifest"], set(plan["inventory"]))
        self.assertEqual(runnable, {"pkg.report"})
        run = "import subprocess, sys\n\n\ndef test_run():\n    assert subprocess.run([sys.executable, '-m', 'pkg.tool'])\n"
        tools = {**modules, "pkg.tool": set()}
        self.assertEqual(leaf_test_design._contract_reasons(run, {"pkg"}, external, tools, {"pkg.tool"}), [])
        self.assertEqual(leaf_test_design._contract_reasons(run, {"pkg"}, external, tools, runnable),
                         ["outside_external_contract", "not in the external contract: pkg.tool"])
        # Reading an original test for the proposal is lenient: only what it certainly uses counts.
        self.assertEqual(graph_contract.uses("from . import helpers\nfrom pkg import *\n", {"pkg"}), {"pkg"})

    def test_reading_real_files_never_raises(self):
        # Every Python file of this repository, read both ways with each of its imports followed: whatever
        # shapes real code has (functions in functions, lambdas, classes in functions, comprehensions).
        import ast
        repository, read = Path(__file__).resolve().parents[1], 0
        for path in sorted([*repository.glob("src/**/*.py"), *repository.glob("tests/*.py"), *repository.glob("scripts/*.py")]):
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            roots = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
            roots |= {node.module.split(".")[0] for node in ast.walk(tree)
                      if isinstance(node, ast.ImportFrom) and node.module and not node.level}
            for strict in (False, True):
                used = graph_contract.uses(text, roots, strict=strict, modules={root: {"main"} for root in roots})
                self.assertIsInstance(used, set, path.name)
                graph_contract.outside(used, sorted(roots)[:2])
            # And for private structure, where each variable is followed in the scope whose it is.
            self.assertIsInstance(graph_contract.private_structure(tree, roots, sorted(roots)[:2]), dict, path.name)
            read += 1
        self.assertGreater(read, 200)

    def test_a_module_is_named_as_the_project_imports_it(self):
        name = graph_contract.module_name
        self.assertEqual(name("pkg/sub/mod.py", {"pkg/__init__.py", "pkg/sub/mod.py"}), "pkg.sub.mod")
        self.assertEqual(name("src/pkg/a.py", {"src/pkg/__init__.py", "src/pkg/a.py"}), "pkg.a")
        self.assertEqual(name("src/tool.py", {"src/tool.py"}), "tool")
        self.assertEqual(name("tools/train.py", {"tools/train.py"}), "tools.train")
        folder = {"projects/Dense/dense/__init__.py", "projects/Dense/dense/x.py"}
        self.assertEqual(name("projects/Dense/dense/x.py", folder), "dense.x")
        self.assertEqual(name("projects/Dense/dense/x.py", folder, {"projects", "projects.Dense", "projects.Dense.dense"}),
                         "projects.Dense.dense.x")
        self.assertEqual((name("ns/lib/__init__.py", {"ns/lib/__init__.py"}),
                          name("ns/lib/__init__.py", {"ns/lib/__init__.py"}, graph_contract.imported_modules(["import ns.lib.x"]))),
                         ("lib", "ns.lib"))
        # The names a dotted string has to spell follow the same naming, with the contract's names as evidence.
        with tempfile.TemporaryDirectory(prefix="nanolize-names-") as base:
            for path, text in (("ns/lib/__init__.py", "from ._util import clamp\n"), ("ns/lib/_util.py", "def clamp(v):\n    return v\n")):
                (Path(base) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(base) / path).write_text(text)
            files = {"ns/lib/__init__.py", "ns/lib/_util.py"}
            self.assertEqual(sorted(graph_contract.module_names(base, files)), ["lib", "lib._util"])
            named = graph_contract.module_names(base, files, {"ns", "ns.lib"})
            self.assertEqual((sorted(named), named["ns.lib._util"]), (["ns.lib", "ns.lib._util"], {"clamp"}))
            self.assertEqual(graph_contract.uses("from unittest import mock\nmock.patch('ns.lib._util.clamp')\n",
                                                 {"ns"}, strict=True, modules=named), {"ns.lib._util.clamp"})
        # A project folder named like its package is no namespace: neither a contract name pkg.pkg (a
        # callable named like the package) nor an import of the module pkg/pkg.py says so.
        folder = {"foo/foo/__init__.py", "foo/foo/_util.py", "foo/foo/core.py"}
        self.assertEqual(graph_contract.module_evidence(["foo.foo", "foo.Reader.load", "ns.lib.read"]),
                         {"foo", "foo.Reader", "ns", "ns.lib"})
        self.assertEqual(name("foo/foo/_util.py", folder, graph_contract.module_evidence(["foo.foo"])), "foo._util")
        self.assertEqual(name("foo/foo/core.py", folder | {"foo/foo/foo.py"}, {"foo", "foo.foo"}), "foo.core")
        self.assertEqual(name("foo/foo/core.py", folder, {"foo", "foo.foo"}), "foo.foo.core")  # only a namespace explains it
        # A namespace package whose package holds a module named like itself is still a namespace package.
        inside = {"ns/lib/__init__.py", "ns/lib/lib.py", "ns/lib/core.py"}
        self.assertEqual((name("ns/lib/core.py", inside, {"ns", "ns.lib"}), name("ns/lib/lib.py", inside, {"ns", "ns.lib"}),
                          name("src/ns/lib/core.py", {"src/" + path for path in inside}, {"ns", "ns.lib"})),
                         ("ns.lib.core", "ns.lib.lib", "ns.lib.core"))
        # A program of the contract is named the same way, so running it by module name is in the contract.
        listed = {"capabilities": [{"id": "cli", "interface": ["Program ns/lib/cli.py: command-line options --x"]}]}
        files = {"ns/lib/__init__.py", "ns/lib/cli.py"}
        self.assertEqual((graph_contract.programs(listed, files), graph_contract.programs(listed, files, None, {"ns", "ns.lib"})),
                         ({"lib.cli"}, {"ns.lib.cli"}))
        # A namespace package under a source root: named as the project imports it, without the root.
        self.assertEqual(name("src/ns/lib/x.py", {"src/ns/lib/__init__.py", "src/ns/lib/x.py"},
                              graph_contract.imported_modules(["from ns.lib import x"])), "ns.lib.x")
        self.assertIsNone(name("pkg/not-a-module.py", {"pkg/__init__.py"}))


class KeepListTests(Project):
    """The entry option carry= at the conversion: paths the owner names, the rule that finds device kernel
    code (auto), the capabilities that are wholly kept then, and what the report says of both."""

    KERNEL = "".join("__global__ void kernel_%d(float *x) { x[0] = %d.0f; }\n" % (n, n) for n in range(40))
    HOST = "".join("int host_%d(int x) { return x + %d; }\n" % (n, n) for n in range(12))

    def native(self, **more):
        """The fixture with a compiled extension (two CUDA files, a C++ file and its build file) as a
        capability of its own, and ``more`` files beside it: the manifest for it."""
        files = {"pkg/ops/roi.cu": self.KERNEL, "pkg/ops/nms.cuh": self.KERNEL, "pkg/ops/bind.cpp": self.HOST,
                 "pkg/ops/setup.py": "from setuptools import setup\n\nsetup(name='ops')\n", **more}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        subprocess.run(["git", "add", "."], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "native"],
                       cwd=self.root, check=True)
        manifest = copy.deepcopy(MANIFEST)
        manifest["capabilities"].append({"id": "ops", "label": "Device ops", "parent": "app",
                                         "paths": ["pkg/ops/roi.cu", "pkg/ops/nms.cuh", "pkg/ops/bind.cpp"]})
        manifest["capabilities"][3]["paths"].append("pkg/ops/setup.py")
        manifest["checks"].append({"name": "ops tests", "argv": ["python", "-m", "pytest", "tests/test_core.py"],
                                   "capabilities": ["ops"]})
        return manifest

    def test_nothing_is_kept_unasked_and_the_candidates_are_listed_all_the_same(self):
        # The owner's decision K-1: without carry= no list and no rule keeps anything, and the report still
        # says what carry=auto would keep and what else is compiled, each with the paths to type.
        manifest = self.native()
        result, report = graph_contract.convert(self.root, manifest, inputs=["pkg/ops"])
        self.assertNotIn("carry", result)
        self.assertNotIn("carried_capabilities", result)
        self.assertEqual({key: report["carried"][key] for key in ("files", "tokens")}, {"files": [], "tokens": 0})
        self.assertNotIn("by_reason", report["carried"])
        kernel = [item for item in report["carry_candidates"] if item["by_rule"]]
        # The extension with the build script in its directory: all of what carry=auto would keep.
        self.assertEqual([(item["kind"], item["files"], item["paths"], item["capabilities"]) for item in kernel],
                         [("device_kernel", 4, ["pkg/ops"], ["ops", "report"])])
        self.assertIn("a compiled extension at the declared input pkg/ops whose device source is", kernel[0]["hint"])
        self.assertNotIn("carry_notes", report)
        self.assertTrue(all("members" not in item for item in report["carry_candidates"]))
        # Without the recipe's inputs no extension is known: the same files are compiled code for the owner to name.
        _, blind = graph_contract.convert(self.root, manifest)
        self.assertEqual(sorted((item["kind"], item["by_rule"], item["files"]) for item in blind["carry_candidates"]),
                         [("compiled", False, 1), ("device_kernel", False, 2)])
        # Review finding 4: and the report says so in a sentence a host passes on, also where carry=auto was
        # asked for and kept nothing for it. Before, such a conversion ended with nothing kept and no word.
        result, asked = graph_contract.convert(self.root, manifest, keep=["auto"])
        self.assertNotIn("carry", result)
        self.assertNotIn("carry_notes", blind)  # nobody asked the rule: each candidate's own hint says it
        self.assertEqual(len(asked["carry_notes"]), 1)
        self.assertIn("2 files of device source", asked["carry_notes"][0])
        self.assertIn("lie under no declared input of a preparation recipe (no recipe declares any input)", asked["carry_notes"][0])
        # The inputs are read as the job reads a recipe's: "./pkg/ops/" is pkg/ops. One that names nothing or is
        # no path is said by name.
        for inputs in (["./pkg/ops/"], [[" pkg/ops ", "pkg/ops/setup.py"]]):
            with self.subTest(inputs=inputs):
                result, spelled = graph_contract.convert(self.root, manifest, keep=["auto"], inputs=inputs)
                self.assertEqual((len(result["carry"]), "carry_notes" in spelled), (4, False))
        _, wrong = graph_contract.convert(self.root, manifest, keep=["auto"], inputs=["pkg/opz", "pkg/ops/*.cu"])
        self.assertEqual([note[:44] for note in wrong["carry_notes"]], [
            "The declared input 'pkg/ops/*.cu' is no path", "The declared input pkg/opz names nothing of ",
            ("2 files of device source (%d tokens) lie under no" % sum(
                item["tokens"] for item in wrong["carry_candidates"] if item["kind"] == "device_kernel"))[:44]])
        with self.assertRaisesRegex(ValueError, "inputs must be the paths the preparation recipes declare"):
            graph_contract.convert(self.root, manifest, keep=["auto"], inputs=[["pkg/ops", 3]])

    def test_auto_keeps_the_extension_whole_with_its_build_file_and_declares_the_capability(self):
        manifest = self.native()
        result, report = graph_contract.convert(self.root, manifest, keep=["auto"], inputs=["setup.py", "pkg/ops/setup.py", "pkg/ops"])
        self.assertEqual(result["carry"], ["pkg/ops/bind.cpp", "pkg/ops/nms.cuh", "pkg/ops/roi.cu", "pkg/ops/setup.py"])
        entry, = result["carried_capabilities"]
        self.assertEqual((entry["capability"], entry["reason"]), ("ops", "kept_by_rule"))
        self.assertIn("a compiled extension at the declared inputs setup.py, pkg/ops/setup.py, pkg/ops whose device source is",
                      entry["note"])
        carried = report["carried"]
        self.assertEqual([(item["path"], item["reason"]) for item in carried["files"]],
                         [(name, "kept_by_rule") for name in result["carry"]])
        self.assertEqual((carried["by_reason"]["kept_by_rule"]["files"], carried["tokens"], sorted(carried["by_reason"])),
                         (4, carried["by_reason"]["kept_by_rule"]["tokens"], ["kept_by_rule"]))
        self.assertTrue(50 < carried["share_of_source"] < 100, carried)  # most of this small project's source
        self.assertEqual([item for item in report["carry_candidates"] if item["by_rule"]], [])  # kept now, not offered
        # The plan takes the manifest: the kept files are on neither side of the size comparison.
        plan = self.plan(result)
        # Review finding 3: why a file is kept is recorded file by file, so it reaches a receipt whether or not
        # the capability around it is kept as a whole. The build file belongs to a capability of which an
        # author writes the rest: before, it read as "listed by its path", and on a tree whose kernel capability
        # had one build script left to write so did every kept file.
        self.assertEqual(result["carry_reasons"], {name: "kept_by_rule" for name in result["carry"]})
        said = capabilities.carried_report(plan, root=self.root)
        self.assertEqual((said["by_rule"], said["by_choice"], said["files_without_reason"], list(said["by_reason"]),
                          said["by_reason"]["kept_by_rule"]["files"], [entry["capability"] for entry in said["capabilities"]]),
                         (["ops", "report"], [], 0, ["kept_by_rule"], 4, ["ops"]))
        self.assertEqual(said["by_reason"]["kept_by_rule"]["tokens"], carried["tokens"])
        # The share of the measured original is of everything this conversion carries (before: of its data
        # tables alone, 0.0 beside 100,000 kept tokens).
        self.assertGreater(carried["share_percent"], 50)
        # Review finding 7: a capability is kept as a whole by its source files, and a data file in its
        # directory is nobody's to write then. The report names it, for the owner to put under carry=.
        beside = self.native(**{"pkg/ops/params.json": json.dumps({"rows": list(range(50))})})
        next(node for node in beside["capabilities"] if node["id"] == "ops")["paths"] = ["pkg/ops"]
        result, report = graph_contract.convert(self.root, beside, keep=["auto"], inputs=["pkg/ops"])
        self.assertEqual([entry["capability"] for entry in result["carried_capabilities"]], ["ops"])
        self.assertNotIn("pkg/ops/params.json", result["carry"])
        note, = report["carry_notes"]
        self.assertIn("The capability ops is declared kept, and 1 file under its paths (", note)
        self.assertIn("is no production source and is not kept: pkg/ops/params.json. No author writes a kept capability, "
                      "so nothing writes it: name it under carry= where the kept code needs it.", note)
        named, quiet = graph_contract.convert(self.root, beside, keep=["auto", "pkg/ops/params.json"], inputs=["pkg/ops"])
        self.assertEqual((named["carry_reasons"]["pkg/ops/params.json"], "carry_notes" in quiet), ("owner_choice", False))
        self.assertNotIn("ops", capabilities.carried_without_test(plan["manifest"]))  # tests are still designed for it

    def test_a_conversion_keeps_what_a_host_declared_carried_for_the_scope(self):
        # A host keeps a capability the selected scope needs as the original's (needed_by_scope) and converts again:
        # the entry passes through as it was written, also where carry= names the same path (which would otherwise
        # declare it the owner's choice).
        manifest = self.native()
        files = ["pkg/ops/bind.cpp", "pkg/ops/nms.cuh", "pkg/ops/roi.cu", "pkg/ops/setup.py"]
        entry = {"capability": "ops", "reason": "needed_by_scope", "note": "the core's checks mock it"}
        manifest = {**manifest, "carry": files, "carried_capabilities": [entry]}
        for keep in (None, ["pkg/ops"]):
            with self.subTest(keep=keep):
                result, _ = graph_contract.convert(self.root, copy.deepcopy(manifest), keep=keep)
                self.assertEqual(result["carried_capabilities"], [entry])
                self.assertEqual(result["carry"], files)
                plan = self.plan(result)
                self.assertEqual(capabilities.carried_report(plan)["for_scope"], ["ops"])
                self.assertNotIn("ops", capabilities.carried_without_test(plan["manifest"]))

    def test_a_file_named_like_a_test_that_the_inventory_holds_as_source_is_kept_by_the_conversion(self):
        # A tooling script named test_*.sh that no test runner collects is production source to the plan's inventory,
        # and the manifest's carry accepts it. The conversion's carry= refused it by its name alone ("a test file is
        # never carried"), so a capability owning one could not be kept as the original's through the option.
        manifest = self.native(**{"pkg/ops/test_build.sh": "#!/bin/sh\necho building ops\n"})
        next(node for node in manifest["capabilities"] if node["id"] == "ops")["paths"].append("pkg/ops/test_build.sh")
        self.assertIn("pkg/ops/test_build.sh", self.plan(graph_contract.convert(self.root, copy.deepcopy(manifest))[0])["inventory"])
        result, report = graph_contract.convert(self.root, copy.deepcopy(manifest), keep=["pkg/ops/test_build.sh"])
        self.assertEqual(result["carry"], ["pkg/ops/test_build.sh"])
        # A folder keeps it too (the conversion declares ops kept as a whole), and a host that then keeps ops for the
        # scope converts again: the capability stays wholly carried with its needed_by_scope entry.
        files = ["pkg/ops/bind.cpp", "pkg/ops/nms.cuh", "pkg/ops/roi.cu", "pkg/ops/setup.py", "pkg/ops/test_build.sh"]
        result, report = graph_contract.convert(self.root, copy.deepcopy(manifest), keep=["pkg/ops"])
        self.assertEqual(result["carry"], files)
        self.assertEqual([entry["capability"] for entry in result["carried_capabilities"]], ["ops"])
        self.assertNotIn("carry_notes", report)  # before: "not kept because nanolize takes it for a test"
        entry = {"capability": "ops", "reason": "needed_by_scope"}
        result, _ = graph_contract.convert(self.root, {**result, "carried_capabilities": [entry]}, keep=["pkg/ops"])
        self.assertEqual((result["carry"], result["carried_capabilities"]), (files, [entry]))
        plan = self.plan(result)
        self.assertIn("ops", capabilities.wholly_carried(plan))
        self.assertIn("ops", capabilities.carried_for_scope(plan))
        # A real test file is still never carried.
        with self.assertRaisesRegex(ValueError, "a test file is never carried|matches no file"):
            graph_contract.convert(self.root, manifest, keep=["tests/test_core.py"])

    def test_paths_are_files_and_folders_and_a_path_that_matches_nothing_is_refused(self):
        manifest = self.native()
        result, report = graph_contract.convert(self.root, manifest, keep=["pkg/ops/", "pkg/_util.py"])
        self.assertEqual(result["carry"], ["pkg/_util.py", "pkg/ops/bind.cpp", "pkg/ops/nms.cuh", "pkg/ops/roi.cu",
                                           "pkg/ops/setup.py"])
        self.assertEqual([(entry["capability"], entry["reason"], entry["note"]) for entry in result["carried_capabilities"]],
                         [("ops", "owner_choice", "carry=pkg/ops"), ("util", "owner_choice", "carry=pkg/_util.py")])
        self.assertEqual({reason: item["files"] for reason, item in report["carried"]["by_reason"].items()}, {"owner_choice": 5})
        # With auto beside a path, a file both name is the owner's, and the rule's others are the rule's.
        both, _ = graph_contract.convert(self.root, manifest, keep=["auto", "pkg/ops/bind.cpp"], inputs=["pkg/ops"])
        self.assertEqual([(entry["capability"], entry["reason"]) for entry in both["carried_capabilities"]], [("ops", "owner_choice")])
        # A typing error keeps nothing without a word: refused by name. A test file is never carried.
        for wrong, said in (("pkg/opz", "matches no file of the original that can be carried: pkg/opz"),
                            ("tests/test_core.py", "matches no file of the original that can be carried: tests/test_core.py"),
                            ("../outside", "paths of the repository"), ("/abs", "paths of the repository")):
            with self.assertRaisesRegex(ValueError, said):
                graph_contract.convert(self.root, manifest, keep=[wrong])
        with self.assertRaisesRegex(ValueError, "must be a list"):
            graph_contract.convert(self.root, manifest, keep="auto")
        # Review finding 10: a file below a named folder that nanolize takes for a test is not kept (the tests
        # stay the verifier's), and the report names it. Before, it was left out without a word.
        # (It imports pytest: a file named test_* that imports no test runner is production source to the inventory,
        # and the conversion keeps it as the plan's carry does.)
        with_test = self.native(**{"pkg/ops/test_bench.py": "import pytest\n\n\ndef test_bench():\n    assert True\n"})
        result, report = graph_contract.convert(self.root, with_test, keep=["pkg/ops"])
        self.assertNotIn("pkg/ops/test_bench.py", result["carry"])
        self.assertEqual(report["carry_notes"], [
            "Below pkg/ops, 1 file was not kept because nanolize takes it for a test (by its name, or because the project's "
            "pytest configuration collects it); the tests stay the verifier's: pkg/ops/test_bench.py."])
        # A list that names nothing (the option written with nothing after it) is refused too: before, it
        # kept nothing without a word.
        with self.assertRaisesRegex(ValueError, "with at least one of them"):
            graph_contract.convert(self.root, manifest, keep=[])
        source = self.base / "native.json"
        source.write_text(json.dumps(manifest))
        with patch("builtins.print") as printed:
            self.assertEqual(cli.main(["contract-propose", str(self.root), "--manifest", str(source), "--output",
                                       str(self.base / "empty.json"), "--json", "--carry", ""]), 2)
        self.assertIn("with at least one of them", printed.call_args[0][0])
        self.assertFalse((self.base / "empty.json").exists())
        # On the command line each --input is one recipe, its paths separated by commas.
        with patch.object(graph_contract, "convert", return_value=({"capabilities": []}, {"operation": "x"})) as convert, \
                patch("builtins.print"):
            self.assertEqual(cli.main(["contract-propose", str(self.root), "--manifest", str(source), "--output",
                                       str(self.base / "recipes.json"), "--json", "--carry", "auto, pkg/_util.py",
                                       "--input", "setup.py,pkg/ops", "--input", "tools/gen.py"]), 0)
        self.assertEqual((convert.call_args.kwargs["keep"], convert.call_args.kwargs["inputs"]),
                         (["auto", "pkg/_util.py"], [["setup.py", "pkg/ops"], ["tools/gen.py"]]))
        with patch.object(capabilities, "MAX_CARRIED", 3), self.assertRaisesRegex(ValueError, "would keep 5 files .* at most 3"):
            graph_contract.convert(self.root, manifest, keep=["pkg/ops", "pkg/_util.py"])
        # The report names the kept files one by one up to a bound of its own and counts the rest; the manifest's
        # list holds them all. (While a manifest kept 2,000 files at most, the report could not be longer.)
        result, report = graph_contract.convert(self.root, manifest, keep=["pkg/ops", "pkg/_util.py"])
        self.assertEqual((len(report["carried"]["files"]), "files_not_listed" in report["carried"]), (5, False))
        with patch.object(graph_contract, "CARRIED_LISTED", 2):
            result, report = graph_contract.convert(self.root, manifest, keep=["pkg/ops", "pkg/_util.py"])
        self.assertEqual((len(result["carry"]), [item["path"] for item in report["carried"]["files"]],
                          report["carried"]["files_not_listed"]), (5, ["pkg/_util.py", "pkg/ops/bind.cpp"], 3))


class ExportTests(unittest.TestCase):
    """The ways a package exports names, read without running it."""
    FILES = {
        "lib/__init__.py": ("from .impl import *\nfrom . import core\nfrom .core import Engine as Motor\nfrom .fetch import fetch\n"
                            "try:\n    from .fast import speed\nexcept ImportError:\n    speed = None\n"
                            "if True:\n    LIMIT = 3\n__all__ = ['run', 'core', 'Motor', 'speed', 'LIMIT', 'ghost', 'fetch']\n"),
        "lib/fetch.py": "def fetch(url):\n    return url\n",
        "lib/all/__init__.py": ("import os\nfrom ..core import Engine\nfrom .part import *\n\n\ndef build():\n    return 1\n\n\n"
                                "_private = 1\n__all__ = [name for name in globals() if not name.startswith('_')]\n"),
        "lib/all/part.py": "def piece():\n    return 1\n\n\ndef _hidden():\n    return 2\n",
        # Modules that star-import each other in a circle: a name one of them gets from outside it is still found.
        "lib/all/ring_a.py": "from .ring_b import *\nfrom .ring_c import *\n",
        "lib/all/ring_b.py": "from .ring_a import *\n",
        "lib/all/ring_c.py": "def spin():\n    return 1\n",
        "tests/test_ring.py": "from lib.all.ring_b import spin\nfrom lib.all.ring_a import spin as again\n\n\ndef test_spin():\n    assert spin() == again()\n",
        "lib/impl.py": "__all__ = ['run']\n\n\ndef run(job, *, retries=2):\n    return job\n\n\ndef hidden():\n    return 1\n",
        "lib/core.py": "class Engine:\n    def start(self):\n        return 1\n",
        "lib/fast.py": "def speed(value: float) -> float:\n    return value\n",
        "lib/plain.py": "from .core import Engine\nfrom json import dumps\n\n\ndef local():\n    return 1\n",
        "tests/test_plain.py": ("from lib.plain import Engine, dumps, local\nimport lib\n\n\ndef test_it():\n"
                                "    assert local() == 1 and lib.core.Engine().start() == 1\n"),
        "tests/test_whole.py": "def test_nothing():\n    assert True\n",
        "lib/_secret.py": "def value():\n    return 1\n",
        "tests/test_secret.py": "import lib\n\n\ndef test_secret():\n    assert lib._secret.value() == 1\n",
    }
    MANIFEST = {"schema_version": 1, "name": "Lib", "goal": "Run jobs.", "capabilities": [
        {"id": "api", "label": "Interface", "required": True,
         "paths": ["lib/__init__.py", "lib/impl.py", "lib/plain.py", "lib/_secret.py", "lib/fetch.py"]},
        {"id": "engine", "label": "Engine", "paths": ["lib/core.py", "lib/fast.py"]},
        {"id": "whole", "label": "Everything", "paths": ["lib/all"]}],
        "checks": [{"name": "plain", "argv": ["python", "-m", "pytest", "tests/test_plain.py"], "capabilities": ["api"]},
                   {"name": "secret", "argv": ["python", "-m", "pytest", "tests/test_secret.py"], "capabilities": ["api"]},
                   {"name": "everything", "argv": ["python", "-m", "pytest"], "capabilities": ["engine"]}]}

    def test_re_exports_star_imports_and_guarded_names_are_followed(self):
        with tempfile.TemporaryDirectory(prefix="nanolize-exports-") as base:
            root = repository(base, self.FILES)
            manifest, report = graph_contract.convert(root, self.MANIFEST)
        entries = {node["id"]: node.get("interface", []) for node in manifest["capabilities"]}
        self.assertEqual(entries["api"], [
            "Public callable lib.run(job, *, retries=2)", "Public name lib.LIMIT",
            # A function a package exports under the name of the module that defines it is the function.
            "Public callable lib.fetch(url)", "Public callable lib.impl.run(job, *, retries=2)",
            "Public name lib.plain.dumps", "Public callable lib.plain.local()"])
        # Defined in the engine's files, so they are the engine's; a module of the project is no entry itself
        # (lib.core is listed in __all__), but what a test reads from a module without __all__ is.
        self.assertEqual(entries["engine"], [
            "Public class lib.Motor", "Public callable lib.Motor.start(self)", "Public callable lib.speed(value: float) -> float",
            "Public class lib.all.Engine", "Public callable lib.all.Engine.start(self)",
            "Public class lib.core.Engine", "Public callable lib.core.Engine.start(self)",
            "Public class lib.plain.Engine", "Public callable lib.plain.Engine.start(self)"])
        self.assertEqual(report["unresolved_exports"], ["lib.ghost"])
        # A computed __all__: every public name the package defines or imports from the project (not os).
        self.assertEqual(entries["whole"], ["Public callable lib.all.build()", "Public callable lib.all.piece()",
                                            "Public callable lib.all.ring_a.spin()", "Public callable lib.all.ring_b.spin()"])
        self.assertIn("Public class lib.all.Engine", entries["engine"])
        # A private module's name stays outside the contract, also where a test reaches it by attribute: that
        # check goes. The one whose command names no test file stays, and is listed as not looked at.
        self.assertEqual((report["checks_left_out"], [check["name"] for check in manifest["checks"]],
                          report["checks_not_inspected"]),
                         ({"secret": ["lib._secret", "lib._secret.value"]}, ["plain", "everything"], ["everything"]))


class ManifestTests(Project):
    def test_a_manifest_that_declares_nothing_reads_as_it_always_did(self):
        plan = self.plan(MANIFEST)
        self.assertFalse(graph_contract.enabled(plan["manifest"]))
        self.assertNotIn("knowledge", plan["manifest"])
        self.assertFalse(any("surface" in node for node in plan["manifest"]["capabilities"]))
        body = rewrite.contract(plan)
        self.assertNotIn("external_contract", body)
        self.assertEqual(body["rewrite_policy"], rewrite_policy.rewrite_policy())
        self.assertFalse(any("surface" in node for node in knowledge.compile_knowledge(plan)["capabilities"]))

    def test_a_capability_is_external_with_entries_and_internal_without(self):
        manifest = self.plan()["manifest"]
        self.assertEqual({node["id"]: node["surface"] for node in manifest["capabilities"]},
                         {"app": "internal", "core": "external", "util": "external", "report": "external"})
        self.assertEqual(graph_contract.internal(manifest), ["app"])
        for change, message in (({"surface": "external", "interface": []}, "lists its interface"),
                                ({"surface": "internal"}, "lists no interface"),
                                ({"surface": "public"}, "external or internal"),
                                ({"interface": [READ, READ]}, "twice"),
                                ({"interface": ["def read(config):\n    return 1"]}, "implementation-like"),
                                ({"interface": [""]}, "nonempty"), ({"interface": "pkg.read"}, "list")):
            broken = copy.deepcopy(self.graph)
            self.node("core", broken).update(change)
            with self.assertRaisesRegex(ValueError, message, msg=repr(change)):
                self.plan(broken)

    def test_its_knowledge_is_what_the_graph_states(self):
        plan = self.plan()
        library = plan["manifest"]["knowledge"]
        by_kind = {}
        for item in library["contracts"]:
            by_kind.setdefault(item["kind"], []).append(item["statement"])
        self.assertEqual(sorted(by_kind), ["behavior", "interface"])  # and no "unknown": the rest is the author's
        self.assertEqual(sorted(by_kind["interface"]), sorted(entry for node in self.graph["capabilities"]
                                                              for entry in node.get("interface", [])))
        self.assertIn("Reads a setting with a default.", by_kind["behavior"])
        again = self.plan(plan["manifest"])  # the normalized manifest, its derived library included
        self.assertEqual(again["manifest_sha256"], plan["manifest_sha256"])
        package = knowledge.compile_knowledge(plan)
        self.assertEqual({node["id"]: node["surface"] for node in package["capabilities"]},
                         {"app": "internal", "core": "external", "util": "external", "report": "external"})
        self.assertEqual(package["rewrite_policy"], rewrite_policy.rewrite_policy(graph=True))
        written = knowledge.write_knowledge_package(package, self.base / "knowledge")
        self.assertEqual(knowledge.read_knowledge_package(written["output_dir"]), package)
        self.assertIn("Three things fix names and signatures: the external contract;",
                      (self.base / "knowledge" / "overview.md").read_text())

    def test_the_policy_names_what_fixes_names_beside_the_external_contract(self):
        # A job tells an author to keep names that code it does not write uses, whatever kind of manifest it has:
        # the names other calls write against (reference.json relied_on, in a job bound to a structure index:
        # the scopes of one layer are written side by side, each without the other's drafts) and what an original
        # file the job keeps uses (carried_files). Before, the graph wording of the policy said beside both that
        # only the external contract fixes names, the contract's note that every other name is the author's
        # choice, and the controller's guide never to ask an author for an internal name.
        policy = {item["id"]: item["requirement"] for item in rewrite_policy.rewrite_policy(graph=True)["requirements"]}
        for requirement in ("own_implementation", "functional_contracts"):
            self.assertNotIn("Only the external contract fixes names", policy[requirement])
            for named in (".nanolize-rewrite/reference.json", "relied_on", "contract.json carried_files"):
                self.assertIn(named, policy[requirement], requirement)
        note = prompts.text("author.contract.external_contract")
        for named in ("relied_on", "carried_files"):
            self.assertIn(named, note)
            self.assertIn(named, prompts.text("author.contract.instructions"))
        self.assertIn("under names of your choosing within the same bounds", note)
        # The two notes of the index say the same of a job with an external contract, each from its side.
        self.assertIn("A job with an external contract fixes these names beside the contract's entries",
                      prompts.text("author.source_reference.relied_on"))
        self.assertIn("(relied_on in its own index), in a job with an external contract too",
                      prompts.text("author.source_reference.not_lent"))
        guide = prompts.text("controller.guide")
        self.assertNotIn("Only the entries under an external capability's interface fix names", guide)
        self.assertIn("Never ask an author to restore the original's file layout, class hierarchy or internal names, "
                      "with one exception, which each author is told itself", guide)
        self.assertIn("lists such names under relied_on", guide)

    def test_a_library_with_anything_but_what_the_graph_states_is_refused(self):
        manifest = self.plan()["manifest"]
        inventory = {"id": "inventory-1", "capabilities": ["core"], "kind": "interface", "status": "reviewed",
                     "evidence_ids": [], "statement": "Public callable pkg.core.internal_helper(value)", "details": {}}
        # A record under a fact's id is one more record the graph does not state.
        for record in (inventory, {**inventory, "id": "fact.0000000000000000.1", "kind": "behavior",
                                   "statement": "A missing key gives the default."}):
            detailed = copy.deepcopy(manifest)
            detailed["knowledge"]["contracts"].append(record)
            with self.assertRaisesRegex(ValueError, "what its graph states, nothing else", msg=str(record)):
                self.plan(detailed)
        # A fact of a test, as an earlier version wrote it into the library (which checks and tests it came
        # from): this version has none, and says whose the manifest is instead of reading it.
        for more in ({"tested_by": []}, {"tested_by": ["core tests"], "cases": ["tests/test_core.py::test_read"]},
                     {"cases": []}):
            earlier = copy.deepcopy(manifest)
            earlier["knowledge"]["contracts"].append({
                **inventory, "id": "fact.0000000000000000.1", "kind": "behavior",
                "statement": "A missing key gives the default.", **more})
            with self.assertRaisesRegex(ValueError, "written by an earlier version of nanolize: the knowledge holds "
                                                    "test facts", msg=str(more)):
                self.plan(earlier)
        described = copy.deepcopy(manifest)
        described["knowledge"]["overview"] = "The original keeps its readers in one module and its helpers in another."
        with self.assertRaisesRegex(ValueError, "what its graph states"):
            self.plan(described)
        thinner = copy.deepcopy(manifest)
        thinner["knowledge"]["contracts"] = thinner["knowledge"]["contracts"][1:]
        with self.assertRaisesRegex(ValueError, "what its graph states"):
            self.plan(thinner)
        self.assertEqual(self.plan(manifest)["manifest"]["knowledge"], manifest["knowledge"])  # its own library: kept
        changed = copy.deepcopy(manifest)  # the graph changed: the library is stale, as for any manifest
        self.node("core", changed)["interface"].append("Public name pkg.VERSION")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.plan(changed)

    def test_the_author_reads_the_contract_and_what_it_means(self):
        plan = self.plan()
        body = rewrite.contract(plan)
        nodes = {node["id"]: node for node in body["capabilities"]}
        self.assertEqual((nodes["core"]["surface"], nodes["core"]["interface"][0], nodes["app"]["surface"],
                          nodes["app"]["interface"]), ("external", READ, "internal", []))
        note = prompts.text("author.contract.external_contract")
        self.assertEqual(body["external_contract"], {"note": note})
        wording = {item["id"]: item["requirement"] for item in body["rewrite_policy"]["requirements"]}
        legacy = {item["id"]: item["requirement"] for item in rewrite_policy.rewrite_policy()["requirements"]}
        self.assertEqual(sorted(key for key in wording if wording[key] != legacy[key]),
                         ["functional_contracts", "own_implementation", "type_annotations"])
        self.assertIn(wording["type_annotations"], body["instructions"])
        rewrite.make_workspace(self.base / "authoring", plan)
        paths = rewrite.runner_paths(self.base / "authoring")
        prompt = rewrite.runner_prompt(paths)
        self.assertIn(note, prompt)
        self.assertIn(wording["own_implementation"], prompt)
        self.assertNotIn(legacy["own_implementation"], prompt)
        rewrite.make_workspace(self.base / "legacy", self.plan(MANIFEST))
        self.assertNotIn(note, rewrite.runner_prompt(rewrite.runner_paths(self.base / "legacy")))
        self.assertEqual(rewrite.runner_prompt(rewrite.runner_paths(self.base / "legacy")),
                         rewrite.author_prompt(str(self.base / "legacy"), rewrite.runner_paths(self.base / "legacy")["plan_path"]))

    def test_feedback_reports_no_signature_changes_for_such_a_job(self):
        report = {"checks": [], "issues": [], "budget_status": "unmet", "actual_size": {"total_tokens": 1, "complete": True},
                  "contract_validation": {"signature_changes_by_capability": [{"capability": "core", "changed": 2}]}}
        legacy = rewrite.safe_feedback(self.plan(MANIFEST), report, 0, True, {})
        told = rewrite.safe_feedback(self.plan(), report, 0, True, {})
        self.assertIn("signature_changes", legacy)
        self.assertNotIn("signature_changes", told)
        self.assertEqual(told["rewrite_policy"], rewrite_policy.rewrite_policy(graph=True))

    def test_leaves_without_a_check_wait_for_the_test_design(self):
        plan, policy = self.plan(), validate_policy({**POLICY, "test_template": TEMPLATE})
        audit = execution_readiness.audit_execution_readiness(self.root, plan, policy=policy)
        self.assertEqual((audit["status"], audit["coverage"]["uncovered_source_leaves"]), ("ready", ["util"]))
        # Where no test can be designed (no policy, design off, no command for a test file), it blocks as ever.
        for unable in (None, validate_policy({**POLICY, "test_template": TEMPLATE, "design": False})):
            audit = execution_readiness.audit_execution_readiness(self.root, plan, policy=unable)
            self.assertEqual((audit["status"], [issue["code"] for issue in audit["issues"]]),
                             ("blocked", ["behavior_output_contract_missing", "selected_leaf_checks_missing"]))
        # The kept pytest checks show how a test file runs: no template is needed then.
        self.assertEqual(execution_readiness.audit_execution_readiness(
            self.root, plan, policy=validate_policy(POLICY))["status"], "ready")
        legacy = copy.deepcopy(MANIFEST)
        legacy["checks"] = legacy["checks"][:1] + legacy["checks"][2:]
        blocked = execution_readiness.audit_execution_readiness(self.root, self.plan(legacy))
        self.assertIn("selected_leaf_checks_missing", {issue["code"] for issue in blocked["issues"]})
        # An internal leaf needs no test of its own: it is listed as exempted, with why.
        inner = copy.deepcopy(self.graph)
        self.node("util", inner).pop("interface")
        self.node("util", inner)["surface"] = "internal"
        plan = self.plan(inner)
        audit = execution_readiness.audit_execution_readiness(self.root, plan, policy=policy)
        self.assertEqual((audit["coverage"]["uncovered_source_leaves"], audit["coverage"]["exempted_source_leaves"]),
                         ([], ["util"]))
        self.assertEqual(plan["unverified_capabilities"], [])  # verified through the external contract
        validity = {"policy": validate_policy(POLICY), "checks": {}, "matrix": {}}
        coverage = leaf_coverage(plan, validity)
        self.assertEqual((coverage["exempted"], "util" in coverage["missing"]), (["util"], False))
        self.assertIn(graph_contract.INTERNAL_REASON, json.dumps(coverage["warnings"]))

    def test_every_part_of_a_large_group_is_told_its_external_contract_and_implements_what_its_files_define(self):
        # Before: the entries were dealt out to the parts in runs, in the order the graph lists them, which says
        # nothing of the files a part owns, while every part was lent the whole group's files. In a measured
        # run the author of part 1 of 3 wrote the whole group, and the calls for parts 2 and 3 changed nothing.
        graph = copy.deepcopy(self.graph)
        self.node("core", graph)["interface"].append("Program pkg/core.py: command-line options --key")
        plan = self.plan(graph)
        stated = {item["id"]: item["statement"] for item in plan["manifest"]["knowledge"]["contracts"]
                  if item["kind"] == "interface" and item["capabilities"] == ["core"]}
        with patch.object(scopes, "MAX_TOKENS", 1):  # every file its own part
            parts = [scope for scope in scopes.partition(plan) if scope["capabilities"] == ["core"]]
            briefs = [scopes.brief(plan, ["core"], scope["id"]) for scope in parts]
        self.assertEqual([(scope["part"], scope["parts"]) for scope in parts], [(1, 2), (2, 2)])
        told = [[stated[key] for key in brief["knowledge_ids"] if key in stated] for brief in briefs]
        # Every part is told every entry: which of them it implements is said by its files, not by a share.
        entries = self.node("core", graph)["interface"]
        self.assertEqual([sorted(items) for items in told], [sorted(entries)] * 2)
        behavior = [item["id"] for item in plan["manifest"]["knowledge"]["contracts"]
                    if item["kind"] == "behavior" and item["capabilities"] == ["core"]]
        self.assertTrue(all(set(behavior) <= set(brief["knowledge_ids"]) for brief in briefs))
        self.assertEqual(briefs[1]["rule"], scopes.rule({"part": 2, "parts": 2}, True))
        self.assertTrue(briefs[1]["rule"].startswith("These capabilities are too large for one session and are divided by "
                                                     "their original files; this call is part 2 of 2."))
        for said in ("reference.json names under part", "external contract entries of these capabilities that they define",
                     "the calls for the other parts write what those implement", "not even a placeholder"):
            self.assertIn(said, briefs[1]["rule"])
        whole = scopes.brief(plan, ["report"])
        self.assertEqual(whole["rule"], prompts.text("author.scope.rule"))
        # A group whose capabilities have no entry of their own: the same division, said without entries.
        inner = copy.deepcopy(graph)
        self.node("core", inner).pop("interface")
        self.node("core", inner)["surface"] = "internal"
        plan = self.plan(inner)
        with patch.object(scopes, "MAX_TOKENS", 1):
            part = next(scope for scope in scopes.partition(plan) if scope["capabilities"] == ["core"])
            told = scopes.brief(plan, ["core"], part["id"])["rule"]
            self.assertEqual(told, scopes.rule({"part": 1, "parts": 2}, True, internal=True))
            self.assertIn("this call is part 1 of 2, and the capabilities have no external contract entry of their own", told)
            self.assertIn(prompts.text("author.scope.part_rule.others"), told)


class PinnedCheckTests(Project):
    """A check the test design kept as pinned stands for no evidence about anything but its own passing."""
    PINNED = {"name": "contract-core-1", "role": "contract", "pinned": True, "capabilities": ["core"],
              "test_nodes": ["tests/test_core.py"], "inputs": ["tests/test_core.py"],
              "argv": ["python", "-m", "pytest", "tests/test_core.py", "--junitxml={junit_path}"]}

    def observed(self, checks):
        """The comparison's capability results and ledger for a graph whose internal leaf util is reached
        through core alone, with ``checks`` as its only checks, all of them passing on the candidate."""
        from nanolize import capability_verification as scoped
        from nanolize.obligations import build_obligation_ledger
        graph = copy.deepcopy(self.graph)
        self.node("util", graph).pop("interface")
        self.node("util", graph)["surface"] = "internal"
        self.node("core", graph)["depends_on"] = ["util"]
        graph["checks"] = checks
        plan = self.plan(graph)
        records = [{"name": check["name"], "capabilities": check["capabilities"], "scope": "retained", "status": "passed",
                    "baseline": {"status": "passed"}, "current": {"status": "passed"}} for check in plan["manifest"]["checks"]]
        results = scoped._capability_results(plan, records, [])
        ledger = build_obligation_ledger({"operation": "capability_verification", "plan": plan, "status": "checks_passed",
                                          "checks": records, "capability_results": results})
        return (plan["unverified_capabilities"], {item["id"]: item["status"] for item in results},
                {item["capability"]: (item["status"], [(found["kind"], found["status"]) for found in item["obligations"]])
                 for item in ledger["records"]}, ledger["summary"]["verified"])

    def test_a_pinned_check_verifies_no_internal_capability_its_leaf_reaches(self):
        # With no check for core, the internal util it depends on is unverified. A pinned check of core
        # that passes changes nothing of that: no knockout showed that it depends on core, let alone on util.
        without = self.observed([])
        unverified, results, ledger, verified = self.observed([self.PINNED])
        self.assertEqual((unverified, results["util"], ledger["util"], verified),
                         (["core", "report"], "unverified", ("unknown", [("external_contract", "unknown")]), 0))
        self.assertEqual((results["util"], ledger["util"], verified), (without[1]["util"], without[2]["util"], without[3]))
        self.assertEqual((results["core"], ledger["core"][0]), ("unverified", "partial"))
        # The same check without the mark is a check of core, and util holds through it.
        _, results, ledger, _ = self.observed([{key: value for key, value in self.PINNED.items() if key != "pinned"}])
        self.assertEqual((results["util"], ledger["util"]), ("passed", ("verified", [("external_contract", "verified")])))

    def test_a_pinned_check_names_its_leaf_and_a_conversion_counts_it_as_no_check(self):
        with self.assertRaisesRegex(ValueError, "pinned is true on a contract check with its test file and its leaf"):
            self.plan({**self.graph, "checks": [{**self.PINNED, "capabilities": []}]})
        # util has no check of its own in the converted manifest; a pinned one does not make it one that has.
        again = {**self.graph, "checks": [*self.graph["checks"], {**self.PINNED, "name": "contract-util-1", "capabilities": ["util"]}]}
        self.assertEqual(self.report["external_capabilities_without_check"], ["util"])
        self.assertEqual(graph_contract.convert(self.root, again)[1]["external_capabilities_without_check"], ["util"])


class DesignTests(design_fixture.LeafTestDesignTests):
    """The design fixture's project (core.run, extra.export) as a graph-contract manifest."""

    def setUp(self):
        super().setUp()
        graph = {key: value for key, value in self.manifest.items() if key != "knowledge"}
        graph["capabilities"] = [dict(node) for node in graph["capabilities"]]
        next(node for node in graph["capabilities"] if node["id"] == "extra")["interface"] = ["Public callable extra.export(value)"]
        next(node for node in graph["capabilities"] if node["id"] == "core")["surface"] = "internal"
        self.manifest = graph

    def proposals(self, tests):
        script = ("import json, re, sys\npayload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
                  "open(sys.argv[2], 'a').write(json.dumps(payload) + '\\n')\n"
                  "tests = [{'path': payload['directory'] + name, 'content': content, 'features': [], 'knowledge_ids': []}\n"
                  "         for name, content in " + repr(tests) + ".items()]\n"
                  "open(sys.argv[1], 'w').write(json.dumps({'tests': tests}))\n")
        (self.root.parent / "designer.py").write_text(script)
        return [sys.executable, "-B", str(self.root.parent / "designer.py"), "{result_path}", str(self.log)]

    def run_design(self, tests):
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        plan = capabilities.plan_capabilities(tree, self.manifest, excluded=[])
        runner = effort_runner.normalize_runner_config({"runner_argv": self.proposals(tests)})
        with patch.object(leaf_test_design, "_run", wraps=leaf_test_design._run) as ran:
            result = leaf_test_design.design_tests(tree, base, plan, ["extra"], validate_policy(POLICY),
                                                   leaf_test_design._template(self.template), directory, identity,
                                                   runner, None, 1, time.time() + 600)
        self.workspace = ran.call_args_list[0][0][5] / "workspace"  # the designer's own copy of the tree
        return result, ran.call_args_list[0][0][2]

    def test_a_designed_test_enters_through_the_external_contract(self):
        inside = design_fixture.GOOD
        outside = "import extra\nimport core\n\n\ndef test_run():\n    assert extra.export(1) == '2' and core.run(1) == 2\n"
        (accepted, rejected, _, _), prompt = self.run_design({"test_inside.py": inside, "test_outside.py": outside})
        self.assertEqual([test["path"].rsplit("/", 1)[1] for test in accepted], ["test_inside.py"])
        self.assertEqual([(item["path"].rsplit("/", 1)[1], item["reasons"]) for item in rejected],
                         [("test_outside.py", ["outside_external_contract", "not in the external contract: core, core.run"])])
        payload = json.loads(self.log.read_text().splitlines()[0])
        # The leaf's own names in full, the contract by module, and every name in a file of the workspace.
        self.assertEqual((payload["leaf_external_names"], payload["external_names"], payload["external_names_file"]),
                         (["extra.export"], {"extra": ["export"]}, ".nanolize/external-names.txt"))
        self.assertEqual((self.workspace / payload["external_names_file"]).read_text(), "extra.export\n")
        self.assertIn({"kind": "interface", "statement": "Public callable extra.export(value)"},
                      [{key: item[key] for key in ("kind", "statement")} for item in payload["knowledge"]])
        self.assertIn(prompts.text("test_designer.external_contract"), prompt)

    # A leaf whose public behavior is a table its module builds while it is imported: knocking its
    # functions out changes nothing a test of the table reads.
    CODES = "TABLE = {}\n\n\ndef _fill():\n    for name, code in (('ok', 200), ('early_hints', 103)):\n        TABLE[name] = code\n\n\n_fill()\n"
    TABLE_TEST = "import codes\n\n\ndef test_table():\n    assert codes.TABLE['ok'] == 200 and codes.TABLE['early_hints'] == 103\n"

    def table_design(self, tests, reviewer=None, targets=("codes",)):
        """design_tests for a project with the leaf codes (CODES), asked for ``targets`` in one round;
        ``reviewer``: None, or the word in a path that the reviewer vetoes."""
        (self.root / "codes.py").write_text(self.CODES)
        subprocess.run(["git", "add", "codes.py"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "codes"],
                       cwd=self.root, check=True)
        self.manifest["capabilities"].append({"id": "codes", "label": "Codes", "parent": "app", "paths": ["codes.py"],
                                              "interface": ["Public name codes.TABLE"]})
        (self.root.parent / "reviewer.py").write_text(
            "import json, sys\npayload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
            "open(sys.argv[1], 'w').write(json.dumps({'verdicts': [{'path': test['path'], 'accept': sys.argv[2] not in test['path'],\n"
            "    'reason': 'one assertion is wrong'} for test in payload['tests']]}))\n")
        config = effort_runner.normalize_runner_config
        _, base, directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, base, directory / "tree")
        self.designed = capabilities.plan_capabilities(self.tree, self.manifest, excluded=[])
        return leaf_test_design.design_tests(
            self.tree, base, self.designed, list(targets), validate_policy(POLICY), leaf_test_design._template(self.template),
            directory, identity, config({"runner_argv": self.proposals(tests)}),
            reviewer and config({"run_timeout": 60, "runner_argv": [
                sys.executable, "-B", str(self.root.parent / "reviewer.py"), "{result_path}", reviewer]}),
            1, time.time() + 600)

    # A designer that answers by leaf and by how often the leaf was asked ({leaf: [{file: content}, ...]}, nothing
    # once the list ends; "fail" exits nonzero), and a reviewer whose n-th review vetoes the paths with the n-th word.
    DESIGNER = (
        "import json, re, sys\nspec = json.loads(open(sys.argv[3]).read())\n"
        "payload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
        "try:\n    seen = [json.loads(line) for line in open(sys.argv[2]).read().splitlines()]\n"
        "except FileNotFoundError:\n    seen = []\n"
        "leaf = payload['leaf']['id']\nasked = sum(item['leaf']['id'] == leaf for item in seen)\n"
        "open(sys.argv[2], 'a').write(json.dumps(payload) + '\\n')\n"
        "tests = spec.get(leaf, [])[asked] if asked < len(spec.get(leaf, [])) else {}\n"
        "if tests == 'fail':\n    sys.exit(3)\n"
        "open(sys.argv[1], 'w').write(json.dumps({'tests': [\n"
        "    {'path': payload['directory'] + name, 'content': content, 'features': [], 'knowledge_ids': []}\n"
        "    for name, content in tests.items()]}))\n")
    REVIEWER = (
        "import json, sys\npayload = next(json.loads(line) for line in sys.stdin.read().splitlines() if line.startswith('{'))\n"
        "try:\n    seen = open(sys.argv[2]).read().splitlines()\nexcept FileNotFoundError:\n    seen = []\n"
        "open(sys.argv[2], 'a').write(json.dumps(payload) + '\\n')\n"
        "words = json.loads(sys.argv[3])\nword = words[min(len(seen), len(words) - 1)]\n"
        "open(sys.argv[1], 'w').write(json.dumps({'verdicts': [{'path': test['path'], 'accept': word not in test['path'],\n"
        "    'reason': 'one assertion is wrong'} for test in payload['tests']]}))\n")
    WEAK = "import extra\n\n\ndef test_weak():\n    assert extra\n"
    PRIVATE = "import codes\n\n\ndef test_private():\n    assert codes._fill\n"

    def scripted(self, spec, vetoes=("NOVETO",), targets=("extra", "codes"), rounds=2, deadline=600, start_by=None,
                 after_review=None):
        """design_tests for the project with the leaf codes (CODES) and scripted sessions (DESIGNER, REVIEWER).
        ``after_review``: seconds the clock jumps ahead once a review has run. Returns its result;
        ``self.reviews`` then holds each review's file names and ``self.directory`` the design's records."""
        (self.root / "codes.py").write_text(self.CODES)
        subprocess.run(["git", "add", "codes.py"], cwd=self.root, check=True)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "codes"],
                       cwd=self.root, check=True)
        self.manifest["capabilities"].append({"id": "codes", "label": "Codes", "parent": "app", "paths": ["codes.py"],
                                              "interface": ["Public name codes.TABLE"]})
        base = self.root.parent
        for name, text in (("d.py", self.DESIGNER), ("r.py", self.REVIEWER), ("spec.json", json.dumps(spec))):
            (base / name).write_text(text)
        config = effort_runner.normalize_runner_config
        _, commit, self.directory, identity = leaf_test_design._setup(self.root, "HEAD", self.state, "tests")
        self.tree = leaf_test_design._private_repository(self.root, commit, self.directory / "tree")
        plan = capabilities.plan_capabilities(self.tree, self.manifest, excluded=[])
        shift, run = [0], leaf_test_design._run

        def running(role, *args):
            receipt = run(role, *args)
            if role == "test_reviewer" and after_review is not None:
                shift[0] = after_review
            return receipt
        clock = SimpleNamespace(time=lambda: time.time() + shift[0], monotonic=time.monotonic)
        now = time.time()
        with patch.object(leaf_test_design, "_run", running), patch.object(leaf_test_design, "time", clock):
            result = leaf_test_design.design_tests(
                self.tree, commit, plan, list(targets), validate_policy(POLICY), leaf_test_design._template(self.template),
                self.directory, identity,
                config({"runner_argv": [sys.executable, "-B", str(base / "d.py"), "{result_path}", str(self.log),
                                        str(base / "spec.json")]}),
                vetoes and config({"run_timeout": 60, "runner_argv": [
                    sys.executable, "-B", str(base / "r.py"), "{result_path}", str(base / "r.log"), json.dumps(list(vetoes))]}),
                rounds, now + deadline, None if start_by is None else now + start_by)
        self.reviews = [[test["path"].rsplit("/", 1)[1] for test in json.loads(line)["tests"]]
                        for line in ((base / "r.log").read_text().splitlines() if (base / "r.log").exists() else [])]
        return result

    @staticmethod
    def told(result):
        """A design's result in short: (file, whether pinned) of what it kept, (round, file, first reason) of what it refused."""
        accepted, rejected, _, _ = result
        return ([(test["path"].rsplit("/", 1)[1], bool(test.get("pinned"))) for test in accepted],
                [(item["round"], item["path"].rsplit("/", 1)[1], item["reasons"][0]) for item in rejected])

    def test_a_later_round_that_answers_with_no_file_leaves_a_leaf_its_survivors(self):
        # Round 1's table test survives; round 2 answers with nothing. Nothing replaced what round 1
        # showed, so that is what the review is offered: before, no review ran and the facts were lost.
        result = self.scripted({"codes": [{"test_table.py": self.TABLE_TEST}, {}]}, targets=("codes",))
        self.assertEqual((self.told(result), self.reviews), (([("test_table.py", True)], []), [["test_table.py"]]))

    def test_a_later_round_whose_files_are_refused_before_they_run_leaves_a_leaf_its_survivors(self):
        result = self.scripted({"codes": [{"test_table.py": self.TABLE_TEST}, {"test_private.py": self.PRIVATE}]},
                               targets=("codes",))
        self.assertEqual((self.told(result), self.reviews),
                         (([("test_table.py", True)], [(2, "test_private.py", "private_name")]), [["test_table.py"]]))

    # A valid test for extra in round 1; the table test of codes survives in round 2 and the review pins it.
    MIXED = {"extra": [{"test_export.py": design_fixture.GOOD}],
             "codes": [{"test_private.py": PRIVATE}, {"test_table.py": TABLE_TEST}]}

    def confirming(self, spec, answer, **options):
        """self.scripted(spec) with the runs after the rounds (label "final") answered by ``answer(tests)``;
        returns the result in short (told) and the files each of those runs was given."""
        trial, final = leaf_test_design._trial, []

        def trying(tree, manifest, tests, policy, output, label, deadline, **selection):
            if label != "final":
                return trial(tree, manifest, tests, policy, output, label, deadline, **selection)
            final.append([test["path"].rsplit("/", 1)[1] for test in tests])
            return answer(tests)
        with patch.object(leaf_test_design, "_trial", trying):
            return self.told(self.scripted(spec, **options)), final

    def test_confirming_a_pinned_test_never_tries_or_drops_a_valid_one(self):
        # No file was dropped beside extra's valid test, so no run of it is due. The run that confirms the
        # pinned file could assess nothing (the design's end was a second away): it tried the valid test too,
        # and the leaf that had a valid test ended without any.
        nothing = lambda tests: ([], [leaf_test_design._rejection("final", test, ["knockout_not_assessed"]) for test in tests], [])
        told, final = self.confirming(self.MIXED, nothing)
        self.assertEqual((told, final), (([("test_export.py", False)], [(1, "test_private.py", "private_name"),
                                                                       ("final", "test_table.py", "knockout_not_assessed")]),
                                         [["test_table.py"]]))

    def test_a_pinned_test_that_is_killed_when_it_runs_again_stays_pinned(self):
        # It survived the same knockout minutes before and was reviewed as a test without that evidence: one
        # run that says otherwise does not make it a valid test, and it is not dropped for it either.
        told, final = self.confirming(self.MIXED, lambda tests: (list(tests), [], []))
        self.assertEqual((told, final), (([("test_export.py", False), ("test_table.py", True)],
                                          [(1, "test_private.py", "private_name")]), [["test_table.py"]]))

    # One round for extra: a valid file and one that only survives.
    PAIR = {"test_export.py": design_fixture.GOOD, "test_weak.py": WEAK}

    def test_the_survivors_of_a_leaf_whose_valid_test_is_vetoed_are_reviewed_in_the_same_review(self):
        # The review vetoes the valid file and it is too late for another round. The leaf's other file was
        # never shown to a reviewer, because the leaf had an accepted test when the review began.
        result = self.scripted({"extra": [self.PAIR]}, vetoes=("export",), targets=("extra",), rounds=1,
                               deadline=3000, start_by=600, after_review=900)
        self.assertEqual((self.told(result), self.reviews, result[2]),
                         (([("test_weak.py", True)], [("review", "test_export.py", "reviewer_veto")]),
                          [["test_export.py", "test_weak.py"]],
                          [{"round": 2, "capability": "extra", "status": "design_deadline"}]))

    def test_a_leaf_that_gets_a_valid_test_after_a_veto_keeps_no_pinned_one(self):
        # The veto of a valid file goes back to the designer although the review accepted the leaf's other
        # file: a valid test is worth more than a pinned one, and with one the leaf keeps nothing pinned.
        result = self.scripted({"extra": [self.PAIR, {"test_fixed.py": design_fixture.GOOD}]}, vetoes=("export", "NOVETO"),
                               targets=("extra",), rounds=1)
        self.assertEqual((self.told(result), self.reviews),
                         (([("test_fixed.py", False)], [(1, "test_weak.py", "no_behavioral_knockout_failure"),
                                                        ("review", "test_export.py", "reviewer_veto")]),
                          [["test_export.py", "test_weak.py"], ["test_fixed.py"]]))

    def test_the_reviewed_survivors_of_a_leaf_whose_valid_test_the_last_run_drops_are_kept(self):
        # The valid file ran beside the one that was dropped, so it runs again, and fails alone.
        def answer(tests):
            if any(test["path"].endswith("test_export.py") for test in tests):
                return [], [leaf_test_design._rejection("final", test, ["not_passing_on_original"]) for test in tests], []
            return [], [leaf_test_design._rejection("final", test, ["no_behavioral_knockout_failure"]) for test in tests], list(tests)
        told, final = self.confirming({"extra": [self.PAIR]}, answer, targets=("extra",), rounds=1)
        self.assertEqual((told, final, self.reviews),
                         (([("test_weak.py", True)], [("final", "test_export.py", "not_passing_on_original")]),
                          [["test_export.py"], ["test_weak.py"]], [["test_export.py", "test_weak.py"]]))

    def test_a_reviewed_test_that_survives_its_knockout_is_kept_as_pinned_and_covers_nothing(self):
        accepted, rejected, failures, head = self.table_design({"test_table.py": self.TABLE_TEST}, reviewer="veto")
        path = "tests/nanolize_contracts/codes/test_table.py"
        self.assertEqual(([(test["path"], test.get("pinned"), test["check"].get("pinned")) for test in accepted],
                          rejected, failures), ([(path, True, True)], [], []))
        self.assertEqual(subprocess.check_output(["git", "show", head + ":" + path], cwd=self.tree, text=True),
                         self.TABLE_TEST)
        # The check joins the manifest, with nothing written about it; the leaf has no check of its own for all that.
        manifest = leaf_test_design._with_tests(self.designed["manifest"], accepted, self.tree)
        plan = capabilities.plan_capabilities(self.tree, manifest, excluded=[])
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == accepted[0]["check"]["name"])
        self.assertEqual((check["role"], check["capabilities"], check["pinned"]), ("contract", ["codes"], True))
        self.assertEqual((accepted[0]["names"], "knowledge_ids" in check), (["test_table"], False))
        self.assertEqual(manifest["knowledge"], self.designed["manifest"]["knowledge"])
        self.assertIn("codes", plan["unverified_capabilities"])
        audit = execution_readiness.audit_execution_readiness(self.tree, plan, policy=validate_policy(POLICY))
        self.assertEqual((audit["coverage"]["leaf_checks"]["codes"], "codes" in audit["coverage"]["uncovered_source_leaves"],
                          check["name"] in audit["coverage"]["usable_checks"],
                          check["name"] in audit["coverage"]["output_contract_checks"]), ([], True, True, False))
        # Whatever a later knockout shows of it, it is no valid test, and the reason is its own.
        for pair in ({"outcome": "survived"}, {"outcome": "killed", "kill_kind": "behavior"}):
            validity = {"policy": validate_policy(POLICY), "matrix": {check["name"]: {"codes": pair}}, "checks": {
                check["name"]: {"baseline_passed": True, "stability": "stable", "cases": {"executed": 1, "failed": 0, "errors": 0}}}}
            coverage = leaf_coverage(plan, validity)
            self.assertEqual((coverage["valid_tests"]["codes"], "codes" in coverage["missing"], coverage["why_missing"]["codes"]),
                             ([], True, ["pinned_without_knockout_evidence"]))
        # The ledger: the pinned check is an obligation that passed, the leaf is not verified, and it says why.
        from nanolize.obligations import build_obligation_ledger
        ledger = build_obligation_ledger({
            "operation": "capability_verification", "plan": plan, "status": "checks_passed",
            "checks": [{"name": item["name"], "capabilities": item["capabilities"], "scope": "retained", "status": "passed"}
                       for item in plan["manifest"]["checks"]],
            "capability_results": [{"id": node["id"], "status": "passed"} for node in plan["capabilities"]]})
        record = next(item for item in ledger["records"] if item["capability"] == "codes")
        self.assertEqual((record["status"], [(item["kind"], item["status"], item.get("reason")) for item in record["obligations"]],
                          ledger["summary"]["complete"]),
                         ("partial", [("declared_check", "verified", None),
                                      ("coverage", "unknown", "pinned_without_knockout_evidence")], False))
        # A manifest may not mark any other check so.
        wrong = copy.deepcopy(manifest)
        wrong["checks"][0]["pinned"] = True
        with self.assertRaisesRegex(ValueError, "pinned is true on a contract check"):
            capabilities.plan_capabilities(self.tree, wrong, excluded=[])

    def test_without_a_review_a_surviving_test_stays_rejected(self):
        accepted, rejected, _, _ = self.table_design({"test_table.py": self.TABLE_TEST})
        self.assertEqual((accepted, [(item["round"], item["reasons"]) for item in rejected]),
                         ([], [(1, ["no_behavioral_knockout_failure"])]))

    def test_a_surviving_test_the_reviewer_vetoes_is_never_pinned(self):
        # The veto goes back to the designer once, like the veto of an accepted test; the same file
        # survives and is vetoed again, and stays a rejection.
        accepted, rejected, failures, _ = self.table_design({"test_veto.py": self.TABLE_TEST}, reviewer="veto")
        self.assertEqual((accepted, failures, [(item["round"], item["reasons"][0]) for item in rejected]),
                         ([], [], [(1, "no_behavioral_knockout_failure"), ("review", "reviewer_veto"),
                                   (2, "no_behavioral_knockout_failure"), ("review", "reviewer_veto")]))
        payloads = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([[item["reasons"][0] for item in payload["feedback"]] for payload in payloads],
                         [[], ["no_behavioral_knockout_failure", "reviewer_veto"]])

    def test_a_leaf_with_a_valid_test_keeps_no_pinned_one(self):
        weak = "import extra\n\n\ndef test_weak():\n    assert extra\n"
        accepted, rejected, _, _ = self.table_design({"test_export.py": design_fixture.GOOD, "test_weak.py": weak},
                                                     reviewer="veto", targets=("extra",))
        self.assertEqual(([(test["path"].rsplit("/", 1)[1], test.get("pinned")) for test in accepted],
                          [(item["path"].rsplit("/", 1)[1], item["reasons"]) for item in rejected]),
                         ([("test_export.py", None)], [("test_weak.py", ["no_behavioral_knockout_failure"])]))

    def test_a_manifest_without_a_contract_is_designed_for_as_before(self):
        self.manifest = design_fixture.build_agent_knowledge(self.root, {
            key: ([{k: v for k, v in node.items() if k not in {"surface", "interface"}} for node in value]
                  if key == "capabilities" else value) for key, value in self.manifest.items()})["manifest"]
        outside = "import extra\nimport core\n\n\ndef test_run():\n    assert extra.export(1) == '2' and core.run(1) == 2\n"
        (accepted, rejected, _, _), prompt = self.run_design({"test_outside.py": outside})
        self.assertEqual(([test["path"].rsplit("/", 1)[1] for test in accepted], rejected), (["test_outside.py"], []))
        self.assertFalse({"external_names", "leaf_external_names", "external_names_file"}
                         & set(json.loads(self.log.read_text().splitlines()[0])))
        self.assertFalse((self.workspace / leaf_test_design.EXTERNAL_NAMES_FILE).exists())  # no list of names for it
        self.assertNotIn(prompts.text("test_designer.external_contract"), prompt)

    def test_a_designer_is_shown_its_own_names_in_full_and_the_others_without_members(self):
        external = ["pkg.box.Box", "pkg.box.Box.area", "pkg.box.Box.scale", "pkg.box.pair", "pkg.io.load",
                    "pkg.io.Reader.read", "top.VERSION"]
        # A class stands for its members (as outside judges a test's names); a member whose class is
        # not listed stays, under what holds it.
        self.assertEqual(graph_contract.overview(external),
                         {"pkg.box": ["Box", "pair"], "pkg.io": ["load"], "pkg.io.Reader": ["read"], "top": ["VERSION"]})
        self.assertEqual(graph_contract.overview(external, 2), {"pkg.box": ["Box", "pair"]})
        for name in external:  # every name the overview leaves out is covered through one it shows
            self.assertEqual(graph_contract.outside([name], [
                holder + "." + short for holder, names in graph_contract.overview(external).items() for short in names]), [])
        # A large contract: the payload grows with the leaf, not with the project.
        node = next(item for item in self.manifest["capabilities"] if item["id"] == "core")
        node["surface"] = "external"
        node["interface"] = [f"Public callable core.Kind{index}.method{member}(value)"
                             for index in range(10) for member in range(25)] + [
                                 f"Public class core.Kind{index}" for index in range(10)]
        self.manifest = design_fixture.build_agent_knowledge(self.root, self.manifest)["manifest"]
        self.run_design({"test_inside.py": design_fixture.GOOD})
        payload = json.loads(self.log.read_text().splitlines()[0])
        self.assertEqual((payload["leaf_external_names"], len(payload["external_names"]["core"])), (["extra.export"], 10))
        self.assertLess(len(json.dumps(payload["external_names"])), 300)  # 261 names, 12 of them shown
        self.assertEqual(len((self.workspace / payload["external_names_file"]).read_text().splitlines()), 261)

    # Two programs a user runs, each the only file of its leaf and the leaf's whole contract: one with a
    # function, one that is statements only. A test runs them as a user does and reads what they print.
    PROGRAMS = {"tools/total.py": ("import sys\n\n\ndef total(values):\n    return sum(int(value) for value in values)\n\n\n"
                                   "if __name__ == '__main__':\n    print(total(sys.argv[1:]))\n"),
                "tools/count.py": "import sys\n\nprint(len(sys.argv) - 1)\n"}
    RUNS = ("import contextlib\nimport io\nimport runpy\nimport sys\n\n\ndef test_it_prints_the_number():\n"
            "    saved, shown = sys.argv, io.StringIO()\n    sys.argv = ['%(path)s', '1', '2']\n    try:\n"
            "        with contextlib.redirect_stdout(shown):\n            runpy.run_path('%(path)s', run_name='__main__')\n"
            "    finally:\n        sys.argv = saved\n    assert shown.getvalue() == '%(shown)s\\n'\n")

    def test_the_designer_of_a_leaf_with_a_program_is_told_its_path_and_a_test_that_runs_it_is_accepted(self):
        # Before: the contract of such a leaf fixes no name, so its designer got an empty list of names and
        # nothing else: neither which file a user runs, nor that a test may run it, nor that a program without
        # a function has nothing to knock out. One such leaf ended both rounds of a job without a file.
        (self.root / "tools").mkdir()
        for name, text in self.PROGRAMS.items():
            (self.root / name).write_text(text)
        subprocess.run(["git", "add", "tools"], cwd=self.root, check=True)  # committed with the fixture's codes.py
        self.manifest["capabilities"] += [
            {"id": "total", "label": "Total", "parent": "app", "paths": ["tools/total.py"],
             "interface": ["Program tools/total.py: its arguments are the numbers to add"]},
            {"id": "count", "label": "Count", "parent": "app", "paths": ["tools/count.py"],
             "interface": ["Program tools/count.py"]}]
        result = self.scripted({"total": [{"test_total.py": self.RUNS % {"path": "tools/total.py", "shown": "3"}}],
                                "count": [{"test_count.py": self.RUNS % {"path": "tools/count.py", "shown": "2"}}]},
                               vetoes=None, targets=("total", "count"), rounds=1)
        self.assertEqual((self.told(result), result[2]), (([("test_total.py", False), ("test_count.py", False)], []), []))
        payloads = {payload["leaf"]["id"]: payload for payload in map(json.loads, self.log.read_text().splitlines())}
        self.assertEqual({leaf: (payload["leaf_external_names"], payload["leaf_programs"], payload.get("knockout"))
                          for leaf, payload in payloads.items()},
                         {"total": ([], ["tools/total.py"], None),  # its function is knocked out, and the test fails by it
                          "count": ([], ["tools/count.py"], "none")})
        self.assertEqual(graph_contract.program_paths(self.manifest), ["tools/count.py", "tools/total.py"])
        self.assertEqual(graph_contract.program_paths(self.manifest, {"extra", "codes"}), [])
        # The instructions say how such a program is tested; only a graph-contract manifest lists programs.
        told = leaf_test_design._designer_prompt(60, graph=True)
        self.assertIn('runpy.run_path(its path, run_name="__main__")', told)
        self.assertIn("the payload's leaf_programs", told)
        self.assertNotIn("runpy", leaf_test_design._designer_prompt(60))

    def test_the_reviewer_is_given_the_contract_its_designer_was_held_to(self):
        # click: the contract listed three methods of Parameter, their designer tested them as it was told to,
        # and the reviewer vetoed two files because the original's docstrings mark the methods ":meta
        # private:". The reviewer had neither the contract nor a word about it, only "veto a test that
        # depends on implementation details", and judged what is public by itself.
        calls, run = [], leaf_test_design._run

        def recording(role, tree, prompt, payload, schema, directory, config, files=None):
            calls.append((role, prompt, payload, directory))
            return run(role, tree, prompt, payload, schema, directory, config, files)
        with patch.object(leaf_test_design, "_run", recording):
            result = self.scripted({"extra": [{"test_export.py": design_fixture.GOOD}]}, targets=("extra",), rounds=1)
        self.assertEqual((self.told(result), self.reviews), (([("test_export.py", False)], []), [["test_export.py"]]))
        (_, designed, asked, where), (_, prompt, payload, directory) = (
            next(call for call in calls if call[0] == role) for role in ("test_designer", "test_reviewer"))
        told = prompts.text("test_reviewer.external_contract")
        self.assertIn(told, prompt)
        for words in ("a name on that list is public interface whatever the original's source or documentation says "
                      "of it", "a docstring field such as :meta private:", "do not veto a test for calling it",
                      "nor a module or package that holds listed names, is not public"):
            self.assertIn(words, told)
        # The same file, with the same names, as in its designer's workspace; the payload names it.
        self.assertEqual(payload["external_names_file"], asked["external_names_file"])
        listed = (directory / "workspace" / payload["external_names_file"]).read_text()
        self.assertEqual((listed, (where / "workspace" / asked["external_names_file"]).read_text()),
                         ("codes.TABLE\nextra.export\n",) * 2)
        self.assertEqual(sorted(payload), ["external_names_file", "test_environment", "tests"])
        # Whatever else a review is told (a scenario file, original tests a file stands for), it is told this too.
        for options in ({"scenarios": True}, {"migration": True}):
            self.assertIn(told, leaf_test_design._reviewer_prompt(graph=True, **options))
            self.assertNotIn(told, leaf_test_design._reviewer_prompt(**options))

    def test_the_reviewer_of_a_file_reads_the_statements_the_file_s_check_names(self):
        # A designer is given what the contract states of its leaf (knowledge) and the programs it lists for it;
        # a reviewer had neither. In 15 of 60 recorded vetoes it refused a test of what a statement says as a
        # test of how the original is written. A file's entry now holds the statements its check names.
        calls, run = [], leaf_test_design._run

        def recording(role, tree, prompt, payload, schema, directory, config, files=None):
            receipt = run(role, tree, prompt, payload, schema, directory, config, files)
            if role == "test_designer":  # one file says which statement it covers, and names one nobody stated
                for test in receipt["result"]["tests"]:
                    if test["path"].endswith("test_export.py"):
                        test["knowledge_ids"] = [next(item["id"] for item in payload["knowledge"] if item["kind"] == "interface"),
                                                 "c-nobody-stated"]
            calls.append((role, payload))
            return receipt
        other = design_fixture.GOOD.replace("test_export", "test_other")
        with patch.object(leaf_test_design, "_run", recording):
            accepted, _, _, _ = self.scripted({"extra": [{"test_export.py": design_fixture.GOOD, "test_other.py": other}]},
                                              targets=("extra",), rounds=1)
        designer, review = (next(payload for role, payload in calls if role == name)
                            for name in ("test_designer", "test_reviewer"))
        entries = {entry["path"].rsplit("/", 1)[1]: entry for entry in review["tests"]}
        stated = next(item for item in designer["knowledge"] if item["kind"] == "interface")
        self.assertEqual((stated["statement"], len(designer["knowledge"]) > 1), ("Public callable extra.export(value)", True))
        # Exactly the statements the file's check names, as its designer read them: not the leaf's whole list
        # for every file, and nothing for a file that names none.
        self.assertEqual(entries["test_export.py"]["statements"], [stated])
        self.assertEqual({test["path"].rsplit("/", 1)[1]: test["check"].get("knowledge_ids") for test in accepted},
                         {"test_export.py": [stated["id"]], "test_other.py": None})
        self.assertNotIn("statements", entries["test_other.py"])
        self.assertEqual(sorted(entries["test_other.py"]), ["capability", "knockout", "label", "path"])
        self.assertEqual(sorted(review), ["external_names_file", "test_environment", "tests"])  # nothing of the leaf beside its files
        # The programs the contract lists for the file's leaf, as its designer's payload has them, where it
        # lists any; and the reviewer of the original tests a designer left out whole is given both, of the leaf.
        manifest = {"capabilities": [{"id": "total", "interface": ["Program tools/total.py: its arguments are the numbers to add"]},
                                     {"id": "extra", "interface": ["Public callable extra.export(value)"]}],
                    "knowledge": {"contracts": [
                        {"id": "c-1", "kind": "interface", "statement": "Program tools/total.py", "capabilities": ["total"]},
                        {"id": "c-2", "kind": "behavior", "statement": "It prints the sum.", "capabilities": ["total"]},
                        {"id": "c-3", "kind": "unknown", "statement": "Not read.", "capabilities": ["total"]},
                        {"id": "c-4", "kind": "interface", "statement": "Of another leaf.", "capabilities": ["extra"]}]}}
        seen, nodes = [], {"total": {"label": "Total"}}

        def reviewing(role, tree, prompt, payload, schema, directory, config, files=None):
            seen.append(payload)
            return {"status": "completed", "result": {"verdicts": [
                *({"path": test["path"], "accept": True, "reason": "read"} for test in payload.get("tests", ())),
                *({"test": item["test"], "accept": True, "reason": "read"} for item in payload.get("excluded", ()))]}}
        file = {"path": "tests/nanolize_contracts/total/test_total.py", "capability": "total",
                "check": {"knowledge_ids": ["c-2", "c-3", "c-4"]}}
        listing = {leaf_test_design.EXTERNAL_NAMES_FILE: "extra.export\n"}
        reviewer = effort_runner.normalize_runner_config({"runner_argv": [sys.executable, "-B", "-c", "pass"], "run_timeout": 60})
        with patch.object(leaf_test_design, "_run", reviewing):
            for named in ({"manifest": manifest, "listing": listing}, {"manifest": manifest}, {"listing": listing}):
                leaf_test_design._review(self.root, nodes, [file], self.state / "review", reviewer, **named)
            for named in ({"manifest": manifest, "listing": listing}, {}):
                leaf_test_design._review_exclusions(self.root, nodes, {"total": {"tests/test_total.py::test_sum": "internal"}},
                                                    self.state / "exclusions", reviewer, **named)
        behavior = {"id": "c-2", "kind": "behavior", "statement": "It prints the sum."}
        self.assertEqual([{key: payload["tests"][0].get(key) for key in ("statements", "leaf_programs")} for payload in seen[:3]],
                         [{"statements": [behavior], "leaf_programs": ["tools/total.py"]},
                          {"statements": [behavior], "leaf_programs": None},  # no graph contract: no list of programs
                          {"statements": None, "leaf_programs": None}])  # a review outside a design
        self.assertEqual([{key: payload.get(key) for key in ("statements", "leaf_programs")} for payload in seen[3:]],
                         [{"statements": [{"id": "c-1", "kind": "interface", "statement": "Program tools/total.py"}, behavior],
                           "leaf_programs": ["tools/total.py"]}, {"statements": None, "leaf_programs": None}])

    def test_a_leaf_whose_contract_is_a_sentence_is_tested_by_reading_the_file_the_sentence_names(self):
        # A leaf like packaging's docs: one sentence about a file a tool reads, no name and no program. Its
        # designer has an empty list of names; a test that reads the file as the tool does, with runpy, enters
        # through nothing outside the contract, and the file defines no function to knock out.
        (self.root / "settings").mkdir()
        (self.root / "settings/conf.py").write_text('project = "Fixture"\nrelease = "1.0"\n')
        subprocess.run(["git", "add", "settings"], cwd=self.root, check=True)  # committed with the fixture's codes.py
        self.manifest["capabilities"].append(
            {"id": "docs", "label": "Documentation", "parent": "app", "paths": ["settings/conf.py"],
             "interface": ["The documentation tool reads settings/conf.py: project Fixture, release 1.0"]})
        reads = ("import runpy\n\n\ndef test_the_settings_a_tool_reads():\n"
                 "    conf = runpy.run_path('settings/conf.py')\n"
                 "    assert (conf['project'], conf['release']) == ('Fixture', '1.0')\n")
        imports = "import settings.conf\n\n\ndef test_project():\n    assert settings.conf.project == 'Fixture'\n"
        result = self.scripted({"docs": [{"test_reads.py": reads, "test_imports.py": imports}]}, vetoes=None,
                               targets=("docs",), rounds=1)
        self.assertEqual(self.told(result), ([("test_reads.py", False)], [(1, "test_imports.py", "outside_external_contract")]))
        payload = json.loads(self.log.read_text().splitlines()[0])
        self.assertEqual((payload["leaf_external_names"], "leaf_programs" in payload, payload["knockout"]), ([], False, "none"))
        self.assertIn({"kind": "interface", "statement": self.manifest["capabilities"][-2]["interface"][0]},
                      [{key: item[key] for key in ("kind", "statement")} for item in payload["knowledge"]])
        # Planning names such a leaf while it has no check: its designer may well find nothing to test.
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=[])
        self.assertEqual(graph_contract.notice(plan), graph_contract.WORDS_ONLY_NOTICE % "docs")


for _name in [name for name in dir(DesignTests) if name.startswith("test_") and name in vars(design_fixture.LeafTestDesignTests)]:
    setattr(DesignTests, _name, None)  # the fixture's own tests run in their module


class JobTests(unittest.TestCase):
    """A job on a graph-contract manifest: a leaf without any check gets its test from the test design."""
    setUp = execution_fixture.ExecutionTests.setUp
    git = execution_fixture.ExecutionTests.git
    write_runner = execution_fixture.ExecutionTests.write_runner
    controller = execution_fixture.ExecutionTests.controller
    selection = execution_fixture.ExecutionTests.selection
    wait = execution_fixture.ExecutionTests.wait
    private = execution_fixture.ExecutionTests.private

    def test_a_job_designs_the_tests_of_a_leaf_without_a_check_and_tells_its_author_the_contract(self):
        (self.base / "facts.py").write_text(design_fixture.RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design_fixture.FAKE_PYTEST)
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        for node in self.manifest["capabilities"]:
            if node["id"] == "core":
                node["interface"] = ["Public callable core.read(config, key, default)"]
            elif node["id"] == "extra":
                node["interface"] = ["Public callable extra.export(value)"]
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["capabilities"] == ["core"]]
        self.assertFalse(any(check["capabilities"] == ["extra"] for check in self.manifest["checks"]))
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": writer,
                                                       "budget_seconds": 1200, "test_template": template})
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "graph"),
                           timeout=180)
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        path = "tests/nanolize_contracts/extra/test_export.py"
        self.assertEqual([(item["path"], item["capability"]) for item in record["accepted"]], [(path, "extra")])
        plan = json.loads(self.private(result, "plan.json").read_text())
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == record["accepted"][0]["check"])
        self.assertEqual((check["role"], check["capabilities"], check["argv"][-2:]),
                         ("contract", ["extra"], [path, "--junitxml={junit_path}"]))
        readiness = json.loads(self.private(result, "execution-readiness.json").read_text())
        self.assertEqual((readiness["status"], readiness["coverage"]["uncovered_source_leaves"]), ("ready", []))
        self.assertIn(check["name"], readiness["coverage"]["output_contract_checks"])
        contract = json.loads(self.private(result, "authoring/.nanolize-rewrite/contract.json").read_text())
        self.assertEqual({node["id"]: node["surface"] for node in contract["capabilities"]},
                         {"app": "internal", "core": "external", "extra": "external"})
        self.assertIn("external_contract", contract)
        designers = [json.loads(line)["payload"] for line in (self.base / "job.log").read_text().splitlines()]
        designer = next(item for item in designers if "leaf" in item)
        self.assertEqual((designer["leaf_external_names"], designer["external_names"]),
                         (["extra.export"], {"core": ["read"], "extra": ["export"]}))
        # The fixture's author writes core alone, so the designed test of extra is what the candidate fails:
        # a criterion like any other check.
        self.assertEqual((result["status"], result["result"]["repair"]["failed_capabilities"]),
                         ("delivered_with_failures", ["extra"]))

    def test_a_job_keeps_a_reviewed_test_of_data_made_at_import_as_pinned_and_its_leaf_unverified(self):
        # The leaf's public behavior is a table its module builds while it is imported, so its test
        # passes with the leaf's functions knocked out. It was dropped; now the job keeps
        # it as a frozen check that is no valid test, and every record still says the leaf has none.
        table_test = "import extra\n\n\ndef test_table():\n    assert extra.TABLE['early_hints'] == 103\n"
        runner = design_fixture.RUNNER.replace(repr(design_fixture.JOB_TEST), repr(table_test))
        self.assertIn("extra.TABLE", runner)
        (self.base / "facts.py").write_text(runner)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design_fixture.FAKE_PYTEST)
        (self.root / "extra.py").write_text(
            "TABLE = {}\n\n\ndef _fill():\n    for name, code in (('ok', 200), ('early_hints', 103)):\n"
            "        TABLE[name] = code\n\n\n_fill()\n\n\ndef export(value):\n    return str(value)\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner and a table made at import")
        for node in self.manifest["capabilities"]:
            if node["id"] == "core":
                node["interface"] = ["Public callable core.read(config, key, default)"]
            elif node["id"] == "extra":
                node["interface"] = ["Public callable extra.export(value)", "Public name extra.TABLE"]
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["capabilities"] == ["core"]]
        # The leaf stays an author's, so that the pinned check is seen through the whole job: under the default
        # policy the job keeps a leaf without a valid test as the original's before its seal
        # (tests/test_untested_settle.py).
        self.manifest["untested_capabilities"] = "rewrite"
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"],
                    "env": {"PYTHONPATH": "."}}
        controller = self.controller(check_validation={**POLICY, "strict": False, "runner_argv": writer,
                                                       "budget_seconds": 1200, "test_template": template})
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "pinned"),
                           timeout=240)
        record = json.loads(self.private(result, "designed-tests.json").read_text())
        path = "tests/nanolize_contracts/extra/test_export.py"
        # The first round's file went back to the designer as before; the last round's is the one kept.
        self.assertEqual((record["accepted"], [(item["path"], item["capability"]) for item in record["pinned"]],
                          [(item["round"], item["reasons"]) for item in record["rejected"]]),
                         ([], [(path, "extra")], [(1, ["no_behavioral_knockout_failure"])]))
        said = [event["message"] for event in result["events"] if event.get("codes") == ["designed_tests_pinned"]]
        self.assertEqual(len(said), 1, result["events"])
        self.assertRegex(said[0], r"^Accepted 0 designed tests for 0 leaves; 1 proposals rejected\. Kept 1 more as pinned")
        plan = json.loads(self.private(result, "plan.json").read_text())
        check = next(item for item in plan["manifest"]["checks"] if item["name"] == record["pinned"][0]["check"])
        self.assertEqual((check["role"], check["capabilities"], check["pinned"], plan["unverified_capabilities"]),
                         ("contract", ["extra"], True, ["extra"]))
        # A designed check joins the plan without fact records: an author reads the original's source.
        self.assertEqual([item for item in plan["manifest"]["knowledge"]["contracts"] if item.get("tested_by")], [])
        readiness = json.loads(self.private(result, "execution-readiness.json").read_text())
        self.assertEqual((readiness["coverage"]["uncovered_source_leaves"], check["name"] in readiness["coverage"]["usable_checks"],
                          check["name"] in readiness["coverage"]["output_contract_checks"]), (["extra"], True, False))
        coverage = json.loads(self.private(result, "baseline-result.json").read_text())["leaf_coverage"]
        self.assertEqual((coverage["missing"], coverage["why_missing"], coverage["valid_tests"]["extra"]),
                         (["extra"], {"extra": ["pinned_without_knockout_evidence"]}, []))
        # A frozen behavior check all the same: the fixture's author writes core alone, and the candidate fails it.
        report = json.loads(self.private(result, "verification.json").read_text())
        ledger = next(item for item in report["obligation_ledger"]["records"] if item["capability"] == "extra")
        self.assertEqual((result["status"], result["result"]["repair"]["failed_capabilities"], ledger["status"],
                          [(item["kind"], item["status"], item.get("reason")) for item in ledger["obligations"]]),
                         ("delivered_with_failures", ["extra"], "failed",
                          [("declared_check", "failed", None), ("coverage", "unknown", "pinned_without_knockout_evidence")]))

    def test_a_job_that_would_skip_facts_or_design_in_silence_is_refused_when_it_is_submitted(self):
        # A job whose author was not codex and that named no runner for its fact writers and test designers
        # started all the same when every leaf had a check: both steps were skipped with one event each, the
        # author got no test facts and a leaf whose checks proved invalid got no test. So did the design when
        # no retained check was a pytest check and no test_template was given. Both are now said at submission.
        from nanolize import execution
        legacy = copy.deepcopy(self.manifest)
        for node in self.manifest["capabilities"]:
            if node["id"] in ("core", "extra"):
                node["interface"] = ["Public callable " + node["id"] + (".read(config, key, default)" if node["id"] == "core"
                                                                       else ".export(value)")]
        # The fixture's selection keeps the leaf core alone, and core has its check: no leaf waits for a test.
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"]}
        session = [sys.executable, "-c", "pass"]

        def submit(key, **policy):
            controller = self.controller(check_validation={**POLICY, "strict": False, **policy})
            with patch.object(controller, "_launch") as launch:
                job = controller.submit(self.selection(controller), key)
            launch.assert_called_once()
            return job

        # The fixture's author is a Python script, not codex, and the policy names no runner.
        with self.assertRaisesRegex(
                ValueError, "the test designers have no runner.*give check_validation runner_argv.*design false"):
            submit("no-runner", test_template=template)
        # A runner, but no retained pytest check and no template: nothing says how a designed file runs.
        with self.assertRaisesRegex(ValueError, "give check_validation test_template, as in "
                                    r'\{"test_template": \{"argv": \["python", "-m", "pytest", "\{test_file\}", '
                                    r'"--junitxml=\{junit_path\}"\], "env": \{\}\}\}.*design false'):
            submit("no-template", runner_argv=session)
        self.assertEqual(list(self.state.glob("jobs/*")), [])  # refused before anything was created

        # What each way out and each complete policy gives: no refusal.
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        script, codex = {"runner_argv": [sys.executable, "runner.py"]}, {"runner_argv": ["/usr/bin/codex", "exec"]}
        for config, policy, refused in (
                (script, {"design": False}, False),  # no step needs a runner: the fact step is gone
                (script, {"design": False, "runner_argv": session}, False),
                (script, {"runner_argv": session, "test_template": template}, False),
                (codex, {"test_template": template}, False),  # codex runs the sessions itself
                (codex, {"design": False}, False),
                (codex, {}, True), (script, {"runner_argv": session}, True)):
            with self.subTest(config=config, policy=policy):
                self.assertEqual(execution._unconfigured_leaf_steps(
                    config, plan, validate_policy({**POLICY, **policy})) is not None, refused)
        # A pytest check among the retained ones shows how a designed file runs: no template is asked for.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-m", "pytest", "tests"]
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.assertIsNone(execution._unconfigured_leaf_steps(script, plan, validate_policy({**POLICY, "runner_argv": session})))
        # Review: the refusal said "the manifest keeps no pytest check" also when the manifest has one that
        # the selection does not retain (here: the check of extra, which the selection leaves out).
        self.manifest["checks"][0]["argv"] = legacy["checks"][0]["argv"]
        self.manifest["checks"].append({"name": "extra-tests", "capabilities": ["extra"], "compare": "exit",
                                        "argv": [sys.executable, "-m", "pytest", "tests"]})
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        refusal = execution._unconfigured_leaf_steps(script, plan, validate_policy({**POLICY, "runner_argv": session}))
        self.assertIn("the selection retains no pytest check, so give check_validation test_template", refusal)
        self.assertNotIn("manifest keeps", refusal)
        # A manifest without an external contract is submitted as before (its steps are skipped with their event).
        self.manifest.clear()
        self.manifest.update(legacy)
        self.assertEqual(submit("legacy")["status"], "queued")

    def test_a_selection_that_nothing_could_ever_verify_is_refused_when_it_is_submitted(self):
        # A repository without tests whose modules list no __all__ converts to this: no check, and every
        # capability internal, since nothing shows a public surface. Given a command for one designed test
        # file, the readiness audit said ready and the Submit was accepted; the job then designed nothing,
        # since tests are designed for external capabilities only, and found its baseline unusable.
        from nanolize import execution
        template = {"argv": [sys.executable, "-B", "bin/pytest", "{test_file}", "--junitxml={junit_path}"]}
        policy = {**POLICY, "strict": False, "runner_argv": [sys.executable, "-c", "pass"], "test_template": template}
        checks = self.manifest["checks"]
        self.manifest["checks"] = []
        for node in self.manifest["capabilities"]:
            node["surface"] = "internal"
        controller = self.controller(check_validation=policy)
        choice = self.selection(controller)  # the selection the review opens with: the leaf core
        audit = execution_readiness.audit_execution_readiness(self.root, controller.plan, policy=validate_policy(policy))
        self.assertEqual((audit["status"], audit["coverage"]["uncovered_source_leaves"],
                          audit["coverage"]["exempted_source_leaves"]), ("ready", [], ["core"]))
        with patch.object(controller, "_launch") as launch, self.assertRaisesRegex(
                execution.SubmissionRefused, "^Nothing would verify a rewrite of this selection: it retains no check, "
                "and no test can be designed for it, .*give the capabilities that users reach their public entries"
                ".*or add a check that covers a selected capability"):
            controller.submit(choice, "nothing")
        launch.assert_not_called()
        self.assertEqual(list(self.state.glob("jobs/*")), [])  # refused before anything was created
        # The review says the same sentence when it starts (its receipt), and names no place of this machine.
        told = execution.submission_refusals(controller._config, controller._plan)
        self.assertEqual(len(told), 1)
        self.assertNotIn(str(self.base), told[0])

        def refused(**policy_changes):
            plan = capabilities.plan_capabilities(self.root, self.manifest, scope_preset="all")
            return execution._unverifiable(plan, validate_policy({**policy, **policy_changes})) is not None

        # With the design off nothing is designed either: refused as well.
        self.assertTrue(refused(design=False))
        # One external leaf: its tests are designed, and the internal one is verified through them.
        core = next(node for node in self.manifest["capabilities"] if node["id"] == "core")
        core.update(surface="external", interface=["Public callable core.read(config, key, default)"])
        self.assertFalse(refused())
        # An external leaf that the owner exempted from coverage gets no designer: nothing verifies again.
        self.assertTrue(refused(coverage_exemptions=[{"capability": "core", "reason": "covered elsewhere"}]))
        # A check of any kind: the selection is the readiness audit's to judge, as it always was.
        core.update(surface="internal", interface=[])
        self.manifest["checks"] = checks[:1]
        self.assertFalse(refused())
        job = self.controller(check_validation=policy)
        with patch.object(job, "_launch") as launch:
            self.assertEqual(job.submit({**self.selection(job), "excluded": []}, "checked")["status"], "queued")
        launch.assert_called_once()

    def test_a_manifest_without_a_contract_and_without_a_check_is_refused_too(self):
        # Review finding A-19. A manifest that was not converted has no internal capability, so the rule for a
        # selection that nothing verifies never applied to it: with no check at all its controller job started
        # (the audit of such a job only advises) and captured a baseline of nothing.
        from nanolize import execution
        self.manifest["checks"] = []
        plan = capabilities.plan_capabilities(self.root, self.manifest, scope_preset="all")
        self.assertFalse(graph_contract.enabled(plan["manifest"]))
        for policy in (None, validate_policy({**POLICY, "design": False}), validate_policy(POLICY)):
            with self.subTest(policy=policy and policy["design"]):
                self.assertRegex(execution._unverifiable(plan, policy), "^Nothing would verify a rewrite of this selection: "
                                 "it retains no check, and no test can be designed for it \\(the manifest declares no "
                                 "external contract.*Add a check.*or convert the manifest")
        # What a Submit raises and a review's receipt names (a job of the fixed strategy is refused by its audit
        # before; a controller job's audit only advises, so this is what refuses it).
        self.assertEqual(len(execution.submission_refusals({"check_validation": None, "runner_argv": ["codex"]}, plan)), 1)
        # With a check, or with a design that can run (a knowledge library, a policy and a command), it is not.
        template = {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}
        designable = {**plan, "manifest": {**plan["manifest"], "knowledge": {}}}
        self.assertIsNone(execution._unverifiable(designable, validate_policy({**POLICY, "test_template": template})))
        self.assertIsNotNone(execution._unverifiable(designable, validate_policy(POLICY)))  # no command for a file
        checked = capabilities.plan_capabilities(self.root, {**self.manifest, "checks": [
            {"name": "prints", "argv": [sys.executable, "-c", "print(1)"], "capabilities": ["core"], "compare": "output"}]},
            scope_preset="all")
        self.assertIsNone(execution._unverifiable(checked, None))

    def internal_job(self, reached):
        """A job whose leaf extra is internal; ``reached``: the external core depends on it."""
        for node in self.manifest["capabilities"]:
            if node["id"] == "core":
                node["interface"] = ["Public callable core.read(config, key, default)"]
                node["depends_on"] = ["extra"] if reached else []
            elif node["id"] == "extra":
                node["surface"] = "internal"
                node["depends_on"] = [] if reached else ["core"]
        self.manifest["checks"] = [check for check in self.manifest["checks"] if check["capabilities"] == ["core"]]
        controller = self.controller()
        result = self.wait(controller, controller.submit({**self.selection(controller), "excluded": []}, "internal"),
                           timeout=180)
        report = json.loads(self.private(result, "verification.json").read_text())
        self.assertEqual((report["status"], {item["id"]: item["status"] for item in report["capability_results"]}),
                         ("checks_passed", {"app": "passed", "core": "passed", "extra": "passed"}))
        self.assertEqual((result["result"]["rewrite_progress"]["behavior_acceptance"],
                          result["result"]["repair"]["failed_checks"]), ("passed", []))
        record = next(item for item in report["obligation_ledger"]["records"] if item["capability"] == "extra")
        return result["result"], record

    def test_an_internal_leaf_is_verified_by_the_checks_of_what_depends_on_it(self):
        done, record = self.internal_job(reached=True)
        self.assertEqual((record["status"], [item["kind"] for item in record["obligations"]], done["obligations_complete"]),
                         ("verified", ["external_contract"], True))

    def test_an_internal_leaf_nothing_external_reaches_is_no_obligation(self):
        # No check could fail for it: it is not held against the candidate, and the ledger leaves it out
        # with the reason, never as verified.
        done, record = self.internal_job(reached=False)
        self.assertEqual((record["status"], record["required"], done["obligations_complete"],
                          [(item["kind"], item["status"], item["reason"]) for item in record["obligations"]]),
                         ("retired", False, True, [("external_contract", "retired", "not_reached_through_external_contract")]))


class ReachTests(unittest.TestCase):
    def test_an_internal_capability_is_reached_by_what_depends_on_it_or_holds_it(self):
        nodes = [{"id": "root", "surface": "internal"},
                 {"id": "api", "parent": "root", "surface": "external", "depends_on": ["store"]},
                 {"id": "store", "parent": "root", "surface": "internal", "depends_on": ["codec"]},
                 {"id": "codec", "parent": "root", "surface": "internal"},
                 {"id": "tools", "parent": "root", "surface": "external"},
                 {"id": "tool-helper", "parent": "tools", "surface": "internal"},
                 {"id": "orphan", "parent": "root", "surface": "internal"},
                 {"id": "left-out", "parent": "root", "surface": "internal"}]
        kept = {node["id"] for node in nodes} - {"left-out"}
        self.assertEqual(graph_contract.reaching(nodes, kept),
                         {"root": [], "store": ["api"], "codec": ["api"], "tool-helper": ["tools"], "orphan": []})
        self.assertEqual(graph_contract.reaching(nodes, kept - {"api"})["store"], [])  # what reached it was left out
        self.assertEqual(graph_contract.reaching([{"id": "a"}, {"id": "b", "depends_on": ["a"]}], {"a", "b"}), {})
        # What shows an internal capability's behavior: the checks of everything in the closures that hold it.
        shown = graph_contract.verifiers(nodes, kept)
        self.assertEqual((shown["store"], shown["tool-helper"], "orphan" in shown),
                         (["api", "codec", "store"], ["tool-helper", "tools"], False))

    def test_a_group_of_capabilities_nothing_reaches_is_no_obligation_either(self):
        from nanolize.obligations import build_obligation_ledger

        def node(name, surface, parent=None, files=()):
            return {"id": name, "label": name, "parent": parent, "depth": 0 if parent is None else 1 if parent == "root" else 2,
                    "surface": surface, "depends_on": [], "files": list(files)}
        nodes = [node("root", "internal"), node("api", "external", "root", ["api.py"]),
                 node("extras", "internal", "root"), node("one", "internal", "extras", ["one.py"]),
                 node("two", "internal", "extras", ["two.py"])]
        kept = [item["id"] for item in nodes]
        ledger = build_obligation_ledger({
            "operation": "capability_verification", "status": "checks_passed",
            "plan": {"capabilities": nodes, "selection": {"kept": kept}, "unverified_capabilities": []},
            "checks": [{"name": "api check", "capabilities": ["api"], "scope": "retained", "status": "passed"}],
            "capability_results": [{"id": name, "status": "passed"} for name in kept]})
        records = {item["capability"]: (item["status"], item["required"]) for item in ledger["records"]}
        self.assertEqual({name: records[name] for name in ("api", "extras", "one", "two")},
                         {"api": ("verified", True), "extras": ("retired", False), "one": ("retired", False),
                          "two": ("retired", False)})


if __name__ == "__main__":
    unittest.main()
