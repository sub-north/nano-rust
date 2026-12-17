# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public names proposed without evidence, for a package of which nothing shows the surface.

Before: a conversion took a capability for external only where something showed which names its
users rely on: an ``__all__``, a use from a Python file outside the production source (a test,
usually), or a check written into the manifest. A repository without tests whose modules list no
``__all__`` shows none of these, so every capability was internal: no test could be designed for
it, and its owner had to write the public entries by hand before a job could have any criterion.

The conversion now lists, apart from what it proposes by evidence, the names the public modules
of such a package define themselves. The list is a proposal without evidence: it enters the
manifest only when the conversion is asked to accept it, the capabilities are then marked
(``interface_proposed``), and planning, the review and the page say which they are. It is never
made for a package of which something shows the surface.

Every repository here is a temporary one; nothing runs but Git and the reading of source.
"""
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from nanolize import capabilities, execution, execution_server, graph_contract, mcp_server, public_view
from nanolize.cli import main
from nanolize.execution import ExecutionController
from nanolize.leaf_test_validity import validate_policy

PROJECT = {
    # The package re-exports a name and defines one of its own; nothing lists __all__.
    "pkg/__init__.py": "from .calc import add\nVERSION = '1'\n",
    "pkg/calc.py": ("import os\nfrom ._impl import _double\n\nLIMIT = 3\n_private = 1\n\n\n"
                    "def add(a, b):\n    return a + b\n\n\ndef _helper():\n    return 0\n\n\n"
                    "class Meter:\n    def read(self, unit='s'):\n        return 1\n\n    def _reset(self):\n        pass\n"),
    "pkg/_impl.py": "def _double(x):\n    return 2 * x\n\n\ndef visible():\n    return 1\n",
    "pkg/fmt.py": "def show(value):\n    return str(value)\n",
    "pkg/__main__.py": "from .calc import add\nprint(add(1, 2))\n",
}
MANIFEST = {"schema_version": 1, "name": "Package", "goal": "Add and show.", "capabilities": [
    {"id": "app", "label": "App", "required": True, "paths": ["pkg/__init__.py", "pkg/__main__.py"]},
    {"id": "calc", "label": "Calc", "parent": "app", "paths": ["pkg/calc.py", "pkg/_impl.py"]},
    {"id": "fmt", "label": "Fmt", "parent": "app", "paths": ["pkg/fmt.py"]}], "checks": []}
PROPOSED = {"app": ["Public name pkg.VERSION", "Program pkg/__main__.py"],
            "calc": ["Public name pkg.calc.LIMIT", "Public callable pkg.calc.add(a, b)", "Public class pkg.calc.Meter",
                     "Public callable pkg.calc.Meter.read(self, unit='s')"],
            "fmt": ["Public callable pkg.fmt.show(value)"]}
NOTHING = {"packages": [], "capabilities": {}, "entries": 0, "left_out": 0, "truncated": {}}


class Case(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-proposed-names-"))).resolve()

    def repository(self, files=None, name="repo"):
        """A committed repository of ``files``, on an input branch (where a conversion may write)."""
        root = self.base / name
        for path, text in (PROJECT if files is None else files).items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        for arguments in (["init", "-q", "--initial-branch=nanolize/input-0a1b2c3d"], ["add", "."],
                          ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
        return root

    def manifest(self, **changed):
        return {**json.loads(json.dumps(MANIFEST)), **changed}


class ProposalTests(Case):
    def test_a_package_that_shows_nothing_gets_the_names_its_public_modules_define_apart(self):
        proposal = graph_contract.propose(self.repository(), self.manifest())
        # By evidence: nothing, as before. Every capability would be internal.
        self.assertEqual((proposal["capabilities"], proposal["internal"]), ({}, ["app", "calc", "fmt"]))
        # Apart: what the public modules define themselves. No name with a leading underscore, nothing a module
        # imports (os, the re-exported add in pkg/__init__.py), nothing of a private module (pkg._impl.visible),
        # no private method; python -m pkg as a program of its own.
        self.assertEqual(proposal["without_evidence"], {"packages": ["pkg"], "capabilities": PROPOSED, "entries": 7,
                                                        "left_out": 0, "truncated": {}})

    def test_nothing_is_proposed_without_evidence_where_something_shows_the_surface(self):
        # Each of the routes a conversion had: the entries by evidence are what they were, and no proposal is
        # made beside them for that package.
        with_all = {**PROJECT, "pkg/fmt.py": "__all__ = ['show']\n\n\ndef show(value):\n    return str(value)\n\n\ndef other():\n    return 0\n"}
        used = {**PROJECT, "tests/test_calc.py": "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"}
        check = {"name": "adds", "argv": [sys.executable, "-c", "from pkg.calc import add; print(add(1, 2))"],
                 "capabilities": ["calc"], "compare": "output"}
        declared = self.manifest()
        declared["capabilities"][2].update(surface="external", interface=["Public callable pkg.fmt.show(value)"])
        for label, files, manifest, shown in (
                ("__all__", with_all, self.manifest(), {"fmt": ["Public callable pkg.fmt.show(value)"]}),
                ("a use from outside the production source", used, self.manifest(), {"calc": ["Public callable pkg.calc.add(a, b)"]}),
                ("a check written into the manifest", PROJECT, self.manifest(checks=[check]),
                 {"calc": ["Public callable pkg.calc.add(a, b)"]}),
                ("a contract its owner declared", PROJECT, declared, {})):
            with self.subTest(route=label):
                proposal = graph_contract.propose(self.repository(files, name=label.split()[0] + str(len(label))), manifest)
                self.assertEqual((proposal["capabilities"], proposal["without_evidence"]), (shown, NOTHING))

    def test_a_signal_that_gives_no_entry_does_not_keep_the_proposal_away(self):
        # Review G-5. A package counted as one that shows its surface for any __all__ and any use of it by a
        # check, also where these gave no entry: an empty __all__, one that lists submodules, one in a private
        # module, a check that only imports modules. Such a repository got no external capability and no
        # proposal, and a Submit of it was refused with a sentence that named a report field that was not
        # there. A package is shown when a route gave one of its names an entry.
        small = {"pkg/__init__.py": "", "pkg/calc.py": "def add(a, b):\n    return a + b\n",
                 "pkg/fmt.py": "def show(v):\n    return str(v)\n"}
        nodes = [{"id": "app", "label": "App", "required": True, "paths": ["pkg/__init__.py"]},
                 {"id": "calc", "label": "Calc", "parent": "app", "paths": ["pkg/calc.py"]},
                 {"id": "fmt", "label": "Fmt", "parent": "app", "paths": ["pkg/fmt.py"]}]

        def smoke(source):
            return [{"name": "smoke", "argv": [sys.executable, "-c", source], "capabilities": ["app"], "compare": "output"}]
        for label, files, capabilities_, checks in (
                ("submodules", {**small, "pkg/__init__.py": "__all__ = ['calc', 'fmt']\nVERSION = '1'\n"}, nodes, []),
                ("empty", {**small, "pkg/__init__.py": "__all__ = []\nVERSION = '1'\n"}, nodes, []),
                ("private", {**small, "pkg/_version.py": "__all__ = ['version']\nversion = '1'\n"},
                 [{**nodes[0], "paths": ["pkg/__init__.py", "pkg/_version.py"]}, *nodes[1:]], []),
                ("imports", small, nodes, smoke("import pkg.calc, pkg.fmt; print('ok')")),
                ("takes", small, nodes, smoke("from pkg import calc; print('ok')"))):
            with self.subTest(signal=label):
                proposal = graph_contract.propose(self.repository(files, name=label),
                                                  self.manifest(capabilities=capabilities_, checks=checks))
                # The names of pkg/__init__.py that its own __all__ leaves out are not offered either.
                self.assertEqual((proposal["capabilities"], proposal["without_evidence"]), ({}, {
                    "packages": ["pkg"], "entries": 2, "left_out": 0, "truncated": {},
                    "capabilities": {"calc": ["Public callable pkg.calc.add(a, b)"], "fmt": ["Public callable pkg.fmt.show(v)"]}}))

    def test_only_modules_that_users_import_are_offered(self):
        # Review G-6. setup.py, a test module inside the package, docs/conf.py, an example and a script are
        # production files to the inventory: their names were offered as public names of packages "setup",
        # "docs", "examples", and accepting wrote a Sphinx configuration's variables as an external contract.
        files = {**PROJECT, "setup.py": "from setuptools import setup\nhere = '.'\nsetup(name='pkg')\n",
                 "docs/conf.py": "project = 'pkg'\nextensions = []\n", "pkg/test_inside.py": "def test_a():\n    assert True\n",
                 "examples/demo.py": "def demo():\n    return 1\n", "scripts/build.py": "def build():\n    return 1\n",
                 "tool.py": "def run():\n    return 1\n"}
        manifest = self.manifest()
        manifest["capabilities"].append({"id": "rest", "label": "Rest", "paths": [
            "setup.py", "docs/conf.py", "pkg/test_inside.py", "examples/demo.py", "scripts/build.py", "tool.py"]})
        found = graph_contract.propose(self.repository(files), manifest)["without_evidence"]
        # The package's modules as before, and a module by itself beside it (an installed py_module).
        self.assertEqual((found["packages"], found["capabilities"]),
                         (["pkg", "tool"], {**PROPOSED, "rest": ["Public callable tool.run()"]}))

    def test_a_name_the_imported_module_does_not_have_and_an_imported_name_are_not_offered(self):
        # Review G-13: what stands under ``if TYPE_CHECKING``, an annotation without a value, a name a later
        # ``del`` removes, and a name an import binds though a fallback assigns it too.
        files = {"pkg/__init__.py": "", "pkg/mod.py": (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from os import PathLike\n\n    class Proto:\n        pass\n"
            "try:\n    import json as fastjson\nexcept ImportError:\n    fastjson = None\n"
            "count: int\nscratch = 1\ndel scratch\nLIMIT = 3\n\n\ndef run(path):\n    return path\n")}
        manifest = self.manifest(capabilities=[{"id": "mod", "label": "Mod", "required": True,
                                                "paths": ["pkg/__init__.py", "pkg/mod.py"]}])
        found = graph_contract.propose(self.repository(files), manifest)["without_evidence"]
        self.assertEqual(found["capabilities"], {"mod": ["Public name pkg.mod.LIMIT", "Public callable pkg.mod.run(path)"]})

    def test_it_is_decided_package_by_package(self):
        # Two top-level packages: a test uses one, nothing shows the other. Only the other gets the proposal.
        files = {**PROJECT, "tests/test_calc.py": "from pkg.calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
                 "extras/__init__.py": "", "extras/report.py": "def render(rows):\n    return len(rows)\n"}
        manifest = self.manifest()
        manifest["capabilities"].append({"id": "report", "label": "Report", "paths": ["extras/__init__.py", "extras/report.py"]})
        proposal = graph_contract.propose(self.repository(files), manifest)
        self.assertEqual(proposal["capabilities"], {"calc": ["Public callable pkg.calc.add(a, b)"]})
        self.assertEqual(proposal["without_evidence"], {
            "packages": ["extras"], "capabilities": {"report": ["Public callable extras.report.render(rows)"]},
            "entries": 1, "left_out": 0, "truncated": {}})

    def test_a_capability_that_has_a_program_by_evidence_keeps_that_as_its_contract(self):
        # A file with a __main__ block is a program whatever else shows: its capability is external already,
        # and gets no names beside it. The other capabilities of the package get theirs.
        files = {**PROJECT, "pkg/fmt.py": "def show(value):\n    return str(value)\n\n\nif __name__ == '__main__':\n    print(show(1))\n"}
        proposal = graph_contract.propose(self.repository(files), self.manifest())
        self.assertEqual(proposal["capabilities"], {"fmt": ["Program pkg/fmt.py"]})
        self.assertEqual(proposal["without_evidence"]["capabilities"], {key: PROPOSED[key] for key in ("app", "calc")})

    def test_the_proposal_is_bounded_and_says_how_much_it_left_out(self):
        many = {"pkg/__init__.py": "", "pkg/wide.py": "".join("def f%02d():\n    return %d\n\n\n" % (n, n) for n in range(30)),
                "pkg/narrow.py": "def only():\n    return 1\n"}
        manifest = self.manifest(capabilities=[
            {"id": "wide", "label": "Wide", "required": True, "paths": ["pkg/__init__.py", "pkg/wide.py"]},
            {"id": "narrow", "label": "Narrow", "paths": ["pkg/narrow.py"]}])
        root = self.repository(many)
        with mock.patch.object(graph_contract, "MAX_PROPOSED_ENTRIES", 11):
            found = graph_contract.propose(root, manifest)["without_evidence"]
        # The small capability keeps all it has; the large one gives way.
        self.assertEqual((found["entries"], found["left_out"], found["truncated"],
                          found["capabilities"]["narrow"], len(found["capabilities"]["wide"])),
                         (11, 20, {"wide": 20}, ["Public callable pkg.narrow.only()"], 10))
        self.assertEqual(found["capabilities"]["wide"][0], "Public callable pkg.wide.f00()")
        whole = graph_contract.propose(root, manifest)["without_evidence"]
        self.assertEqual((whole["entries"], whole["left_out"]), (31, 0))


class ConversionTests(Case):
    def setUp(self):
        super().setUp()
        self.root = self.repository()

    def test_the_proposal_is_reported_and_not_written_unless_the_conversion_is_asked_to_accept_it(self):
        result, report = graph_contract.convert(self.root, self.manifest())
        # As before: every capability internal. The report carries the proposal apart, with what it risks.
        self.assertEqual([(node["id"], node["surface"], node["interface"], "interface_proposed" in node)
                          for node in result["capabilities"]],
                         [("app", "internal", [], False), ("calc", "internal", [], False), ("fmt", "internal", [], False)])
        told = report["proposed_without_evidence"]
        self.assertEqual({key: told[key] for key in ("packages", "capabilities", "entries", "left_out", "accepted")},
                         {"packages": ["pkg"], "capabilities": PROPOSED, "entries": 7, "left_out": 0, "accepted": False})
        self.assertEqual(told["note"], graph_contract.PROPOSED_NOTE)
        for said in ("a proposal without evidence", "Helper functions may be among them", "accept_proposed",
                     "--accept-proposed-names", "interface_proposed"):
            self.assertIn(said, told["note"])
        self.assertEqual((report["external_capabilities"], report["internal_capabilities"]), (0, 3))
        # Such a manifest has no criterion and can get none: a Submit of it is refused, and says where the names are.
        policy = validate_policy({"runner_argv": [sys.executable, "-c", "pass"],
                                  "test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}",
                                                             "--junitxml={junit_path}"]}})
        plan = capabilities.plan_capabilities(self.root, result, scope_preset="all")
        self.assertRegex(execution._unverifiable(plan, policy), "where a conversion finds names to propose without "
                         "evidence, its report lists them under proposed_without_evidence, and converting again with "
                         "accept_proposed, from either manifest, writes them")
        self.assertIsNone(graph_contract.notice(plan))
        self.assertEqual([told[key] for key in ("accepted_capabilities", "accepted_entries")], [[], 0])

        accepted, report = graph_contract.convert(self.root, self.manifest(), accept_proposed=True)
        self.assertEqual([(node["id"], node["surface"], node["interface"], node.get("interface_proposed"))
                          for node in accepted["capabilities"]],
                         [(key, "external", PROPOSED[key], True) for key in ("app", "calc", "fmt")])
        self.assertEqual((report["proposed_without_evidence"]["accepted"], report["external_capabilities"],
                          report["external_capabilities_without_check"]), (True, 3, ["app", "calc", "fmt"]))
        # The report says what was written, not what was asked.
        self.assertEqual([report["proposed_without_evidence"][key] for key in ("accepted_capabilities", "accepted_entries")],
                         [["app", "calc", "fmt"], 7])
        # The manifest is one a plan takes, and its capabilities are leaves a test can be designed for.
        plan = capabilities.plan_capabilities(self.root, accepted, scope_preset="all")
        self.assertIsNone(execution._unverifiable(plan, policy))
        self.assertEqual([node.get("interface_proposed") for node in plan["manifest"]["capabilities"]], [True, True, True])
        # Planning and a review say which contracts nothing showed.
        self.assertEqual(graph_contract.proposed_contracts(plan), ["app", "calc", "fmt"])
        self.assertEqual(graph_contract.notice(plan), graph_contract.PROPOSED_NOTICE % "app, calc, fmt")
        self.assertIn("Helper functions may be among them", graph_contract.notice(plan))
        core = capabilities.plan_capabilities(self.root, accepted, excluded=["fmt"])
        self.assertEqual(graph_contract.proposed_contracts(core), ["app", "calc"])  # of the selection alone
        # Review G-14: the notice names every marked capability of the manifest, since whoever selects all
        # features on the page submits them too; the ones the opening selection leaves out are said apart.
        self.assertEqual(graph_contract.proposed_contracts(core, everywhere=True), ["app", "calc", "fmt"])
        self.assertEqual(graph_contract.notice(core), graph_contract.PROPOSED_NOTICE
                         % "app, calc, fmt (of which the selection this plan opens with leaves out fmt)")
        # The page is given the mark with the entries, and nothing else new.
        shown = {node["id"]: node for node in public_view._public_plan(plan)["capabilities"]}
        self.assertEqual((shown["calc"]["interface_proposed"], shown["calc"]["interface"]), (True, PROPOSED["calc"]))
        with self.assertRaisesRegex(ValueError, "accept_proposed must be true or false"):
            graph_contract.convert(self.root, self.manifest(), accept_proposed="yes")

    def test_the_manifest_a_conversion_wrote_takes_the_proposal_when_converted_again(self):
        # Review G-4. The default order: convert, read the proposal, convert the manifest in hand again with
        # accept_proposed. Every capability of that manifest carries the declaration the first conversion wrote
        # (internal, no entry), which counted as its owner's: nothing was written, and the report said
        # ``accepted: true``.
        first, _ = graph_contract.convert(self.root, self.manifest())
        again, report = graph_contract.convert(self.root, first, accept_proposed=True)
        self.assertEqual([(node["id"], node["surface"], node["interface"], node.get("interface_proposed"))
                          for node in again["capabilities"]],
                         [(key, "external", PROPOSED[key], True) for key in ("app", "calc", "fmt")])
        told = report["proposed_without_evidence"]
        self.assertEqual((told["accepted"], told["accepted_capabilities"], told["accepted_entries"],
                          report["external_capabilities"]), (True, ["app", "calc", "fmt"], 7, 3))
        # Asked, with nothing that could be written (review G-15: the field is there whenever something was
        # offered or left out for want of room): the report does not say accepted.
        with mock.patch.object(graph_contract, "MAX_PROPOSED_ENTRIES", 0):
            result, report = graph_contract.convert(self.root, self.manifest(), accept_proposed=True)
        told = report["proposed_without_evidence"]
        self.assertEqual((told["capabilities"], told["entries"], told["left_out"], told["accepted"],
                          told["accepted_capabilities"], {node["surface"] for node in result["capabilities"]}),
                         ({}, 0, 7, False, [], {"internal"}))

    def test_a_selection_without_a_check_is_refused_where_the_design_does_not_run_at_all(self):
        # Review G-17. An accepted proposal makes capabilities a test can be designed for; where the review
        # has no leaf test policy, or its policy turns the design off, and the selection retains no check,
        # nothing verifies it either, and a controller job of it started.
        accepted, _ = graph_contract.convert(self.root, self.manifest(), accept_proposed=True)
        plan = capabilities.plan_capabilities(self.root, accepted, scope_preset="all")
        on = {"runner_argv": [sys.executable, "-c", "pass"],
              "test_template": {"argv": [sys.executable, "-m", "pytest", "{test_file}", "--junitxml={junit_path}"]}}
        self.assertIsNone(execution._unverifiable(plan, validate_policy(on)))
        for label, policy in (("no policy", None), ("design off", validate_policy({**on, "design": False}))):
            with self.subTest(policy=label):
                self.assertRegex(execution._unverifiable(plan, policy),
                                 "^Nothing would verify a rewrite of this selection: it retains no check, and no test "
                                 "is designed for it, because the review has no leaf test policy or its policy turns "
                                 "the test design off")
        # A selection that retains a check is not judged, as before.
        check = {"name": "adds", "argv": [sys.executable, "-c", "from pkg.calc import add; print(add(1, 2))"],
                 "capabilities": ["calc"], "compare": "output"}
        checked, _ = graph_contract.convert(self.root, self.manifest(checks=[check]))
        self.assertIsNone(execution._unverifiable(capabilities.plan_capabilities(self.root, checked, scope_preset="all"), None))
        # The Submit of a controller job, whose readiness audit only advises: refused, where it was queued.
        with mock.patch.object(ExecutionController, "_start", return_value=None):
            controller = self.controller(accepted, strategy="controller",
                                         controller_policy={"runner_argv": [sys.executable, "-c", "import sys; sys.stdin.read()"]})
            selection = {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": 50,
                         "locked": [], "excluded": []}
            with self.assertRaisesRegex(execution.SubmissionRefused, "no test is designed for it"):
                controller.submit(selection, "request-0001")

    def controller(self, manifest, strategy="fixed", **options):
        state = Path(tempfile.mkdtemp(prefix="state-", dir=self.base))
        return ExecutionController(self.root, manifest, state / "jobs", runner_argv=[sys.executable, "-c", "pass", "{worktree}"],
                                   allow_execution=True, strategy=strategy, **options)

    def test_the_review_page_counts_the_capabilities_whose_contract_is_a_proposal(self):
        # Review G-14: the page marked such a capability only in its own inspector. One line among the page's
        # notes counts them, whatever the page's selection is.
        accepted, _ = graph_contract.convert(self.root, self.manifest(), accept_proposed=True)
        counted = [line for line in execution_server._review_plan(self.controller(accepted))["limitations"]
                   if "proposal without evidence" in line]
        self.assertEqual(len(counted), 1)
        self.assertRegex(counted[0], "^3 capabilities of this manifest have an external contract that is a proposal "
                                     "without evidence: .* marked \"External contract \\(proposed\\)\" in its details")
        plain, _ = graph_contract.convert(self.root, self.manifest())
        self.assertEqual([line for line in execution_server._review_plan(self.controller(plain))["limitations"]
                          if "proposal without evidence" in line], [])

    def test_a_declaration_of_the_owners_stands_and_evidence_is_never_marked(self):
        # The owner wrote one capability's contract: that speaks for the package, and nothing is proposed or
        # marked, asked or not.
        declared = self.manifest()
        declared["capabilities"][1].update(surface="external", interface=["Public callable pkg.calc.add(a, b)"])
        result, report = graph_contract.convert(self.root, declared, accept_proposed=True)
        self.assertNotIn("proposed_without_evidence", report)
        self.assertEqual([(node["surface"], "interface_proposed" in node) for node in result["capabilities"]],
                         [("internal", False), ("external", False), ("internal", False)])
        # A package a test uses: its entries are evidence, and accepting changes nothing.
        used = self.repository({**PROJECT, "tests/test_calc.py": "from pkg.calc import add\n\n\ndef test_add():\n"
                                                                 "    assert add(1, 2) == 3\n"}, name="used")
        plain, _ = graph_contract.convert(used, self.manifest(), recover=False)
        asked, report = graph_contract.convert(used, self.manifest(), recover=False, accept_proposed=True)
        self.assertEqual((asked, "proposed_without_evidence" in report), (plain, False))

    def test_the_mark_is_true_on_an_external_capability_or_left_out(self):
        accepted, _ = graph_contract.convert(self.root, self.manifest(), accept_proposed=True)
        for wrong in ({"interface_proposed": False}, {"interface_proposed": "yes"},
                      {"interface_proposed": True, "surface": "internal", "interface": []}):
            manifest = json.loads(json.dumps(accepted))
            manifest["capabilities"][2].update(wrong)
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "interface_proposed is true|lists"):
                capabilities.plan_capabilities(self.root, manifest, scope_preset="all")
        # An owner who has reviewed the entries may take the mark off: the manifest is planned as any other.
        reviewed = json.loads(json.dumps(accepted))
        for node in reviewed["capabilities"]:
            del node["interface_proposed"]
        plan = capabilities.plan_capabilities(self.root, reviewed, scope_preset="all")
        self.assertEqual((graph_contract.proposed_contracts(plan), graph_contract.notice(plan)), ([], None))

    def test_the_tool_and_the_command_accept_the_proposal_when_asked(self):
        source = self.base / "manifest.json"
        source.write_text(json.dumps(self.manifest()))
        listed, by_tool, by_command = self.base / "listed.json", self.base / "tool.json", self.base / "command.json"
        report = mcp_server.propose_contract(str(self.root), str(source), str(listed))
        self.assertEqual((report["proposed_without_evidence"]["accepted"],
                          {node["surface"] for node in json.loads(listed.read_text())["capabilities"]}), (False, {"internal"}))
        report = mcp_server.propose_contract(str(self.root), str(source), str(by_tool), accept_proposed=True)
        self.assertEqual(report["proposed_without_evidence"]["accepted"], True)
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.assertEqual(main(["contract-propose", str(self.root), "--manifest", str(source), "--output",
                                   str(by_command), "--accept-proposed-names", "--json"]), 0)
        self.assertEqual(by_command.read_bytes(), by_tool.read_bytes())
        self.assertEqual([node.get("interface_proposed") for node in json.loads(by_tool.read_text())["capabilities"]],
                         [True, True, True])
        # From the manifest the first call wrote, as from the one it read (review G-4).
        from_written = self.base / "from-written.json"
        report = mcp_server.propose_contract(str(self.root), str(listed), str(from_written), accept_proposed=True)
        self.assertEqual((report["proposed_without_evidence"]["accepted_entries"],
                          [node.get("interface_proposed") for node in json.loads(from_written.read_text())["capabilities"]]),
                         (7, [True, True, True]))


if __name__ == "__main__":
    unittest.main()
