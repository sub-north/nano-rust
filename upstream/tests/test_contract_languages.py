# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversion and the languages of a project: what it reads evidence of, and what it leaves as it is."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_graph_contract import repository

from nanolize import capabilities, es_contract, execution, graph_contract
from nanolize.knowledge_operations import build_agent_knowledge

GO = {"go.mod": "module example\n", "main.go": "package main\n\nfunc main() { println(Double(2)) }\n",
      "util/double.go": "package main\n\nfunc Double(value int) int { return value * 2 }\n",
      "util/double_test.go": "package main\n\nimport \"testing\"\n\nfunc TestDouble(t *testing.T) {}\n",
      "data/table.json": "{\"a\": 1}\n"}
PYTHON = {**GO, "tools/gen.py": "def gen():\n    return 1\n", "tools/both.py": "def both():\n    return 2\n",
          "tools/both.go": "package main\n\nfunc Both() int { return 2 }\n", "tools/install.sh": "#!/bin/sh\necho installed\n",
          "web/style.css": "body { margin: 0 }\n",
          "tests/test_gen.py": "from tools.gen import gen\n\n\ndef test_gen():\n    assert gen() == 1\n"}
ES = {
    "package.json": json.dumps({"name": "fixture", "main": "./dist/index.js", "bin": {"fixture": "./dist/cli.js"},
                                "devDependencies": {"vitest": "^1.0.0"}}),
    "src/index.ts": 'export { add } from "./math";\n',
    "src/math.ts": "export function add(a: number, b: number) { return a + b; }\nexport function unused() { return 0; }\n",
    "src/text.ts": "export const join = (a: string, b: string) => a + b;\nexport const _hidden = 1;\n"
                   "export const upper = (a: string) => a.toUpperCase();\nexport const lower = (a: string) => a.toLowerCase();\n",
    "src/inner.ts": "export const inner = 1;\n",
    "src/cli.ts": "export function main() { return 0; }\n",
    "native/fast.go": "package fast\n\nfunc Fast() int { return 1 }\n",
    "native/glue.ts": "export const glue = () => 1;\n",
    "native/glue.go": "package fast\n\nfunc Glue() int { return 1 }\n",
    "tests/text.test.ts": 'import { expect, test } from "vitest";\nimport { join, _hidden, upper, lower } from "../src/text";\n'
                          'import { glue } from "../native/glue";\n'
                          'test("joins", () => { expect(join(upper("a"), lower("B")) + _hidden + glue()).toBe("Ab11"); });\n',
}


def manifest(nodes, checks, **fields):
    return {"schema_version": 1, "name": "Fixture", "goal": "Languages",
            "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True},
                             *({"id": name, "label": name.title(), "parent": "app", "paths": paths} for name, paths in nodes.items())],
            "checks": checks, **fields}


GO_MANIFEST = manifest({"main": ["main.go"], "util": ["util/double.go"]},
                       [{"name": "go", "argv": ["go", "test", "./..."], "capabilities": ["main", "util"]}])
PYTHON_MANIFEST = manifest(
    {"main": ["main.go"], "util": ["util/double.go"], "gen": ["tools/gen.py"], "both": ["tools/both.py", "tools/both.go"],
     "installer": ["tools/install.sh"], "style": ["web/style.css"]},
    [{"name": "go", "argv": ["go", "test", "./..."], "capabilities": ["main", "util", "both", "installer", "style"]},
     {"name": "gen", "argv": ["python", "-m", "pytest", "tests/test_gen.py"], "capabilities": ["gen"]}])
ES_MANIFEST = manifest(
    {"math": ["src/math.ts", "src/index.ts"], "text": ["src/text.ts"], "inner": ["src/inner.ts"], "cli": ["src/cli.ts"],
     "fast": ["native/fast.go"], "glue": ["native/glue.ts", "native/glue.go"]},
    [{"name": "vitest", "argv": ["node", "node_modules/vitest/vitest.mjs", "run"], "capabilities": ["math", "text", "inner", "cli", "glue"]},
     {"name": "go", "argv": ["go", "test", "./..."], "capabilities": ["fast"]}])
TEXT = ["Export _hidden of src/text.ts (constant)", "Export join of src/text.ts (function)",
        "Export lower of src/text.ts (function)", "Export upper of src/text.ts (function)"]


def nodes(result):
    return {node["id"]: (node.get("surface"), node.get("interface")) for node in result["capabilities"]}


class Repositories(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-languages-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def repository(self, name, files):
        (self.base / name).mkdir()
        return repository(self.base / name, files)


class PythonProjectTests(Repositories):
    def test_a_project_that_holds_python_is_converted_as_it_always_was(self):
        # Go, a shell script and a stylesheet beside Python: internal where nothing shows a user of them, as
        # before there was a word about other languages. The rule for them holds in a project without Python.
        root = self.repository("python", PYTHON)
        result, report = graph_contract.convert(root, PYTHON_MANIFEST)
        self.assertEqual(nodes(result), {
            "app": ("internal", []), "main": ("internal", []), "util": ("internal", []), "both": ("internal", []),
            "installer": ("internal", []), "style": ("internal", []), "gen": ("external", ["Public callable tools.gen.gen()"])})
        self.assertEqual([key for key in ("not_converted", "structure_kept", "es_modules", "truncated_names") if key in report], [])
        self.assertIn(graph_contract.PYTHON_STATIC, report["limitations"])
        proposal = graph_contract.propose(root, PYTHON_MANIFEST)
        self.assertEqual((proposal["read"], proposal["unread"]), ([], {}))
        # A manifest that owns no source at all is converted as it was too.
        result, report = graph_contract.convert(root, manifest({}, []))
        self.assertEqual((nodes(result), "not_converted" in report), ({"app": ("internal", [])}, False))


class PythonWithEsModulesTests(Repositories):
    def test_a_capability_of_typescript_alone_in_a_project_with_python_gets_its_evidence_and_the_report_says_so(self):
        # The one difference from a conversion that reads Python alone, which the first limitation states:
        # a capability that owns only TypeScript source is external where a test takes one of its exports.
        root = self.repository("both", {
            **PYTHON, "package.json": json.dumps({"name": "fixture", "devDependencies": {"vitest": "^1.0.0"}}),
            "web/app.ts": "export function app() { return 1; }\nexport function unused() { return 0; }\n",
            "web/app.test.ts": 'import { test } from "vitest";\nimport { app } from "./app";\ntest("app", () => { app(); });\n'})
        given = json.loads(json.dumps(PYTHON_MANIFEST))
        given["capabilities"].append({"id": "web", "label": "Web", "parent": "app", "paths": ["web/app.ts"]})
        result, report = graph_contract.convert(root, given)
        plain = nodes(graph_contract.convert(self.repository("plain", PYTHON), PYTHON_MANIFEST)[0])
        found = nodes(result)
        self.assertEqual(found.pop("web"), ("external", ["Export app of web/app.ts (function)"]))
        self.assertEqual(found, plain)  # every capability with Python source, and Go's, the script's, the stylesheet's
        self.assertIn(graph_contract.BOTH_READ, report["limitations"][0])
        self.assertNotIn("structure_kept", report)


class OtherLanguageTests(Repositories):
    def test_a_project_of_no_language_that_is_read_is_not_converted_and_its_keep_list_is_applied(self):
        root = self.repository("go", GO)
        given = build_agent_knowledge(root, GO_MANIFEST)["manifest"]
        result, report = graph_contract.convert(root, given, keep=["go.mod"], accept_proposed=True)
        self.assertEqual({key: value for key, value in result.items() if key not in ("carry", "carry_reasons")}, given)
        self.assertEqual((result["carry"], result["carry_reasons"]), (["go.mod"], {"go.mod": "owner_choice"}))
        self.assertIn("knowledge", result)
        self.assertEqual(report["not_converted"], graph_contract.NOT_CONVERTED % ".go")
        self.assertEqual((report["knowledge_library_removed"], report["external_capabilities"], report["internal_capabilities"],
                          report["checks_kept"], report["checks_left_out"]), (False, 0, 0, 1, {}))
        self.assertEqual([item["path"] for item in report["carried"]["files"]], ["go.mod"])
        self.assertNotIn("structure_kept", report)
        self.assertFalse(graph_contract.enabled(result))
        capabilities.plan_capabilities(root, result, excluded=[])
        self.assertEqual(graph_contract.propose(root, GO_MANIFEST)["unread"], {"main": [".go"], "util": [".go"]})
        # Without a keep list the manifest is the one given, and the written file says the same.
        self.assertEqual(graph_contract.convert(root, given)[0], given)
        written = graph_contract.convert_to(root, given, self.base / "out.json", keep=["go.mod"])
        self.assertEqual((written["status"], written["not_converted"], json.loads((self.base / "out.json").read_text())),
                         ("written", graph_contract.NOT_CONVERTED % ".go", result))
        # A manifest that declares a contract of its own is returned as it declares it.
        said = json.loads(json.dumps(GO_MANIFEST))
        said["capabilities"][1].update(surface="external", interface=["The program prints the doubled number"])
        self.assertEqual(graph_contract.convert(root, said)[0], said)
        self.assertIsNone(graph_contract.notice(capabilities.plan_capabilities(root, GO_MANIFEST, excluded=[])))


class EsModuleTests(Repositories):
    """A project of ES modules is converted by what its tests take and its package.json names."""

    def setUp(self):
        super().setUp()
        self.root = self.repository("es", ES)

    def test_a_capability_is_external_by_the_exports_its_users_take(self):
        result, report = graph_contract.convert(self.root, ES_MANIFEST)
        stands = graph_contract.STRUCTURE_STANDS % ".go"
        self.assertEqual(nodes(result), {
            "app": ("internal", []),
            # The package's entry point re-exports it: fixed for the entry point, for the capability that defines it.
            "math": ("external", ["Export add of src/index.ts (function)"]),
            # What a test takes, a private name too: the project's one test command runs every test file.
            "text": ("external", TEXT),
            "inner": ("internal", []),  # nothing shows a user of it
            "cli": ("external", ["Program src/cli.ts: the command fixture of the package"]),
            # Source that is not read keeps its structure: alone, and beside what is read of the capability.
            "fast": ("external", [stands]),
            "glue": ("external", [stands, "Export glue of native/glue.ts (function)"])})
        self.assertEqual(report["es_modules"], {
            "files": 5, "users": 1, "names": 6, "entry_points": ["src/index.ts"], "entry_points_not_found": [],
            "programs": ["src/cli.ts"], "private_names": ["src/text.ts:_hidden"], "unresolved": [], "unwritten": [], "unfollowed": [],
            "unfollowed_capabilities": [], "unreadable": []})
        self.assertEqual((report["structure_kept"], report["checks_kept"], "not_converted" in report, "truncated_names" in report),
                         (["fast", "glue"], 2, False, False))
        # The report says what was read of which language, and no longer "Python only" of a project without Python.
        self.assertEqual(report["limitations"][0], "Static: nothing of the project ran. No Python source was read: the "
                         "project holds none. Of TypeScript and JavaScript, 5 files were read by their imports and exports, "
                         "1 of them outside the source (tests, examples, scripts): an export is in the contract where one of "
                         "those or the package.json takes it. No other language was read. Review each capability's entries.")
        self.assertNotIn(graph_contract.PYTHON_STATIC, report["limitations"])
        self.assertIn(graph_contract.ES_CHECKS, report["limitations"])
        # The check names no test file (it runs them all), and Go's is of a language that is not read.
        self.assertEqual(report["checks_not_inspected"], ["go", "vitest"])
        self.assertTrue(any("the members of a class or of a namespace are not listed" in line for line in report["limitations"]))
        self.assertFalse(any("entry points" in line or "not followed" in line for line in report["limitations"]))
        self.assertEqual(graph_contract.es_names(result, {"text"}),
                         ["src/text.ts:_hidden", "src/text.ts:join", "src/text.ts:lower", "src/text.ts:upper"])
        plan = capabilities.plan_capabilities(self.root, result, excluded=[])
        self.assertEqual((graph_contract.words_only(plan), graph_contract.notice(plan)), ([], None))
        proposal = graph_contract.propose(self.root, ES_MANIFEST)
        self.assertEqual((proposal["read"], proposal["unread"]),
                         (["cli", "glue", "inner", "math", "text"], {"fast": [".go"], "glue": [".go"]}))
        # The owner's own word for a capability stands, whatever its source is.
        said = json.loads(json.dumps(ES_MANIFEST))
        said["capabilities"][5].update(surface="internal")
        self.assertEqual(nodes(graph_contract.convert(self.root, said)[0])["fast"], ("internal", None))

    def test_a_check_that_names_test_files_that_were_read_is_no_check_that_was_not_inspected(self):
        # Before, every vitest check was listed as not inspected, though the files it names were read and
        # what they import was written into the contract.
        def listed(*argvs, **fields):
            checks = [{"name": "c%d" % index, "argv": list(argv), "capabilities": ["text"], **fields} for index, argv in enumerate(argvs)]
            return graph_contract.convert(self.root, {**ES_MANIFEST, "checks": checks})[1]["checks_not_inspected"]
        vitest = ["node", "node_modules/vitest/vitest.mjs", "run"]
        self.assertEqual(listed([*vitest, "tests/text.test.ts"], [*vitest, "tests"], [*vitest, "tests/"]), [])
        self.assertEqual(listed(vitest, test_nodes=["tests/text.test.ts"]), [])
        # No test file named, a file that is not there, a source file, code in the command itself.
        self.assertEqual(listed(vitest, [*vitest, "tests/absent.test.ts"], [*vitest, "src/text.ts"], ["npm", "test"],
                                ["node", "-e", "require('./src/text')"]), ["c0", "c1", "c2", "c3", "c4"])
        # Each file a check names has to be one that was read, a directory's files all of them.
        files, check = {"tests/a.test.ts", "tests/b.test.ts", "tests/notes.md"}, {"argv": [*vitest, "tests"]}
        self.assertTrue(graph_contract._es_read(check, files, {"tests/a.test.ts", "tests/b.test.ts"}))
        self.assertFalse(graph_contract._es_read(check, files, {"tests/a.test.ts"}))
        self.assertFalse(graph_contract._es_read({"argv": [*vitest, "tests/notes.md"]}, files, files))
        self.assertEqual(graph_contract.static_limitation(3, {"files": 0, "users": 0}), graph_contract.PYTHON_STATIC)
        self.assertEqual(graph_contract.static_limitation(3, None), graph_contract.PYTHON_STATIC)
        self.assertRegex(graph_contract.static_limitation(3, {"files": 5, "users": 2}),
                         "^Static: nothing of the project ran. Of Python, 3 modules were read for their public names. Of "
                         "TypeScript and JavaScript, 5 files were read by their imports and exports, 2 of them outside.*"
                         "takes it. A capability that owns Python source is converted by it as in a project of Python "
                         "alone; one that owns only TypeScript or JavaScript source.*No other language was read")
        self.assertNotIn(graph_contract.BOTH_READ, graph_contract.static_limitation(0, {"files": 5, "users": 2}))

    def test_exports_that_do_not_fit_a_capability_s_list_are_not_freed(self):
        with patch.object(graph_contract, "MAX_ENTRIES", 2):
            result, report = graph_contract.convert(self.root, ES_MANIFEST)
        # Four exports and room for two entries: the first, and one that says the other three stand as they are.
        self.assertEqual(nodes(result)["text"], ("external", [TEXT[0], graph_contract.CUT_STANDS % 3]))
        self.assertEqual((report["truncated"], report["truncated_names"]),
                         ({"text": 3}, {"text": ["src/text.ts:join", "src/text.ts:lower", "src/text.ts:upper"]}))
        self.assertEqual(nodes(result)["glue"][1], [graph_contract.STRUCTURE_STANDS % ".go", "Export glue of native/glue.ts (function)"])

    def test_an_entry_point_without_a_source_file_and_an_import_that_is_not_followed_are_said(self):
        files = {**ES, "package.json": json.dumps({"name": "fixture", "main": "./dist/absent.js", "types": "./dist/index.d.ts",
                                                   "devDependencies": {"vitest": "1"}}),
                 "tests/alias.test.ts": 'import { inner } from "@/inner";\n'}
        root = self.repository("absent", files)
        result, report = graph_contract.convert(root, ES_MANIFEST)
        self.assertEqual((report["es_modules"]["entry_points"], report["es_modules"]["entry_points_not_found"]),
                         (["src/index.ts"], ["./dist/absent.js"]))  # the types name the source the main does not
        self.assertEqual((report["es_modules"]["unfollowed"], report["es_modules"]["unfollowed_capabilities"]),
                         (["tests/alias.test.ts: @/inner"], ["inner"]))
        # The capability the alias could reach is not internal: its structure stands.
        self.assertEqual(nodes(result)["inner"], ("external", [es_contract.UNFOLLOWED_STANDS % "@/inner"]))
        self.assertTrue(any("entry points of which no source file was found" in line for line in report["limitations"]))
        self.assertTrue(any("were not followed to a file" in line for line in report["limitations"]))
        said = graph_contract.notice(capabilities.plan_capabilities(root, result, excluded=[]))
        self.assertEqual(said, graph_contract.ENTRY_POINTS_NOTICE % "./dist/absent.js")

    def test_planning_says_to_convert_a_project_of_es_modules_and_not_one_of_another_language(self):
        said = graph_contract.notice(capabilities.plan_capabilities(self.root, ES_MANIFEST, excluded=[]))
        self.assertEqual(said, graph_contract.NO_CONTRACT_NOTICE)
        root = self.repository("other", {"native/fast.go": ES["native/fast.go"]})
        other = manifest({"fast": ["native/fast.go"]}, ES_MANIFEST["checks"][1:])
        self.assertIsNone(graph_contract.notice(capabilities.plan_capabilities(root, other, excluded=[])))
        self.assertEqual(graph_contract.convert(root, other)[1]["not_converted"], graph_contract.NOT_CONVERTED % ".go")

    def test_a_selection_nothing_verifies_is_told_of_the_conversion_where_it_reads_the_project(self):
        def refusal(*inventory):
            plan = {"checks": {"retained": []}, "selection": {"kept": ["leaf"]}, "inventory": list(inventory),
                    "capabilities": [{"id": "leaf", "parent": None, "files": list(inventory)}],
                    "manifest": {"capabilities": [{"id": "leaf"}]}}
            return execution._unverifiable(plan, None)
        hint = "or convert the manifest (nanolize contract-propose, MCP propose_contract)"
        self.assertIn(hint, refusal("src/a.ts"))
        self.assertIn(hint, refusal("tools/a.py"))
        self.assertIn(hint, refusal("main.go", "src/b.mjs"))
        self.assertNotIn(hint, refusal("main.go"))
        self.assertNotIn(hint, refusal("src/types.d.ts", "main.go"))

    def test_a_selection_of_internal_capabilities_is_told_the_entry_form_of_its_source(self):
        # Before, the refusal gave "Public callable pkg.name(arguments)" as the entry to write for every project: a
        # design of vitest or Jest files reads `Export name of path` entries alone (graph_contract.es_names).
        def refusal(*inventory):
            plan = {"checks": {"retained": []}, "selection": {"kept": ["leaf"]}, "inventory": list(inventory),
                    "capabilities": [{"id": "leaf", "parent": None, "files": list(inventory)}],
                    "manifest": {"capabilities": [{"id": "leaf", "surface": "internal"}]}}
            return execution._unverifiable(plan, None)
        dotted, exported = '"Public callable pkg.name(arguments)"', '"Export name of path/to/file.ts"'
        said = "interface entries such as %s, with surface external"
        self.assertIn(said % exported, refusal("src/a.ts"))
        self.assertNotIn("Public callable", refusal("src/a.ts", "main.go"))
        # The entry is not all a TypeScript or JavaScript selection without a check needs: no retained check starts
        # vitest or Jest, so the job has no command for a designed file. Before, the sentence promised the tests for
        # the entry alone. A Python selection is not told so: its Submit is refused for a missing template.
        needs = ("so that their tests are designed (for TypeScript or JavaScript source that also takes a "
                 "check_validation test_template of the runner the project has installed, vitest or Jest, since no "
                 "retained check starts one, and in the manifest the dependency_directories of the Node environment's "
                 "receipt, which planning adds by itself only where a check runs with that environment; where neither "
                 "runner is installed no test can be designed), or add a check")
        self.assertIn(needs, refusal("src/a.ts"))
        # The directories are part of the remedy: the job looks for the runner the template names in its tree and
        # in what the manifest lends, and a manifest without a check that runs with the Node environment is lent
        # nothing by planning. Before, a host that wrote the entry and passed the template got a job that designed
        # nothing (test_runner_not_installed).
        from nanolize import ecosystems, leaf_test_design, node_environment
        template = {"argv": list(ecosystems.get(ecosystems.NODE).designed_test["argv"]), "env": {}}
        with tempfile.TemporaryDirectory() as directory:
            tree, installed = Path(directory, "tree"), Path(directory, "env", "node_modules")
            tree.mkdir()
            (installed / "vitest").mkdir(parents=True)
            (installed / "vitest" / "vitest.mjs").write_text("")
            absent = leaf_test_design.runner_absent(template, tree, ())
            self.assertEqual((absent["runner"], absent["looked"]), ("vitest", ["the tree"]))
            lent = [{"path": "node_modules", "directory": str(installed)}]
            self.assertIsNone(leaf_test_design.runner_absent(template, tree, lent))
        self.assertIsNone(node_environment.lent_by_checks({"checks": []}))
        self.assertIn("so that their tests are designed, or add a check", refusal("tools/a.py"))
        self.assertIn(said % dotted + "; where a conversion finds names to propose", refusal("tools/a.py"))
        self.assertNotIn("Export name", refusal("tools/a.py"))
        self.assertIn(said % (dotted + " for Python source and " + exported + " for TypeScript or JavaScript source")
                      + "; where a conversion finds names to propose", refusal("tools/a.py", "src/b.mjs"))
        self.assertIn(said % dotted + ")", refusal("main.go"))  # as it was where neither is held
        # The example is itself an entry such a design reads.
        self.assertEqual(graph_contract.es_names({"capabilities": [{"id": "leaf", "interface": [exported.strip('"')]}]}),
                         ["path/to/file.ts:name"])

    def test_a_project_without_es_modules_reports_none(self):
        root = self.repository("plain", {"pkg/__init__.py": "__all__ = ['run']\n\n\ndef run():\n    return 1\n"})
        plain = {"schema_version": 1, "name": "P", "goal": "p", "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True, "paths": ["pkg/__init__.py"]}], "checks": []}
        result, report = graph_contract.convert(root, plain)
        self.assertEqual((result["capabilities"][0]["interface"], "es_modules" in report), (["Public callable pkg.run()"], False))


if __name__ == "__main__":
    unittest.main()
