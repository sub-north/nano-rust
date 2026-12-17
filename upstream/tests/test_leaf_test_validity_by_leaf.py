# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The knockout's language decisions are taken leaf by leaf (leaf_test_validity): in a selection that holds
Python source, a leaf of JavaScript or TypeScript and a leaf of a compiled language are judged as the same
leaf is in a selection without Python, and every other leaf exactly as it always was."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import leaf_test_validity as validity
from nanolize.capabilities import plan_capabilities

POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 300, "strict": False, "max_workers": 1,
          "knockout_scope": "declared"}
CPP_SHELL = {"build_shells": {"cpp": {"kind": "cmake", "subdirectory": ".", "targets": ["core"]}}}


def node(identifier, files, parent="app"):
    return {"id": identifier, "label": identifier, "parent": parent, "files": list(files), "required": False}


def plan(nodes, manifest=None, tokens=None, kept=None):
    nodes = [node("app", [], None), *nodes]
    return {"capabilities": nodes, "selection": {"kept": [item["id"] for item in nodes] if kept is None else ["app", *kept]},
            "manifest": manifest or {}, "checks": {"retained": []},
            **({"size_measurement": {"inventory": {name: {"category": "source", "tokens": size}
                                                   for name, size in tokens.items()}}} if tokens else {})}


class WhoseLeafTests(unittest.TestCase):
    """Plans written by hand; nothing is read from a tree and nothing runs."""

    NODES = [node("web", ["web/app.ts", "web/view.tsx"]), node("both", ["tools/gen.mjs", "tools/gen.py"]),
             node("tool", ["tool/main.go"]), node("types", ["types/index.d.ts"]), node("core", ["pkg/core.py"]),
             node("ruby", ["bin/run.rb"]), node("kern", ["k/ops.cpp", "k/gen.py"]), node("page", ["ui/x.ts", "ui/gen.py"])]
    TOKENS = {"web/app.ts": 100, "web/view.tsx": 100, "tools/gen.mjs": 100, "tools/gen.py": 100, "tool/main.go": 100,
              "types/index.d.ts": 100, "pkg/core.py": 100, "bin/run.rb": 100, "k/ops.cpp": 990, "k/gen.py": 10,
              "ui/x.ts": 950, "ui/gen.py": 50}
    WITHOUT_PYTHON = ["web", "tool", "types", "ruby"]

    def files(self, made, **options):
        return {leaf: list(files) for leaf, files in validity.knockout_sources(made, ".", **options).items()}

    def test_in_a_selection_with_python_a_leaf_of_another_language_is_told_apart_by_its_own_source(self):
        named = plan(self.NODES, CPP_SHELL, self.TOKENS)
        self.assertTrue(validity.python_plan(named))
        self.assertEqual(validity.foreign_leaves(named), {"web": "node", "tool": "go", "types": "node", "kern": "cpp", "page": "node"})
        self.assertEqual(validity.python_leaves(named), {"both", "core", "ruby"})
        self.assertEqual(validity.es_leaves(named), {"web", "types", "page"})
        self.assertEqual([validity.es_knocked(named, leaf) for leaf in ("web", "both", "tool", "page")], [True, False, False, True])
        self.assertTrue(validity.es_knocked(named))
        # A C++ leaf with a script is C++'s only where the manifest names the build shell: else it is the Python
        # leaf it was, and is knocked out exactly as it was.
        plain = plan(self.NODES, None, self.TOKENS)
        self.assertEqual(validity.foreign_leaves(plain), {"web": "node", "tool": "go", "types": "node", "page": "node"})
        self.assertEqual(validity.python_leaves(plain), {"both", "core", "ruby", "kern"})
        # A selection of Python leaves alone has none, and asks for no ES module.
        python = plan(self.NODES, CPP_SHELL, self.TOKENS, kept=["both", "core", "ruby"])
        self.assertEqual((validity.foreign_leaves(python), validity.es_leaves(python), validity.es_knocked(python)), ({}, frozenset(), False))

    def test_in_a_selection_without_python_every_leaf_is_what_it_always_was(self):
        other = plan(self.NODES, CPP_SHELL, self.TOKENS, kept=self.WITHOUT_PYTHON)
        self.assertFalse(validity.python_plan(other))
        self.assertEqual(validity.foreign_leaves(other), {})
        self.assertEqual(validity.python_leaves(other), set(self.WITHOUT_PYTHON))
        self.assertEqual(validity.es_leaves(other), set(self.WITHOUT_PYTHON))
        self.assertTrue(validity.es_knocked(other) and validity.es_knocked(other, "tool"))
        self.assertEqual(self.files(other, node=True), {"web": ["web/app.ts", "web/view.tsx"], "tool": [], "types": [], "ruby": []})
        self.assertEqual(validity.nothing_to_knock_out(other, {leaf: [] for leaf in self.WITHOUT_PYTHON}), {"tool", "ruby"})
        # (asked without a leaf of a plan that selects nothing: the selection's answer, as it always was)
        self.assertTrue(validity.es_knocked({"capabilities": [], "selection": {"kept": []}, "manifest": {}}))

    def test_each_knockout_takes_the_leaves_that_are_its_language_s(self):
        named = plan(self.NODES, CPP_SHELL, self.TOKENS)
        # The Python knockout: the Python leaves' files, also beside ES modules, and no script of a leaf of another
        # language. The ES knockout: the modules of the leaves that are Node's, and no module of a Python leaf.
        self.assertEqual(self.files(named, node=True), {
            "web": ["web/app.ts", "web/view.tsx"], "both": ["tools/gen.py"], "tool": [], "types": [], "core": ["pkg/core.py"],
            "ruby": [], "kern": [], "page": ["ui/x.ts"]})
        self.assertEqual(self.files(named), {
            "web": [], "both": ["tools/gen.py"], "tool": [], "types": [], "core": ["pkg/core.py"], "ruby": [], "kern": [], "page": []})
        sources = validity.knockout_sources({**named, "inventory": dict.fromkeys(self.TOKENS, {})}, ".", node=True)
        self.assertEqual({leaf: files.beside for leaf, files in sources.items() if files.beside},
                         {"web": ["tools/gen.mjs", "ui/x.ts"], "page": ["tools/gen.mjs", "web/app.ts", "web/view.tsx"]})
        # Without the named shell the C++ leaf's script is knocked out as on main.
        self.assertEqual(self.files(plan(self.NODES, None, self.TOKENS), node=True)["kern"], ["k/gen.py"])
        # Why a leaf without a file to knock out has none: the reason that names no language for the leaf of
        # modules, the one every other leaf always had.
        self.assertEqual([validity._no_source(named, leaf) for leaf in ("web", "both", "tool", "ruby")],
                         ["no_exclusive_source", "no_exclusive_python_source", "no_exclusive_python_source",
                          "no_exclusive_python_source"])
        # A leaf that owns no file alone has no language of its own: in a selection with Python it is what it
        # always was there, though the modules of the leaf beside it are knocked out.
        shared = plan([node("left", ["s/a.ts"]), node("right", ["s/a.ts"]), node("web", ["web/app.ts"]), node("core", ["core.py"])])
        self.assertEqual((validity.es_leaves(shared), [validity._no_source(shared, leaf) for leaf in ("left", "web")]),
                         ({"web"}, ["no_exclusive_python_source", "no_exclusive_source"]))
        # The functions a graph contract assigns a leaf in a Python file it shares are knocked out for a Python
        # leaf, and not for a leaf of another language.
        assigned = {"kern": {"pkg/shared.py": ["f"]}, "core": {"pkg/shared.py": ["g"]}}
        with patch.object(validity, "contract_functions", lambda made, root: assigned):
            sources = validity.knockout_sources(named, ".")
        self.assertEqual((list(sources["kern"]), sources["kern"].only, list(sources["core"]), sources["core"].only),
                         ([], None, ["pkg/core.py", "pkg/shared.py"], {"pkg/shared.py": ["g"]}))

    def test_a_leaf_of_a_compiled_language_has_nothing_to_knock_out_whatever_the_selection_holds(self):
        named = plan(self.NODES, CPP_SHELL, self.TOKENS)
        sources = validity.knockout_sources(named, ".", node=True)
        # The Go leaf and the C++ leaf (its script is no source of its language): no knockout says anything of
        # them. Not a leaf of modules (it is judged by knockouts), not one of declarations alone, and neither a
        # Python leaf nor a leaf of no language of the table, which are judged in a selection with Python as
        # they always were.
        self.assertEqual(validity.nothing_to_knock_out(named, sources), {"tool", "kern"})
        self.assertEqual(validity.nothing_to_knock_out(named, sources, {"kern": ["k/ops.so"]}), {"tool"})
        self.assertEqual(validity.nothing_to_knock_out(named, {**sources, "tool": ["tool/main.go"]}), {"kern"})
        # Without the named shell the C++ leaf with the script is a Python leaf: none of these.
        plain = plan(self.NODES, None, self.TOKENS)
        self.assertEqual(validity.nothing_to_knock_out(plain, validity.knockout_sources(plain, ".", node=True)), {"tool"})


class MixedProject(unittest.TestCase):
    """A Python project with a capability in JavaScript and one in C, each with checks that are Python commands
    reading the tree: nothing but Python is needed to run this."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "project"
        files = {"core.py": "def run(value):\n    return value * 2\n",
                 "web/app.js": "export function twice(value) {\n  return value * 2;\n}\n",
                 "native/kernel.c": "int twice(int value) { return value * 2; }\n",
                 ".gitignore": "build\n"}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        reads = [sys.executable, "-B", "-c"]
        self.manifest = {
            "schema_version": 1, "name": "Fixture", "goal": "Judge each leaf by its language",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True},
                {"id": "core", "label": "Core", "parent": "app", "required": True, "paths": ["core.py"]},
                {"id": "web", "label": "Web", "parent": "app", "paths": ["web/app.js"]},
                {"id": "kernel", "label": "Kernel", "parent": "app", "paths": ["native/kernel.c"]}],
            "checks": [
                {"name": "core-output", "capabilities": ["core"], "compare": "output", "env": {"PYTHONPATH": "."},
                 "argv": [*reads, "from core import run; print(run(3))"]},
                # A stand-in for a check that runs the module: it fails where the module's function would throw.
                {"name": "web-reads", "capabilities": ["web"],
                 "argv": [*reads, "import pathlib\ntext = pathlib.Path('web/app.js').read_text()\n"
                                  "assert 'twice' in text and 'nanolize knockout' not in text, 'the function throws'\n"]},
                {"name": "web-blind", "capabilities": ["web"], "argv": [*reads, "print('ok')"]},
                # It passes in the checkout alone: it needs what a build left there, which no export holds.
                {"name": "kernel-built", "capabilities": ["kernel"],
                 "argv": [*reads, "import pathlib\nassert pathlib.Path('build/kernel.o').is_file(), 'not built'\n"]}]}
        for argv in (["init", "-q", "--initial-branch=main"], ["add", "."],
                     ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "original"]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        (self.root / "build").mkdir()
        (self.root / "build/kernel.o").write_text("built here, in no commit\n")

    def baseline(self, **policy):
        made = plan_capabilities(self.root, self.manifest, excluded=[])
        return scoped.capture_capability_baseline(self.root, made, allow_execution=True, check_validation={**POLICY, **policy})

    def test_a_leaf_of_modules_in_a_python_project_is_knocked_out_in_its_modules(self):
        baseline = self.baseline()
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["web-reads"], {"web": {"outcome": "killed", "kill_kind": "behavior", "functions_from": "reader"}})
        self.assertEqual(matrix["web-blind"]["web"]["outcome"], "survived")
        # The Python leaf beside it is knocked out as it always was.
        self.assertEqual(matrix["core-output"]["core"]["kill_kind"], "behavior")
        self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["web"], ["web-reads"])
        self.assertIn(("check_not_discriminative", "web-blind"),
                      {(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"]})
        # The record says both: what it said of the Python files, and what was done to the modules of this leaf.
        limitations = baseline["validity"]["limitations"]
        self.assertEqual(limitations[0], "Knockouts replace function bodies of Python files owned by one selected leaf; "
                                         "shared files and other languages are not assessed.")
        self.assertEqual(limitations[2], validity.ES_BY_LEAF)
        self.assertTrue(validity.ES_BY_LEAF.startswith("In a selection with Python source, the JavaScript and TypeScript files that a "
                                                       "selected leaf of those languages owns alone"))
        self.assertEqual(validity.ES_BY_LEAF.split(" are knocked out against every check: ", 1)[1],
                         validity.ES_MODULES.split(" are knocked out against every check: ", 1)[1])

    def test_a_leaf_in_c_of_a_python_project_counts_by_its_own_check_as_in_a_project_of_its_language(self):
        # Before, one Python file in the selection made the C leaf a leaf of a Python project: its check had to
        # pass in a pristine export, which a check that needs the built tree never does, and the leaf had no
        # valid test. It has nothing a knockout could rewrite, there as in a project without Python.
        for policy in ({}, {"light_seconds": 0}):
            baseline = self.baseline(**policy)
            self.assertEqual(baseline["validity"]["matrix"]["kernel-built"], {"kernel": {
                "outcome": "not_assessable", "reason": "no_exclusive_python_source", "nothing_to_knock_out": True}})
            self.assertEqual(baseline["leaf_coverage"]["valid_tests"]["kernel"], ["kernel-built"])
            self.assertNotIn("kernel", baseline["leaf_coverage"]["missing"])
        self.assertIn(("leaf_knockout_not_assessable", "kernel-built"),
                      {(issue["code"], issue["check"]) for issue in baseline["validity"]["issues"]})


if __name__ == "__main__":
    unittest.main()
