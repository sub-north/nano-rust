# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An author of Node source is told of its self-check, its failed obligations and the verifier's files in
Node's words; an author of Python source reads what it always read."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import prompts, rewrite


def plan(files):
    return {"selection": {"kept": ["a", "b"]},
            "capabilities": [{"id": "a", "files": files}, {"id": "b", "files": []}, {"id": "left", "files": ["x.py"]}]}


def contract(files, argv):
    """The contract of a plan over a tree of ``files`` ({name: text}): one capability owns them all, and one
    check runs ``argv``."""
    from nanolize.capabilities import plan_capabilities
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        manifest = {"schema_version": 1, "name": "Fixture", "goal": "Words by ecosystem",
                    "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True,
                                      "paths": sorted(files)}],
                    "checks": [{"name": "runs", "capabilities": ["app"], "compare": "output", "argv": argv}]}
        return rewrite.contract(plan_capabilities(root, manifest, excluded=[]))


class NodeAuthorPromptTests(unittest.TestCase):
    def test_the_selections_ecosystem_is_that_of_the_source_its_capabilities_own(self):
        self.assertEqual(rewrite.selected_ecosystem(plan(["src/a.ts", "src/b.mjs", "src/types.d.ts"])), "node")
        self.assertEqual(rewrite.selected_ecosystem(plan(["pkg/a.py"])), "python")
        # A selection with any Python source is not Node's, nor is one of another language or of none.
        for files in (["src/a.ts", "tools/gen.py"], ["src/main.rs"], []):
            with self.subTest(files=files):
                self.assertNotEqual(rewrite.selected_ecosystem(plan(files)), "node")

    def test_a_node_authors_prompt_speaks_of_node_and_a_python_authors_is_as_it_was(self):
        python = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json")
        node = rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", ecosystem="node")
        self.assertEqual(rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", ecosystem="python"), python)
        # An author of Python reads the catalogue's own prompt, whose text holds the Python sentences in their
        # places: the pinned views of the author's prompts hold it to what it was before Node's words existed.
        catalogue = prompts.catalog()["prompts"]  # each text as its lines, however the file holds a line
        for line in catalogue["author.prompt"]["text"]:
            # A line with slots stands in the prompt as the words between them.
            for part in re.split(r"\$\{[a-z_]+\}", line):
                self.assertIn(part, python)
        # And the two passages that are slots of it since Node's words exist, as an author of Python reads them.
        for key in ("author.prompt.selfcheck", "author.prompt.failed_obligations"):
            for line in catalogue[key]["text"]:
                self.assertIn(line, python)
        # Nothing of pip, pyproject.toml or the interpreter's sentences is told to an author of Node source,
        # and nothing of Node's to an author of Python.
        for word in ("pip ", "pyproject", "DependencyUnresolved", "NoneType", "compiles your Python files", "relative/source.py"):
            self.assertIn(word, python)
            self.assertNotIn(word, node)
        for key in ("author.prompt.selfcheck.node", "author.prompt.failed_obligations.node"):
            self.assertIn(prompts.text(key), node)
            self.assertNotIn(prompts.text(key), python)
        for word in ("TypeScript", "built-in error of JavaScript", "RangeError", "An error itself carries no message", "transform_failed", "missing_module",
                     "entries of four kinds (compared, raised, transform_failed, missing_module)", '["relative/source.ts"]'):
            self.assertIn(word, node)
            self.assertNotIn(word, python)
        # The prompt names the kinds of an entry and where they stand, an installation obligation among the
        # places; what each kind means is said once, by the feedback that holds it (assertion_values). Before,
        # the prompt explained the four in words of its own, of which two were not so: a module that a file of
        # the check asks for names no file that asked, and a refused file stands on an installation obligation too.
        self.assertIn("and transform_failed on an installation obligation as well", node)
        for phrase in ("raised, the message of an error", "and the file that asked for it"):
            self.assertNotIn(phrase, node)
        # Both say what the fifth origin means: an error in a file of the original that the edition carries is
        # told so in every ecosystem, and before neither prompt named it.
        for prompt in (node, python):
            self.assertIn("carried a file of the original that your edition carries unchanged", prompt)
        # The self-check promises no more than it does in a job, and says why as it is: no workspace of a job
        # holds the project's tsconfig.json, which is the verifier's. It said "holds no installed TypeScript",
        # which is not so where the job's runner lends its sessions the project's installed packages.
        told = prompts.text("author.prompt.selfcheck.node")
        self.assertIn("In a job the compiler is not asked while no tsconfig.json lies at the top of the workspace: the "
                      "project's own is the verifier's file and is not there, whether or not the workspace is lent the "
                      "project's installed packages, and you write none.", told)
        # It said "unless you write a tsconfig.json at the top of the workspace yourself" and what such a file makes
        # the script do, in a prompt whose last line, verifier-files.json and reference.json tell the author to
        # write none; and the script asks the compiler for such a file only where a TypeScript is installed too.
        self.assertNotIn("tsconfig.json of yours", told)
        self.assertIn("write none of them", prompts.text("author.verifier_files.node"))
        from nanolize import verification
        self.assertTrue(verification.verifier_file("tsconfig.json", frozenset({"node"})))
        self.assertNotIn("no installed TypeScript", told)
        self.assertNotIn("cannot run this compiler", prompts.text("author.feedback.typescript_errors"))
        # Both authors are told, in the prompt's own sentence, what the self-check lists of the directories
        # that no candidate takes a file from.
        for prompt in (python, node):
            self.assertEqual(prompt.count("It also lists two kinds of files that no candidate takes: unmeasured_files"), 1)
        # The two prompts share everything around the three passages: the sentences before and after each.
        for shared in ("Before you finish, run python .nanolize-rewrite/selfcheck.py when that file is there: ",
                       " A clean report is no promise: the comparison decides.",
                       "When feedback identifies failed_obligations, repair the generated implementation of their capabilities.",
                       " Find the behavior a failed obligation checks in the knowledge records", "Map every selected capability"):
            self.assertEqual((python.count(shared), node.count(shared)), (1, 1), shared)
        # The three passages are slots of the prompt's entry, each filled for the selection's ecosystem, and the
        # two prompts differ in nothing else.
        swapped = python
        for ours, theirs in ((prompts.text("author.prompt.selfcheck"), prompts.text("author.prompt.selfcheck.node")),
                             (prompts.text("author.prompt.failed_obligations"), prompts.text("author.prompt.failed_obligations.node")),
                             ('["relative/source.py"]', '["relative/source.ts"]')):
            self.assertEqual(swapped.count(ours), 1, ours)
            swapped = swapped.replace(ours, theirs)
        self.assertEqual(swapped, node)
        self.assertEqual({"selfcheck", "failed_obligations", "source_file"} - set(prompts.entries()["author.prompt"]["slots"]), set())
        # No phrase of the prompt is searched for in code any more: Python's passages can be reworded, as any
        # other sentence of the prompt can, and an author of Node source still gets its prompt. Before, a
        # rewording of one of six phrases was a ValueError where every such author's prompt is built.
        entries = prompts.text

        def reworded(key):
            return "Other words." if key in ("author.prompt.selfcheck", "author.prompt.failed_obligations") else entries(key)
        with mock.patch.object(prompts, "text", reworded):
            self.assertEqual(rewrite.author_prompt("/w", "/w/contract.json", feedback_path="/w/feedback.json", ecosystem="node"), node)
            self.assertIn("selfcheck.py when that file is there: Other words. It also lists two kinds of files",
                          rewrite.author_prompt("/w", "/w/contract.json"))

    def test_a_contract_says_what_a_repair_is_told_beyond_a_comparison_only_where_it_can_be_told_it(self):
        # The first limitation of every contract says what a repair is told: what failed assertions compared.
        # A repair can be told more (``more`` below), and the sentence, which the host reads too, said nothing
        # of it. It says so where rewrite._told_more finds that it can, and in no other contract: one of Python
        # source and pytest checks is, to the byte, what it was.
        plain = rewrite.limitations()
        self.assertEqual(plain, rewrite.contract_wording()["limitations"])
        self.assertIn("; a repair is also told what the failed assertions of its failing cases compared. A delivery's result",
                      plain[0])
        more = (", and, of a check that Jest or vitest ran, the message of an error that a file of its tree raised and a "
                "module that was not found, and, of such a check or of a step that builds the project, a file of that tree "
                "that the project's transform refused.")
        self.assertNotIn("of its own", more)  # the refused file may be one the edition carries
        for source, argv, told in (("pkg/a.py", ["node", "--version", "--json", "--outputFile=report.json"], True),
                                   ("pkg/a.py", ["node", "--version", "--reporter=junit", "--outputFile=report.xml"], True),
                                   ("pkg/a.py", ["node", "--version", "--junitxml=report.xml"], False),
                                   ("pkg/a.py", ["node", "--version"], False),
                                   ("src/index.ts", ["node", "--version"], True)):   # no such report: the build's entry
            with self.subTest(source=source, argv=argv):
                text = "one = 1\n" if source.endswith(".py") else "export const one = 1\n"
                first, *rest = contract({source: text}, argv)["limitations"]
                self.assertEqual(rest, plain[1:])
                self.assertEqual(first, plain[0].replace(" compared.", " compared" + more) if told else plain[0])
        self.assertEqual(rewrite.limitations(True)[0].count(more), 1)

    def test_a_planned_selections_contract_says_node_only_where_its_source_is_all_nodes(self):
        # The contract's own words are the same for every selection (they are what they were); only the
        # ecosystem is named, and only for a selection whose source is all Node's.
        words = rewrite.contract_wording()["instructions"]
        node = contract({"src/index.ts": "export const one = 1\n"}, ["node", "--version"])
        self.assertEqual(node["ecosystem"], "node")
        self.assertEqual(node["instructions"], words)
        for files in ({"pkg/core.py": "VALUE = 1\n", "web/app.ts": "export {}\n"}, {"pkg/core.py": "VALUE = 1\n"}):
            with self.subTest(files=sorted(files)):
                other = contract(files, ["python3", "-c", "print(1)"])
                self.assertNotIn("ecosystem", other)
                self.assertEqual(other["instructions"], words)

    def test_every_author_of_a_tree_that_declares_node_is_told_which_of_its_files_are_the_verifiers(self):
        from nanolize import verification
        added = prompts.text("author.verifier_files.node")
        for word in ("package.json", "tsconfig.json", "lock file", "say so in your handoff", "reference.json"):
            self.assertIn(word, added)
        plain = rewrite.verifier_notice(["LICENSE"], counted=120)
        told = rewrite.verifier_notice(["LICENSE"], counted=120, node=True)
        self.assertEqual({key: value for key, value in told.items() if key != "node_project"}, plain)
        self.assertEqual(told["node_project"], added)
        self.assertEqual(list(plain), ["schema_version", "note", "paths", "size"])    # the notice as it always was

        def notice(files):
            original = {"snapshot": {"files": {name: {"kind": "source"} for name in files}}, "verification_inputs": {}}
            with mock.patch.object(verification, "_load_baseline", return_value=original):
                text, count = rewrite.verifier_files_text(["LICENSE"], {"original_baseline_path": "unused"})
            return json.loads(text)
        # By what the original declares (a manifest and source of that ecosystem), whatever is selected: a
        # selection of mostly Python in such a tree was never told (the words stood in a Node contract alone).
        for files in (["package.json", "src/index.ts", "LICENSE"], ["package.json", "pkg/core.py", "web/app.ts", "LICENSE"],
                      ["web/package.json", "pkg/core.py", "web/app.js", "LICENSE"]):
            with self.subTest(files=files):
                self.assertEqual(notice(files)["node_project"], added)
        # A tree that declares none: Node source without a package.json (a Python project's browser script),
        # and a package.json without Node source (the scripts of a tool). The notice is what it was.
        for files in (["pkg/core.py", "static/app.js", "LICENSE"], ["package.json", "pkg/core.py", "LICENSE"], ["pkg/core.py", "LICENSE"]):
            with self.subTest(files=files):
                self.assertEqual(notice(files), rewrite.verifier_notice(["LICENSE"]))

    def test_the_contract_names_the_ecosystem_only_for_a_node_selection_and_the_prompt_follows_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            control = root / rewrite.CONTROL
            control.mkdir()
            paths = {"worktree": str(root), "plan_path": str(control / "contract.json"),
                     "feedback_path": str(control / "feedback.json")}
            for body, word in (({"schema_version": 1}, "relative/source.py"), ({"ecosystem": "node"}, "relative/source.ts"),
                               ({"ecosystem": "rust"}, "relative/source.py"), ("not an object", "relative/source.py")):
                with self.subTest(body=body):
                    (control / "contract.json").write_text(json.dumps(body))
                    self.assertIn(word, rewrite.runner_prompt(paths))


if __name__ == "__main__":
    unittest.main()
