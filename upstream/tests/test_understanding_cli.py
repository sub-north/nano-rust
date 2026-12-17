# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``nanolize bind-understanding``: what it writes, what it answers, what it refuses before it writes."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import understanding_fixture as shapes

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ["codegraph.db", "codegraph.log", "receipt.json", "status.json"]  # what a build leaves in a store's entry


def prepare_project(base):
    """The sample project with its index in the store of a state directory, and its manifest in a
    file under the project's .nanolize directory: (root, state directory, manifest file)."""
    root, index, _ = shapes.checkout(base)
    state = Path(base) / "state"
    shapes.store(state, index, root=root)
    notes = root / ".nanolize" / "notes"
    notes.mkdir(parents=True)
    (notes / "manifest.json").write_text(json.dumps(shapes.manifest()))
    return root, state, notes / "manifest.json"


class UnderstandingCliTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-understanding-cli-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root, self.state, self.manifest = prepare_project(self.base)
        self.notes = self.manifest.parent

    def cli(self, *args):
        environment = {**os.environ, "PYTHONPATH": os.pathsep.join(
            item for item in (str(ROOT / "src"), os.environ.get("PYTHONPATH", "")) if item)}
        process = subprocess.run([sys.executable, "-m", "nanolize", *map(str, args), "--json"],
            capture_output=True, text=True, timeout=120, env=environment)
        self.assertTrue(process.stdout, process.stderr)
        return process.returncode, json.loads(process.stdout)

    def bind(self, output, *more):
        return self.cli("bind-understanding", self.root, "--manifest", self.manifest, "--output", output,
                        "--state-root", self.state, *more)

    def test_a_manifest_is_bound_written_and_planned_like_the_unbound_one(self):
        before = self.manifest.read_bytes()
        code, answer = self.bind(self.notes / "bound.json")
        self.assertEqual(code, 0, answer)
        self.assertEqual((answer["operation"], answer["status"]), ("understanding_binding", "bound"))
        self.assertEqual(self.manifest.read_bytes(), before, "the manifest that was given is not changed")
        bound = json.loads((self.notes / "bound.json").read_text())
        self.assertEqual({key: value for key, value in bound.items() if key != "understanding"}, shapes.MANIFEST)
        self.assertEqual({(item["source"], item["target"]): (item["counts"], item["from_init"], item["modules"])
                          for item in bound["understanding"]["relations"]}, shapes.RELATIONS)
        # The report lies beside the index, named by the digest of the manifest it belongs to.
        report_path = Path(answer["report_path"])
        self.assertEqual(report_path, self.state / "code-index" / "tree" / ("binding-" + answer["manifest_sha256"][:16] + ".json"))
        report = json.loads(report_path.read_text())
        self.assertEqual(set(report) >= {"sites", "hints", "not_indexed", "declared_without_edge", "undeclared_pairs"}, True)
        self.assertNotIn("index_path", report)
        self.assertEqual(sorted(path.name for path in report_path.parent.iterdir()),
                         [report_path.name, *ENTRY])
        # The answer repeats the counts and the first entries of the lists, not the manifest or the sites.
        self.assertEqual(answer["manifest_path"], str(self.notes / "bound.json"))
        self.assertEqual(answer["undeclared_pairs"], ["core -> circle", "core -> plugins", "core -> square", "render -> draw"])
        self.assertEqual((answer["declared_without_edge"], answer["hint_only_pairs"], answer["not_indexed"]),
                         (["draw -> base"], ["tools -> base"], ["scripts/build.sh"]))
        self.assertEqual(answer["counts"], {**report["counts"], "undeclared_pairs": 4, "declared_without_edge": 1,
                                            "hint_only_pairs": 1, "not_indexed": 1})
        self.assertEqual(answer["coverage"], bound["understanding"]["coverage"])
        self.assertNotIn("manifest", answer)
        self.assertNotIn("sites", answer)
        self.assertIn("plan_capabilities", answer["next_step"])
        # The written manifest plans, to the selection of the unbound one, under the digest the report is named by.
        code, plan = self.cli("plan", self.root, "--capabilities", self.notes / "bound.json", "--retain", 50)
        self.assertEqual(code, 0, plan)
        code, plain = self.cli("plan", self.root, "--capabilities", self.manifest, "--retain", 50)
        self.assertEqual(code, 0, plain)
        self.assertEqual(plan["selection"], plain["selection"])
        self.assertEqual(plan["manifest_sha256"], answer["manifest_sha256"])
        self.assertEqual(plan["understanding"], bound["understanding"])
        # The same manifest bound again is the same manifest, and the report is the same file.
        code, again = self.bind(self.notes / "again.json")
        self.assertEqual(code, 0, again)
        self.assertEqual((self.notes / "again.json").read_bytes(), (self.notes / "bound.json").read_bytes())
        self.assertEqual(again["report_path"], answer["report_path"])

    def test_an_unbound_answer_is_no_failure_and_writes_nothing(self):
        (self.root / "shapes" / "extra.py").write_text("VALUE = 1\n")
        code, answer = self.bind(self.notes / "bound.json")
        self.assertEqual(code, 0, answer)
        self.assertEqual((answer["status"], answer["reason"]), ("unbound", "source_untracked"))
        self.assertIn("shapes/extra.py", answer["detail"])
        self.assertIn("A job does not start with such a file", answer["next_step"])
        self.assertEqual(answer["manifest_path"], str(self.manifest))  # the manifest to go on with
        self.assertFalse((self.notes / "bound.json").exists())
        self.assertEqual(sorted(path.name for path in (self.state / "code-index" / "tree").iterdir()), ENTRY)
        (self.root / "shapes" / "extra.py").unlink()
        # No index in the state directory.
        code, answer = self.cli("bind-understanding", self.root, "--manifest", self.manifest,
                                "--output", self.notes / "bound.json", "--state-root", self.base / "no-state")
        self.assertEqual((code, answer["status"], answer["reason"]), (0, "unbound", "index_missing"))
        self.assertIn("build_code_index", answer["next_step"])
        self.assertFalse((self.notes / "bound.json").exists())

    def test_the_output_is_looked_at_before_anything_is_bound(self):
        occupied = self.notes / "occupied.json"
        occupied.write_text("keep me")
        for output, said in ((occupied, "exists already"), (self.root / "bound.json", "outside the repository"),
                             (self.root / "shapes" / "bound.json", "outside the repository"),
                             (self.notes / "bound.txt", ".json"), (self.notes / "absent" / "bound.json", "does not exist")):
            with self.subTest(output=output.name):
                code, error = self.bind(output)
                self.assertEqual(code, 2, error)
                self.assertIn(said, error["message"])
        self.assertEqual(occupied.read_text(), "keep me")
        self.assertFalse((self.root / "bound.json").exists())
        self.assertEqual(sorted(path.name for path in (self.state / "code-index" / "tree").iterdir()), ENTRY)
        # Outside the repository is as good as under its .nanolize directory.
        code, answer = self.bind(self.base / "bound.json")
        self.assertEqual((code, answer["status"]), (0, "bound"))

    def test_a_manifest_that_is_none_is_refused(self):
        link = self.notes / "link.json"
        link.symlink_to(self.manifest)
        code, error = self.cli("bind-understanding", self.root, "--manifest", link, "--output", self.notes / "bound.json",
                               "--state-root", self.state)
        self.assertEqual(code, 2)
        self.assertIn("non-symlink", error["message"])
        for raw, message in (('{"name": "a", "name": "b"}', "Duplicate JSON object key"),
                             ('{"retain": NaN}', "Non-finite JSON number"),
                             (json.dumps({**shapes.manifest(), "capabilities": []}), "capabilities")):
            with self.subTest(raw=raw[:20]):
                self.manifest.write_text(raw)
                code, error = self.bind(self.notes / "bound.json")
                self.assertEqual(code, 2)
                self.assertIn(message, error["message"])
        self.assertFalse((self.notes / "bound.json").exists())

    def test_the_answer_cuts_its_lists_and_a_failure_leaves_no_half_of_the_pair(self):
        from unittest.mock import patch
        from nanolize import cli_workflow, records

        store = self.state / "code-index" / "tree"
        with patch.object(cli_workflow, "BOUND_LISTED", 2):
            answer = cli_workflow.bind_understanding_artifacts(self.root, self.manifest, self.notes / "cut.json", self.state)
        self.assertEqual(answer["undeclared_pairs"], ["core -> circle", "core -> plugins"])  # two of four
        self.assertEqual(answer["counts"]["undeclared_pairs"], 4)                           # the count is whole
        self.assertEqual(len(json.loads(Path(answer["report_path"]).read_text())["undeclared_pairs"]), 4)
        Path(answer["report_path"]).unlink()
        # The report cannot be written: the manifest is taken back.
        with patch.object(records, "write_json", side_effect=PermissionError("read-only store")):
            with self.assertRaises(PermissionError):
                cli_workflow.bind_understanding_artifacts(self.root, self.manifest, self.notes / "bound.json", self.state)
        self.assertFalse((self.notes / "bound.json").exists())
        self.assertEqual(sorted(path.name for path in self.notes.iterdir()), ["cut.json", "manifest.json"])
        self.assertEqual(sorted(path.name for path in store.iterdir()), ENTRY)
        # A file that appears at the output path while the manifest is bound is never written over.
        real = cli_workflow.os.link

        def taken(source, target):
            Path(target).write_text("someone else's")
            return real(source, target)

        with patch.object(cli_workflow.os, "link", taken):
            with self.assertRaisesRegex(ValueError, "exists already"):
                cli_workflow.bind_understanding_artifacts(self.root, self.manifest, self.notes / "raced.json", self.state)
        self.assertEqual((self.notes / "raced.json").read_text(), "someone else's")
        self.assertEqual(sorted(path.name for path in self.notes.iterdir()), ["cut.json", "manifest.json", "raced.json"])
        self.assertEqual(sorted(path.name for path in store.iterdir()), ENTRY)

    def test_the_import_command_is_gone(self):
        process = subprocess.run([sys.executable, "-m", "nanolize", "import-understanding", str(self.root), "--json"],
                                 capture_output=True, text=True, timeout=60,
                                 env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        self.assertEqual(process.returncode, 2)
        self.assertIn("invalid choice", process.stderr)
        process = subprocess.run([sys.executable, "-m", "nanolize", "bind-understanding", "--help"],
                                 capture_output=True, text=True, timeout=60,
                                 env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        self.assertEqual(process.returncode, 0)
        for option in ("--manifest", "--output", "--state-root"):
            self.assertIn(option, process.stdout)
        self.assertNotIn("raphify", process.stdout)

    def test_the_sample_demo_binds_selects_and_verifies(self):
        # The demo is rebuilt on the sample project (examples/run_understanding_demo.py): it binds the
        # reviewed manifest to the recorded index, selects a scope and verifies a smaller edition.
        process = subprocess.run([sys.executable, str(ROOT / "examples/run_understanding_demo.py")],
            capture_output=True, text=True, timeout=180, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        result = json.loads(process.stdout)
        self.assertTrue(result["selection_round_trip_preserved"])
        self.assertTrue(result["shared_source_retained"])
        self.assertTrue(result["original_test_files_unchanged"])
        self.assertTrue(result["bound_twice_identical"])
        self.assertFalse(result["indexer_or_model_executed"])
        self.assertEqual(result["status"], "checks_passed")
        self.assertEqual(result["budget_status"], "met")
        self.assertTrue(result["obligation_ledger"]["complete"])
        self.assertEqual(result["understanding"]["provider"], "codegraph")
        self.assertTrue(result["understanding"]["relations"])
        size = result["actual_size"]
        self.assertEqual(size["metric"], "tokens")
        self.assertLessEqual(size["total_tokens"], size["target_tokens"])
        self.assertEqual(size["tokenizer"]["encoding"], "cl100k_base")
        evidence = json.loads(Path(result["verification"]).read_text())
        self.assertEqual(size["target_tokens"], evidence["plan"]["source_budget"]["target_tokens"])
        self.assertEqual(evidence["plan"]["understanding"]["schema_version"], 2)
        # The standalone demo retains its result for inspection; tests own cleanup.
        workspace = Path(result["workspace"])
        self.assertTrue(workspace.name.startswith("nanolize-understanding-demo-"))
        shutil.rmtree(workspace)


if __name__ == "__main__":
    unittest.main()
