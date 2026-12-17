# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller's round workspace and context (implementation plan S7, part D; controller-tools-design 4.2 and 4.8).

- The knowledge records split per capability (knowledge/<capability_id>.json, knowledge/_global.json) are written
  once per knowledge package into a cache under the job directory and hard-linked into every round's workspace; a
  round's snapshot allows exactly those links, and a round that changed its workspace drops the cache.
- Every round's context carries the delivery acceptance report of the current code, short, and after the seal the
  caps seal_contract found certain; computing them writes nothing.
- A later call of an answer may name the new result fields (REFERABLE): capture_baseline's leaves without a valid
  test are the leaves design_leaf_tests takes."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
import test_next_candidates as candidates
import test_next_loop as loop
from nanolize import execution, rewrite
from nanolize.job_tools import acceptance, history, read_state
from nanolize.strategies import Step, advice, controller


def package(capabilities):
    """A knowledge package as knowledge.read_knowledge_package returns one, for capability ids ``capabilities``."""
    contracts = [{"id": "c-" + name, "statement": "Keeps falsy values", "capabilities": [name], "evidence_ids": ["e-" + name]}
                 for name in capabilities]
    return {"capabilities": [{"id": name, "label": name.title()} for name in capabilities],
            "contracts": [*contracts, {"id": "g", "statement": "No network", "capabilities": [], "evidence_ids": []}],
            "relations": [{"source": capabilities[0], "target": capabilities[-1], "kind": "depends_on", "evidence_ids": []}],
            "evidence": [{"id": "e-" + name, "summary": "a test"} for name in capabilities],
            "blocking_issues": [], "package_sha256": "0" * 64, "rewrite_policy": {"p": 1}, "source_budget": {"b": 1},
            "requirement_evidence": {name: {"behavior": {"status": "stated"}} for name in capabilities}}


class RecordTests(unittest.TestCase):
    """controller._records and _snapshot on a job directory of their own."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.job_dir = Path(temporary.name)
        self.knowledge = history.knowledge_directory(self.job_dir)
        self.knowledge.mkdir(parents=True)

    def records(self, made, index="first"):
        (self.knowledge / "index.json").write_text(json.dumps({"package": index}))
        with patch("nanolize.knowledge.read_knowledge_package", return_value=made) as read:
            found = controller._records(self.job_dir)
        return found, read.call_count

    def test_the_records_are_split_once_per_package_and_linked_into_a_workspace(self):
        made = package(["core", "Index", "index", "CORE"])
        (cache, manifest), reads = self.records(made)
        self.assertEqual(reads, 1)
        # A name that would be another's where case does not count (or index.json) is the id and a digest behind "_".
        names = manifest["capabilities"]
        self.assertEqual((names["core"], manifest["global"]), ("core.json", "_global.json"))
        self.assertEqual(len({name.casefold() for name in names.values()} | {"index.json", "_global.json"}), 6)
        self.assertTrue(all(name.startswith("_") for key, name in names.items() if key != "core"))
        core = json.loads((cache / "core.json").read_text())
        self.assertEqual(([item["id"] for item in core["contracts"]], [item["id"] for item in core["evidence"]]),
                         (["c-core"], ["e-core"]))
        self.assertEqual((core["capability"]["id"], core["requirement_evidence"]), ("core", {"behavior": {"status": "stated"}}))
        self.assertEqual(len(core["relations"]), 1)  # it is a side of the package's one relation
        everywhere = json.loads((cache / "_global.json").read_text())
        self.assertEqual(([item["id"] for item in everywhere["global_contracts"]], everywhere["rewrite_policy"]),
                         (["g"], {"p": 1}))
        self.assertFalse(stat.S_IMODE((cache / "core.json").stat().st_mode) & 0o222)  # read-only
        # The same package again is the cache as it is: nothing is read or written.
        again, reads = self.records(made)
        self.assertEqual((again, reads), ((cache, manifest), 0))
        # Linked into a workspace: no copy, and the snapshot binds the links' bytes.
        workspace = self.job_dir / "controller" / "0001" / "workspace"
        (workspace / "knowledge").mkdir(parents=True)
        for name in [manifest["global"], *names.values()]:
            controller._place(cache / name, workspace / "knowledge" / name)
        placed = workspace / "knowledge" / "core.json"
        self.assertEqual(placed.stat().st_ino, (cache / "core.json").stat().st_ino)
        self.assertFalse(placed.is_symlink())
        before = controller._snapshot(self.job_dir, workspace)
        self.assertIn("knowledge/core.json", before)
        with self.assertRaisesRegex(ValueError, "ordinary non-linked"):
            rewrite.authoring_snapshot(workspace)  # without the cache's links allowed
        # A process reads them as any file of the workspace.
        read = subprocess.run([sys.executable, "-c", "import sys; print(open(sys.argv[1]).read()[:1])", str(placed)],
                              capture_output=True, text=True, check=True)
        self.assertEqual(read.stdout.strip(), "{")
        # Another hard link is refused as before; changed bytes change the snapshot.
        (workspace / "note.txt").write_text("a note")
        os.link(workspace / "note.txt", workspace / "note-again.txt")
        with self.assertRaisesRegex(ValueError, "ordinary non-linked"):
            controller._snapshot(self.job_dir, workspace)
        for name in ("note.txt", "note-again.txt"):
            (workspace / name).unlink()
        self.assertEqual(controller._snapshot(self.job_dir, workspace), before)
        os.chmod(placed, 0o644)
        placed.write_text("{}")
        self.assertNotEqual(controller._snapshot(self.job_dir, workspace), before)

    def test_another_package_is_split_anew_and_the_earlier_cache_goes(self):
        (first, _), _ = self.records(package(["core"]))
        workspace = self.job_dir / "kept"
        workspace.mkdir()
        controller._place(first / "core.json", workspace / "core.json")
        (second, manifest), reads = self.records(package(["core", "extra"]), index="second")
        self.assertEqual(reads, 1)
        self.assertNotEqual(first, second)
        self.assertEqual(sorted(path.name for path in (self.job_dir / "controller" / controller.KNOWLEDGE).iterdir()),
                         [second.name])
        self.assertEqual(sorted(manifest["capabilities"]), ["core", "extra"])
        self.assertEqual(json.loads((workspace / "core.json").read_text())["contracts"][0]["id"], "c-core")  # kept

    def test_a_cache_removed_in_part_is_written_anew(self):
        # Review: a worker killed while it removed the cache (shutil.rmtree, after a round that wrote into its
        # workspace) can leave its manifest with a record file gone. The cache was taken as it was, and linking the
        # missing file raised FileNotFoundError in every later round, a resume's too.
        made = package(["core", "extra"])
        (cache, manifest), _ = self.records(made)
        os.chmod(cache / "core.json", 0o644)
        (cache / "core.json").unlink()
        (again, listed), reads = self.records(made)
        self.assertEqual((again, listed, reads), (cache, manifest, 1))  # read and split again
        self.assertEqual(json.loads((cache / "core.json").read_text())["capability"]["id"], "core")
        self.assertEqual(sorted(path.name for path in (self.job_dir / "controller" / controller.KNOWLEDGE).iterdir()),
                         [cache.name])  # the staging directory took the cache's place
        (cache / controller.RECORD_FILES).write_text("[]")  # a manifest that is no manifest: written anew too
        self.assertEqual(self.records(made)[1], 1)
        self.assertEqual(self.records(made)[1], 0)  # and then taken as it is

    def test_a_package_that_cannot_be_read_whole_gives_no_records(self):
        (self.knowledge / "index.json").write_text("{}")
        with patch("nanolize.knowledge.read_knowledge_package", side_effect=ValueError("an older package")):
            self.assertIsNone(controller._records(self.job_dir))
        (self.knowledge / "index.json").unlink()
        self.assertIsNone(controller._records(self.job_dir))


class WorkspaceTests(loop.Loop, unittest.TestCase):
    def test_every_round_after_the_seal_holds_each_capabilitys_records_as_links_of_one_cache(self):
        seen = []
        inner = self.agent(loop.follow)

        def run(role, workspace, *arguments, **options):
            workspace = Path(workspace)
            knowledge = workspace / "knowledge"
            if (knowledge / "core.json").is_file():
                seen.append({"files": sorted(path.name for path in knowledge.iterdir()),
                             "inode": (knowledge / "core.json").stat().st_ino,
                             "links": (knowledge / "core.json").stat().st_nlink,
                             "core": json.loads((knowledge / "core.json").read_text()),
                             "index": json.loads((knowledge / "index.json").read_text())})
            return inner(role, workspace, *arguments, **options)
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=run):
            execution._pipeline(self.config)
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "completed_with_gaps")
        self.assertGreater(len(seen), 1)
        self.assertEqual(seen[0]["files"], ["_global.json", "app.json", "core.json", "index.json"])
        self.assertEqual(len({item["inode"] for item in seen}), 1)  # one cache for the job's one package
        self.assertTrue(all(item["links"] >= 2 for item in seen))
        caches = list((self.job_dir / "controller" / controller.KNOWLEDGE).iterdir())
        self.assertEqual(len(caches), 1)
        index = seen[-1]["index"]
        self.assertEqual(sorted(item["id"] for item in seen[-1]["core"]["contracts"]),
                         sorted(index["contract_ids_by_capability"]["core"]))
        self.assertEqual(self.contexts[-1]["files"]["knowledge_records"], "knowledge/<capability_id>.json")
        self.assertNotIn("invalid", self.outcomes())  # the links are no change of the read-only workspace

    def test_a_round_that_writes_into_its_records_is_invalid_and_the_cache_is_written_anew(self):
        inner = self.agent(loop.follow)
        wrote = []

        def run(role, workspace, *arguments, **options):
            records = Path(workspace) / "knowledge" / "core.json"
            if records.is_file() and not wrote:
                os.chmod(records, 0o644)
                records.write_text("{}")  # through the link: the cache's bytes changed too
                wrote.append(records)
            return inner(role, workspace, *arguments, **options)
        self.submit()
        with patch("nanolize.effort_runner.run_agent", side_effect=run):
            execution._pipeline(self.config)
        self.assertEqual(self.owner.status(self.job["job_id"])["status"], "completed_with_gaps")
        self.assertIn("invalid", self.outcomes())
        (cache,) = (self.job_dir / "controller" / controller.KNOWLEDGE).iterdir()
        self.assertNotEqual((cache / "core.json").read_text(), "{}")  # written anew from the package

    def test_a_round_after_a_cache_removed_in_part_holds_every_record(self):
        # What a worker killed in the middle of removing the cache leaves (test_a_cache_removed_in_part_is_written_anew):
        # the next round's workspace is made, with every record, instead of failing on the file that is gone.
        self.drive(loop.rounds([(name, {}) for name in loop.FREEZE],
                               [("get_knowledge", {"capability_id": "core", "limit": 1})], then=lambda context: None),
                   policy={"max_failures": 1})
        (cache,) = (self.job_dir / "controller" / controller.KNOWLEDGE).iterdir()
        (cache / "_global.json").unlink()
        state = read_state(self.config)
        workspace = self.base / "round-workspace"
        workspace.mkdir()
        context = controller._workspace(state, workspace, Step("deliver", loop.REASON), len(state.decisions) + 1, 600)
        self.assertEqual(sorted(path.name for path in (workspace / "knowledge").iterdir()),
                         ["_global.json", "app.json", "core.json", "index.json"])
        self.assertEqual(context["files"]["knowledge_records"], "knowledge/<capability_id>.json")


class ContextTests(candidates.NextJob, unittest.TestCase):
    def context(self):
        state = self.job_state()
        with patch.object(controller, "_seconds_left", return_value=3600):
            return controller._context(state, advice.step(state), 1, 600, None)

    def files(self):
        return {path: path.stat().st_mtime_ns for path in self.job_dir.rglob("*") if path.is_file()}

    def test_every_round_says_where_the_job_stands_against_delivery_and_writes_nothing(self):
        self.start(max_attempts=3)
        before = self.context()["acceptance"]
        self.assertEqual((before["status"], before["best_reachable"]), ("blocked", False))
        self.assertEqual(before["reason"], "No candidate to deliver: save one and compare it first")
        self.candidate()
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        files = self.files()
        summary = self.context()["acceptance"]
        self.assertEqual(self.files(), files)  # nothing written, nothing changed
        report = self.call("evaluate_acceptance")
        self.assertEqual([item["gap"] for item in summary["gaps"]], report["gaps"])
        self.assertEqual([(item["failed"], item["closable"]) for item in summary["gaps"]],
                         [(report["details"][name]["failed"], report["details"][name]["closable"])
                          for name in report["gaps"]])
        self.assertEqual((summary["status"], summary["best_reachable"]), ("completed_with_gaps", True))
        self.assertNotIn("task_benchmark", summary)  # the summary is of the behavior, the installation and the size
        # best_reachable is what such a delivery does now.
        self.assertEqual(self.call("deliver", reason="Nothing more to close", require="best_reachable")["outcome"],
                         "completed_with_gaps")

    def test_after_the_seal_the_context_shows_the_seals_caps(self):
        self.start(max_attempts=3)
        sealed = next(op for op in self.job_state().history if op["tool"] == "seal_contract")["result"]["caps"]
        self.assertEqual(self.context()["caps"], sealed)
        self.assertEqual(sealed, [{"gap": "installation_not_passed", "reason": "not_configured"}])


class ReferenceTests(unittest.TestCase):
    """New result fields an answer's later call may name (REFERABLE): ids a string parameter takes."""

    def test_the_freezes_artifact_may_be_named_by_a_later_call(self):
        calls = [{"tool": "capture_baseline", "arguments_json": "{}"},
                 {"tool": "record_unknown", "arguments_json": json.dumps({"question": "Why?", "evidence": ["$1.artifact"]}),
                  "when": {"call": 1, "outcome": ["unverified"]}}]
        runnable, dropped, errors = controller.parse(calls)
        self.assertEqual((len(runnable), dropped, errors), (2, [], []))
        seen = {0: {"tool": "capture_baseline", "status": "ok", "outcome": "unverified",
                    "result": {"outcome": "unverified", "artifact": "baseline-2", "usable": False}}}
        self.assertEqual(controller._fate(runnable[1], seen, False),
                         ("run", {"question": "Why?", "evidence": ["baseline-2"]}))
        self.assertIn("artifact", controller.REFERABLE["capture_baseline"])
        # Only a tool a controller may call returns a field to name: no job has a task tool.
        for tool in ("prepare_tasks", "compare_task_effort", "design_tasks", "save_task_suite", "run_task_trial",
                     "grade_task_trial", "compare_task_trials"):
            self.assertNotIn(tool, controller.REFERABLE)
        # A design ends at its commit and returns no artifact any more (the capture after it does).
        self.assertNotIn("design_leaf_tests", controller.REFERABLE)
        # A list or a flag is no value a string parameter takes, and parse checks a reference as the string it is:
        # seal_contract's caps and capture_baseline's usable are not offered (implementation plan S7, item 15).
        _, _, errors = controller.parse([{"tool": "capture_baseline", "arguments_json": "{}"},
                                         {"tool": "record_unknown",
                                          "arguments_json": json.dumps({"question": "q", "blocker": "$1.usable"})}])
        self.assertIn("returns no usable", errors[0])
        self.assertNotIn("seal_contract", controller.REFERABLE)


if __name__ == "__main__":
    unittest.main()
