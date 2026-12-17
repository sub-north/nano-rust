# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The final tool set's freeze: two worktrees, environment revisions and the original baseline's reuse guard.

Real jobs of the set under construction (strategy "next"), driven one tool call at a time through
job_tools.invoke, as no controller round can drive them yet. The ten scenarios of the controller
branch's test_controller_baselines and its explicit preparation scenario are ported here end to
end; the guard's own rules are tested in test_baseline_guard.
"""
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
import test_job_tools as tools
import test_leaf_test_design as design
from nanolize import baseline_guard as guard
from nanolize import capability_verification as scoped
from nanolize import execution, job_debug, job_tools, records, rewrite, verification
from nanolize.job_tools import Context, Refused, freeze, invoke, ledger, read_journal, read_state, tool
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.run_reset import plan_reset, reset
from check_scenes import beside_the_tree

PASS = [sys.executable, "-c", "pass"]


def save_candidate(ctx, body=fixture.GOOD):
    """What the final set's save_candidate leaves behind (track A1's recipe): the drafts integrated
    and committed, archived as the next candidate, sealed in an edited checkpoint, then recorded."""
    config, job_dir, checkpoint = ctx.config, ctx.job_dir, ctx.checkpoint
    (job_dir / "authoring" / "core.py").write_text(body)
    rewrite.integrate(job_dir / "authoring", ctx.worktree, ctx.read("rewrite-state.json")["protected_files"],
                      baseline=ctx.read("baseline-result.json"))
    execution._commit(ctx.worktree)
    progress, attempt = execution._progress(config), checkpoint["attempt"] + 1
    record = ledger.archive(job_dir, progress, attempt, {"by": "author", "mode": "initial"},
                            execution._text_git(ctx.worktree, "rev-parse", "HEAD"))
    execution._checkpoint(config, "edited", checkpoint["frozen_hashes"], attempt, progress=progress)
    ctx.save("candidate", record)
    return {"outcome": "done", "candidate_id": record["id"]}


def compare(ctx):
    """compare_behavior of the final set as it compares: against the baseline freeze.original_baseline
    finds for the job's state now, which also guards the original during the comparison."""
    with freeze.original_baseline(ctx) as baseline:
        report = scoped.verify_capability_scope(ctx.worktree, baseline["baseline_path"], allow_execution=True)
    ctx.save("verification", report)
    return {"outcome": report["status"], "artifact": ctx.saved[-1]["id"], "baseline": baseline["artifact"]}


class NextFreezeTests(unittest.TestCase):
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    assert_original_unchanged = tools.JobToolTests.assert_original_unchanged

    def setUp(self):
        tools.JobToolTests.setUp(self)
        job_tools._load()
        for registry in (job_tools.TOOLS,):
            restore = patch.dict(registry)
            restore.start()
            self.addCleanup(restore.stop)
        # Stand-ins for tools other tracks build in this set.
        tool("test_candidate", "rewrite", "Save the drafts as the next candidate.",
             params={"body": {"type": "string"}})(save_candidate)
        tool("test_compare", "verify", "Compare the worktree with the original baseline.",
             effects="execute_checks write_evidence")(compare)

    def start(self, *, seal=False, **options):
        """A job of the final set after create_workspace (and the rest of its freeze with ``seal``):
        (config, job directory)."""
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS}, **options)
        job, config = self.direct_job(controller)
        for name in freeze.NEXT_ORDER if seal else freeze.NEXT_ORDER[:1]:
            self.assertNotIn(invoke(config, name)["outcome"], {"blocked", "failed"}, name)
        return config, self.private(job, "")

    def op(self, config, name, params=None):
        result = invoke(config, name, params)
        self.assertNotEqual(result["outcome"], "blocked", result)
        return result

    def baseline(self, config):
        """The artifact id of the baseline a comparison uses now; Refused when there is none."""
        with freeze.original_baseline(Context(config, read_state(config), "owner")) as found:
            return found["artifact"]

    def no_baseline(self, config):
        with self.assertRaisesRegex(Refused, "No original baseline"):
            self.baseline(config)

    def head(self, config):
        return ledger.head(execution._progress(config))

    def last(self, directory):
        return [entry for entry in read_journal(directory) if entry["kind"] == "op"][-1]

    def artifacts(self, config, kind):
        return [item["id"] for item in ledger.index(read_state(config).history) if item["kind"] == kind]

    def events(self, directory):
        return json.loads((directory / "public.json").read_text())["events"]

    def ignore(self, *patterns):
        (self.root / ".git/info/exclude").write_text("\n".join(patterns) + "\n")  # every worktree reads it

    def prepare(self, marker="prepared"):
        """A recipe that leaves where it ran outside the worktrees: the base's ``marker`` file."""
        return {"name": "build-local", "argv": [sys.executable, "-c", "import os, pathlib, sys; "
                                                "pathlib.Path(sys.argv[1]).write_text(os.getcwd())",
                                                str(self.base / marker)]}

    # Two worktrees

    def test_create_workspace_adds_the_original_at_the_reviewed_commit_beside_the_candidates_branch(self):
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS},
                                     prepare_checks=[self.prepare()])
        job, config = self.direct_job(controller)
        for name in ("prepare_environment", "capture_baseline"):
            self.assertEqual(invoke(config, name), {"outcome": "blocked", "reason": "Run create_workspace first"})
        # Implementation plan S7: the readiness verdict, the leaf test policy (none) and the freeze steps it leaves.
        self.assertEqual(self.op(config, "create_workspace"),
                         {"outcome": "created", "capabilities": 3, "retained_checks": 1, "prepare_checks": 1,
                          "readiness": "ready", "readiness_issues": [], "leaf_test_policy": None,
                          "freeze_steps": ["create_workspace", "capture_baseline", "seal_contract"]})
        directory = self.private(job, "")
        original, worktree = directory / "original-worktree", directory / "worktree"
        for root in (original, worktree):
            self.assertEqual(execution._text_git(root, "rev-parse", "HEAD"), self.original_head)
        self.assertEqual(execution._git(original, "symbolic-ref", "-q", "HEAD", check=False).returncode, 1)  # detached
        self.assertEqual(execution._text_git(worktree, "symbolic-ref", "--short", "HEAD"), config["branch"])
        # The contract is planned on the original, and nothing was prepared or run.
        self.assertEqual(json.loads((directory / "plan.json").read_text())["root"], str(original))
        self.assertTrue((directory / "execution-readiness.json").is_file())
        self.assertFalse((self.base / "prepared").exists())
        self.assertEqual(self.head(config)["original"], {"commit": self.original_head, "tree_sha256":
                                                        records.digest(execution._candidate_tree(original))})
        # Without a leaf test policy the test design is no step of the job's order (plan S6): the seal waits for
        # the baseline alone.
        self.assertEqual(invoke(config, "seal_contract")["reason"], "Run capture_baseline first")
        self.assertEqual(invoke(config, "create_workspace")["reason"], "create_workspace already ran for this job")
        self.assert_original_unchanged()

    def built_input(self, built):
        """The freeze of a controller job whose check freezes a file that Git ignores and a preparation
        recipe writes; ``built``: whether the owner has built the file in the checkout too."""
        data = "tests/generated.json"
        build = {"name": "build-data", "argv": [sys.executable, "-c",
                                                "open('tests/generated.json', 'w').write('{\"built\": true}\\n')"]}
        self.ignore(data)
        self.manifest["checks"][0]["inputs"].append(data)
        if built:
            (self.root / data).write_text('{"built": true}\n')
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS},
                                     prepare_checks=[build])
        job, config = self.direct_job(controller)
        steps = (("create_workspace", None, "created"), ("prepare_environment", {"target": "original"}, "passed"),
                 ("prepare_environment", {"target": "candidate"}, "passed"), ("capture_baseline", None, "ready"),
                 ("seal_contract", None, "done"))
        for name, params, outcome in steps:
            self.assertEqual(invoke(config, name, params)["outcome"], outcome, name)
        self.assertIn(data, json.loads(self.private(job, "rewrite-state.json").read_text())["protected_files"])

    def test_a_check_input_that_the_owners_recipe_builds_does_not_refuse_the_submission(self):
        # The submission audits the owner's checkout before any recipe has run: an input that is missing
        # there is no failure of the job, whose capture finds it in the prepared worktree.
        self.built_input(False)

    def test_a_check_input_that_the_owners_recipe_builds_does_not_stop_the_job_at_its_first_step(self):
        # Nor is it one where create_workspace audits the new original worktree, which no recipe has
        # prepared yet: the job was submitted, and ended there.
        self.built_input(True)

    def test_the_baseline_is_captured_in_the_original_and_a_candidate_is_compared_in_its_own_worktree(self):
        config, directory = self.start(seal=True)
        original = directory / "original-worktree"
        record = json.loads((directory / "baseline-result.json").read_text())
        self.assertTrue(Path(record["original_baseline_path"]).is_relative_to(original / ".nanolize"))
        self.assertTrue(Path(record["baseline_path"]).is_relative_to(directory / "baselines"))
        self.assertEqual(self.baseline(config), "baseline-1")  # the freeze's capture
        self.op(config, "test_candidate")
        compared = self.op(config, "test_compare")
        self.assertEqual((compared["outcome"], compared["baseline"]), ("checks_passed", "baseline-1"))
        self.assertEqual((directory / "worktree/core.py").read_text(), fixture.GOOD)
        self.assertNotEqual((original / "core.py").read_text(), fixture.GOOD)  # the original never sees a candidate
        self.assertEqual(execution._text_git(original, "rev-parse", "HEAD"), self.original_head)

    def test_the_seal_says_when_the_verification_bundle_could_not_be_exported(self):
        # A job whose bundle was unavailable said so in seal_contract's result alone, which no page shows.
        config, directory = self.start()
        for name in freeze.NEXT_ORDER[1:3]:
            self.op(config, name)
        with patch("nanolize.verification_bundle.export_verification_bundle",
                   side_effect=ValueError("No portable form of /private/interpreter")):
            sealed = self.op(config, "seal_contract")
        self.assertEqual(sealed["bundle"], "unavailable")
        last = self.events(directory)[-1]
        self.assertEqual((last["phase"], last["codes"], last["message"]), (
            "baseline", ["contract_sealed"], f"The contract is sealed: {sealed['protected_files']} verifier-owned files; "
            "the verification bundle is unavailable, which is no pass: the comparison with the original stays the "
            "evidence."))
        self.assertNotIn("/private/interpreter", json.dumps(self.events(directory)))  # the reason stays in the receipt
        self.assertTrue(execution._has_checkpoint(directory))

    def test_source_or_test_input_changes_of_the_original_fail_closed(self):
        # test_controller_baselines: source_or_test_input_changes_fail_closed (raised, plan section 5 no. 5)
        config, directory = self.start(prepare_checks=[self.prepare()])
        self.op(config, "capture_baseline")
        (directory / "original-worktree/tests/test_core.py").write_text("raise SystemExit(0)\n")
        with self.assertRaisesRegex(execution.CheckpointInvalid, "original worktree changed"):
            self.baseline(config)
        for name in ("capture_baseline", "prepare_environment"):
            with self.assertRaisesRegex(execution.CheckpointInvalid, "original worktree changed"):
                invoke(config, name)
            self.assertEqual((self.last(directory)["tool"], self.last(directory)["status"]), (name, "error"))
        self.assertEqual([item["id"] for item in ledger.index(read_state(config).history)], ["baseline-1"])
        self.assertFalse((self.base / "prepared").exists())  # nothing ran on the changed original
        self.assertEqual(self.head(config).get("original_environment_revision", 0), 0)

    def test_designed_leaf_tests_are_committed_in_both_worktrees_and_captured_through_the_guard(self):
        (self.base / "facts.py").write_text(design.RUNNER)
        (self.root / "bin").mkdir()
        (self.root / "bin/pytest").write_text(design.FAKE_PYTEST)
        (self.root / "tests/test_values.py").write_text("from core import read\n\n\ndef test_read():\n"
                                                        "    assert read({'x': 0}, 'x', 9) == 0\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A pytest runner")
        self.original_head = self.git("rev-parse", "HEAD")
        self.manifest["checks"] += [
            {"name": "core-cases", "capabilities": ["core"], "env": {"PYTHONPATH": "."},
             "argv": [sys.executable, "-B", "bin/pytest", "tests/test_values.py"]},
            {"name": "extra-weak", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        writer = [sys.executable, "-B", str(self.base / "facts.py"), "job", "{result_path}", str(self.base / "job.log")]
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS}, check_validation={
            **design.POLICY, "strict": False, "runner_argv": writer, "budget_seconds": 1200})
        with patch.object(controller, "_launch"):  # the leaf extra is selected and has no valid test yet
            job = controller.submit({**self.selection(controller), "excluded": []}, "design")
        config, directory = json.loads(self.private(job, "config.json").read_text()), self.private(job, "")
        for name in freeze.NEXT_ORDER[:2]:
            self.op(config, name)
        designed = self.op(config, "design_leaf_tests")
        self.assertEqual((designed["outcome"], designed["plan_changed"], designed["recapture_owed"]), ("done", True, True))
        # The step ends at its commit and says that the capture is the job's next step (before: it captured
        # inside itself, and said so before and after).
        said = [(event["message"], event.get("codes")) for event in self.events(directory)]
        accepted = next(index for index, (message, _) in enumerate(said) if message.startswith("Accepted 1 designed"))
        self.assertEqual(said[accepted + 1:], [
            ("Committed 1 designed files on the original. The original baseline is captured again with them by the "
             "job's next step: 4 checks, validating leaf tests with repeated runs and leaf knockouts.",
             ["designed_tests_baseline"])])
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["reused"], captured["artifact"]), (False, "baseline-2"))
        path = "tests/nanolize_contracts/extra/test_export.py"
        original, worktree = directory / "original-worktree", directory / "worktree"
        commit = execution._text_git(original, "rev-parse", "HEAD")
        self.assertEqual(execution._text_git(worktree, "rev-parse", "HEAD"), commit)  # the job branch took the commit
        self.assertEqual((original / path).read_text(), (worktree / path).read_text())
        plan = json.loads((directory / "plan.json").read_text())
        self.assertEqual((plan["root"], plan["git_head"]), (str(original), commit))
        self.assertEqual(self.head(config)["original"]["commit"], commit)
        coverage = json.loads((directory / "baseline-result.json").read_text())["leaf_coverage"]
        self.assertEqual(coverage["missing"], [])
        sealed = self.op(config, "seal_contract")
        self.assertEqual([(event["phase"], event["message"], event.get("codes")) for event in self.events(directory)[-1:]],
                         [("baseline", f"The contract is sealed: {sealed['protected_files']} verifier-owned files; the "
                           "verification bundle is exported.", ["contract_sealed"])])
        # The designed baseline holds a fingerprint, so it is the current one and is reused.
        again = self.op(config, "capture_baseline")
        self.assertEqual((again["reused"], again["artifact"], again["executed_checks"]), (True, "baseline-2", 0))
        self.assertEqual(self.git("rev-parse", "HEAD"), self.original_head)  # the caller's checkout is untouched

    def test_a_fork_gets_its_own_original_worktree_and_reuses_its_relocated_baselines(self):
        config, directory = self.start(seal=True)
        # As a job worker captures: the fork's manual calls below run in a worker's environment (job_debug._as_worker).
        with patch.dict(os.environ, execution._worker_environment(), clear=True):
            forced = self.op(config, "capture_baseline", {"force": True})  # sealed in a checkpoint after the freeze
        self.op(config, "test_candidate")
        before = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()
                  and not {"worktree", "original-worktree"} & set(path.relative_to(directory).parts)}
        forked = Path(job_debug.fork(directory, self.base / "fork")["fork"])
        after = {path: path.read_bytes() for path in before}
        self.assertEqual(after, before)
        self.assertEqual(execution._text_git(forked / "original-worktree", "rev-parse", "HEAD"), self.original_head)
        for identity in ("baseline-1", forced["artifact"]):
            text = (forked / "artifacts" / (identity + ".json")).read_text()
            self.assertNotIn(str(directory), text)
            self.assertIn(str(forked / "original-worktree"), text)
        # The fork reads none of the source's baseline files.
        for name in ("baselines", "original-worktree/.nanolize"):
            (directory / name).rename(directory / (name + ".away"))
        reused = job_debug.call(forked, "capture_baseline", allow_execution=True)
        self.assertEqual((reused["reused"], reused["artifact"]), (True, forced["artifact"]))
        compared = job_debug.call(forked, "test_compare", allow_execution=True)
        self.assertEqual((compared["outcome"], compared["baseline"]), ("checks_passed", forced["artifact"]))
        for name in ("baselines", "original-worktree/.nanolize"):
            (directory / (name + ".away")).rename(directory / name)
        with patch.dict(os.environ, execution._worker_environment(), clear=True):
            self.assertEqual(self.baseline(config), forced["artifact"])  # the source still uses its own

    def test_reset_removes_the_original_worktree_too(self):
        self.state = self.base / "work" / "state" / "jobs"
        config, directory = self.start()
        planned = plan_reset(self.root, [self.base / "work"])
        self.assertEqual(sorted(Path(path).name for path in planned["worktrees"]), ["original-worktree", "worktree"])
        result = reset(self.root, [self.base / "work"], yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(len(self.git("worktree", "list").splitlines()), 1)
        self.assertFalse((directory / "original-worktree").exists())

    # Environment revisions

    def test_preparation_is_explicit_and_invalidates_environment_bound_evidence(self):
        # test_agent_controller: preparation_is_explicit_and_invalidates_environment_bound_evidence
        failing = {"name": "unavailable-backend", "argv": [sys.executable, "-c", "raise SystemExit(7)"]}
        config, directory = self.start(prepare_checks=[failing])
        self.op(config, "capture_baseline")
        self.assertEqual(ledger.revisions(execution._progress(config)),
                         {"environment_revision": 0, "original_environment_revision": 0})
        prepared = self.op(config, "prepare_environment")  # the original, by default
        self.assertEqual({key: prepared[key] for key in ("outcome", "target", "original_environment_revision",
                                                         "not_passed")},
                         {"outcome": "failed", "target": "original", "original_environment_revision": 1,
                          "not_passed": [{"id": "prepare-1", "status": "failed", "exit_code": 7}]})
        self.assertEqual(ledger.revisions(execution._progress(config)),
                         {"environment_revision": 0, "original_environment_revision": 1})
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        self.assertEqual(self.baseline(config), "baseline-3")
        saved = ledger.get(directory, read_state(config).history, prepared["artifact"])
        self.assertEqual((saved["target"], saved["status"], saved["results"][0]["exit_code"]), ("original", "failed", 7))

    def test_what_the_originals_preparation_left_is_recorded_with_the_baseline_and_lent_to_its_exports(self):
        # A recipe generates a module beside the source that Git ignores, and a check of the original imports
        # it. Before: no export of the commit held the module, the check failed its control there
        # (check_not_reproduced_in_export) and was a valid test of no leaf, so its leaf went to test design.
        self.ignore("generated.py", "made")
        self.manifest["checks"].append({"name": "core-generated", "capabilities": ["core"], "argv": [
            sys.executable, "-B", "-c", "from generated import DEFAULT\nfrom core import read\n"
                                        "assert read({}, 'x', DEFAULT) == 9\n"]})
        generate = {"name": "generate", "argv": [sys.executable, "-B", "-c", "from pathlib import Path; "
                                                 "Path('generated.py').write_text('DEFAULT = 9\\n'); "
                                                 "Path('made').mkdir(exist_ok=True)"]}
        config, directory = self.start(prepare_checks=[generate], check_validation={
            **design.POLICY, "strict": False, "design": False, "knockout_scope": "declared"})
        left = ["generated.py", "made"]
        for _ in range(2):  # the second one's recipe makes nothing new: what the first recorded is kept
            prepared = self.op(config, "prepare_environment")
            # The tool's answer for the original is what it was; its record names what the recipes left.
            self.assertEqual((prepared["outcome"], "prepared_files" in prepared), ("passed", False))
            state = read_state(config)
            self.assertEqual(ledger.get(directory, state.history, prepared["artifact"])["prepared_files"], left)
            self.assertEqual((freeze.prepared(state, "original"), freeze.prepared(state)), (left, []))
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        baseline = json.loads((directory / "baseline-result.json").read_text())
        self.assertEqual(baseline["prepared"], [
            {"path": "generated.py", "kind": "file", "bytes": 12, "sha256": hashlib.sha256(b"DEFAULT = 9\n").hexdigest()},
            {"path": "made", "kind": "directory"}])
        self.assertEqual(baseline["validity"]["matrix"]["core-generated"],
                         {"core": {"outcome": "killed", "kill_kind": "behavior"}})
        self.assertNotIn("check_not_reproduced_in_export", {issue["code"] for issue in baseline["validity"]["issues"]})

    def test_a_recipe_that_declares_its_inputs_lets_the_baseline_withhold_what_was_built_from_a_leafs_own_files(self):
        # Field report (a CUDA extension): the code of a capability that a recipe builds is not reached by a
        # knockout of Python functions, and the export was lent what the original's preparation built, so a
        # check of the built code alone was a valid test of nothing. With the recipe's ``inputs`` the baseline
        # says what each entry may have been built from, and a leaf that alone owns such a path and has no
        # Python function to knock out has its checks run in an export without those entries.
        (self.root / "values.c").write_text("9\n")
        (self.root / "core.h").write_text("/* a header beside the Python of core */\n")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "A source the recipe builds from")
        self.original_head = self.git("rev-parse", "HEAD")
        self.ignore("generated.py")
        self.manifest["capabilities"][1]["paths"].append("core.h")
        self.manifest["capabilities"].append({"id": "table", "label": "Table", "parent": "app", "paths": ["values.c"]})
        uses = [sys.executable, "-B", "-c", "from generated import DEFAULT\nassert DEFAULT == 9\n"]
        self.manifest["checks"] += [{"name": "table-default", "capabilities": ["table"], "argv": uses},
                                    {"name": "core-default", "capabilities": ["core"], "argv": uses}]
        generate = {"name": "generate", "inputs": ["values.c", "core.h"], "argv": [
            sys.executable, "-B", "-c", "from pathlib import Path; "
                                        "Path('generated.py').write_text('DEFAULT = ' + Path('values.c').read_text())"]}
        config, directory = self.start(prepare_checks=[generate], check_validation={
            **design.POLICY, "strict": False, "design": False, "knockout_scope": "declared"})
        self.op(config, "prepare_environment")
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        baseline = json.loads((directory / "baseline-result.json").read_text())
        self.assertEqual(baseline["prepared"], [
            {"path": "generated.py", "kind": "file", "bytes": 12, "sha256": hashlib.sha256(b"DEFAULT = 9\n").hexdigest(),
             "from": ["core.h", "values.c"]}])
        matrix = baseline["validity"]["matrix"]
        self.assertEqual(matrix["table-default"]["table"], {"outcome": "killed", "kill_kind": "built_product_withheld",
                                                            "withheld": ["generated.py"]})
        self.assertIn(("check_validated_by_withheld_product", "table-default"),
                      {(issue["code"], issue.get("check")) for issue in baseline["validity"]["issues"]})
        # Review H-1: core owns Python functions and, beside them, a header the recipe names. The same check,
        # declared for core, passes with every function of core replaced: it stays refuted, though it would
        # fail without the built module, and the check that calls core's function is its valid test as ever.
        self.assertEqual((matrix["core-contract"]["core"], matrix["core-default"]["core"]),
                         ({"outcome": "killed", "kill_kind": "behavior"}, {"outcome": "survived"}))
        coverage = baseline["leaf_coverage"]
        self.assertEqual((coverage["valid_tests"]["core"], coverage["valid_tests"]["table"],
                          coverage["validated_by_withheld_product"]), (["core-contract"], ["table-default"], ["table"]))
        # The weaker evidence reaches who decides by the job's record: one event at the seal names the
        # capability, and the delivery's result lists it beside the untested ones. (Before, only the
        # baseline's own record said it, which no event, page or delivery read.)
        self.op(config, "seal_contract")
        said = [event["message"] for event in json.loads((directory / "public.json").read_text())["events"]
                if "capabilities_validated_by_withheld_product" in (event.get("codes") or [])]
        self.assertEqual(len(said), 1, said)
        self.assertIn("1 selected capability has no other valid test than one by the weaker knockout (table)", said[0])
        from nanolize.job_tools import deliver
        result = {}
        deliver._untested(directory, json.loads((directory / "plan.json").read_text()), result)
        self.assertEqual(result, {"validated_by_withheld_product": ["table"]})
        # A baseline that says nothing of it (an older one, a job without such a capability) adds no field.
        result = {}
        deliver._untested(directory, json.loads((directory / "plan.json").read_text()), result,
                          {**baseline, "leaf_coverage": {key: value for key, value in coverage.items()
                                                         if key != "validated_by_withheld_product"}})
        self.assertEqual((result, freeze.weakly_tested_capabilities({"selection": {"kept": ["table"]}}, {})), ({}, []))

    def test_recipes_run_one_by_one_in_their_target_worktree_and_only_the_named_ones(self):
        beside_the_tree(self)
        recipes = [{"name": "fails", "argv": [sys.executable, "-c", "raise SystemExit(3)"]},
                   self.prepare("first"), {**self.prepare("second"), "name": "second-build"}]
        config, directory = self.start(prepare_checks=recipes)
        result = self.op(config, "prepare_environment", {"target": "candidate"})
        self.assertEqual({key: result[key] for key in ("outcome", "environment_revision", "recipes", "passed")},
                         {"outcome": "failed", "environment_revision": 1, "recipes": 3, "passed": 2})
        self.assertEqual((self.base / "second").read_text(), str(directory / "worktree"))  # it ran after a failure
        self.assertNotIn("build", json.dumps(result))  # recipes are named by their ids only
        (self.base / "second").unlink()
        named = self.op(config, "prepare_environment", {"check_names": ["prepare-2"]})
        self.assertEqual((named["outcome"], named["recipes"], named["original_environment_revision"]), ("passed", 1, 1))
        self.assertEqual((self.base / "first").read_text(), str(directory / "original-worktree"))
        self.assertFalse((self.base / "second").exists())
        refused = invoke(config, "prepare_environment", {"check_names": ["prepare-4", "build-local"]})
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("prepare-4, build-local", refused["reason"])
        self.assertEqual(ledger.revisions(execution._progress(config)),
                         {"environment_revision": 1, "original_environment_revision": 1})

    def test_a_preparation_that_changes_its_worktree_is_an_error_after_its_revision_was_sealed(self):
        writes = {"name": "writes-source", "argv": [sys.executable, "-c", "open('core.py', 'a').write('# built')"]}
        config, directory = self.start(seal=True, prepare_checks=[writes])
        with self.assertRaisesRegex(RuntimeError, "changed the candidate's source"):
            invoke(config, "prepare_environment", {"target": "candidate"})
        self.assertEqual(self.last(directory)["status"], "error")
        # The revision advanced before anything ran and is sealed: the next step trusts the progress.
        state = read_state(config)
        ledger.check_progress(state)
        self.assertEqual(ledger.revisions(state.checkpoint["progress"])["environment_revision"], 1)
        self.assertEqual(self.artifacts(config, "preparation"), [])

    def test_revisions_and_the_sealed_original_carry_into_the_first_checkpoint_and_survive_a_resume(self):
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS},
                                     prepare_checks=[self.prepare()])
        job, config = self.direct_job(controller)
        self.op(config, "create_workspace")
        self.op(config, "prepare_environment")  # before the seal: only the progress file holds it
        for name in freeze.NEXT_ORDER[1:]:
            self.op(config, name)
        checkpoint = read_state(config).checkpoint
        self.assertEqual(ledger.revisions(checkpoint["progress"])["original_environment_revision"], 1)
        self.assertEqual(ledger.head(checkpoint["progress"])["original"]["commit"], self.original_head)
        self.op(config, "prepare_environment", {"target": "candidate"})
        sealed = read_state(config).checkpoint["progress"]
        self.assertEqual(ledger.revisions(sealed), {"environment_revision": 1, "original_environment_revision": 1})
        (self.private(job, "rewrite-progress.json")).write_text(json.dumps({**sealed, "run": {
            **sealed["run"], "environment_revision": 0}}))
        with self.assertRaises(execution.CheckpointInvalid):  # a changed revision is changed progress
            invoke(config, "capture_baseline")
        execution._recover_checkpoint(config)
        self.assertEqual(ledger.revisions(execution._progress(config))["environment_revision"], 1)
        self.assertTrue(self.op(config, "capture_baseline")["reused"])  # the candidate's preparation kept it

    def test_a_controller_jobs_binding_names_both_revisions_and_a_fixed_jobs_has_neither_original_one(self):
        config, directory = self.start(seal=True, prepare_checks=[self.prepare()])
        self.op(config, "test_candidate")
        compared = self.op(config, "test_compare")
        bound = ledger.binding(read_state(config))
        self.assertEqual({key: bound[key] for key in ledger.REVISIONS},
                         {"environment_revision": 0, "original_environment_revision": 0})
        self.assertEqual(ledger.latest(read_state(config), "verification")[0]["id"], compared["artifact"])
        for target, revision in (("candidate", "environment_revision"), ("original", "original_environment_revision")):
            self.op(config, "prepare_environment", {"target": target})
            self.assertEqual(ledger.binding(read_state(config))[revision], 1)
            self.assertEqual(ledger.latest(read_state(config), "verification"), (None, None))
            self.op(config, "capture_baseline")
            self.assertEqual(ledger.latest(read_state(config), "verification"), (None, None))
            again = self.op(config, "test_compare")
            self.assertEqual(ledger.latest(read_state(config), "verification")[0]["id"], again["artifact"])
        fixed_job = {**config, "strategy": {"name": "fixed"}}
        self.assertNotIn("original_environment_revision", ledger.binding(read_state(fixed_job)))

    # The original baseline's reuse guard (test_controller_baselines)

    def test_candidate_prepare_reuses_original_but_invalidates_candidate_pass(self):
        config, directory = self.start(seal=True, prepare_checks=[self.prepare()])
        original = self.baseline(config)
        self.op(config, "test_candidate")
        previous = self.op(config, "test_compare")
        self.assertEqual(previous["outcome"], "checks_passed")
        self.op(config, "prepare_environment", {"target": "candidate"})
        self.assertEqual(ledger.revisions(execution._progress(config))["original_environment_revision"], 0)
        self.assertEqual(ledger.latest(read_state(config), "verification"), (None, None))
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            reused = self.op(config, "capture_baseline")
        kernel.assert_not_called()
        self.assertEqual((reused["reused"], reused["executed_checks"], reused["artifact"]), (True, 0, original))
        current = self.op(config, "test_compare")
        self.assertNotEqual(current["artifact"], previous["artifact"])
        self.assertEqual((current["outcome"], ledger.latest(read_state(config), "verification")[0]["id"]),
                         ("checks_passed", current["artifact"]))

    def test_external_verifier_argument_bytes_require_new_baseline(self):
        external = self.base / "verifier-input.json"
        external.write_text("1")
        self.manifest["checks"][0]["argv"].append(str(external))
        config, _ = self.start()
        self.op(config, "capture_baseline")
        external.write_text("2")
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])

    def test_original_prepare_and_force_require_new_observations(self):
        config, _ = self.start(prepare_checks=[self.prepare()])
        first = self.op(config, "capture_baseline")
        forced = self.op(config, "capture_baseline", {"force": True})
        self.assertFalse(forced["reused"])
        self.assertNotEqual(first["artifact"], forced["artifact"])
        self.op(config, "prepare_environment", {"target": "original"})
        self.assertEqual(ledger.revisions(execution._progress(config))["original_environment_revision"], 1)
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])

    def test_shared_environment_change_cannot_reuse_original(self):
        config, _ = self.start()
        self.op(config, "capture_baseline")
        observe = verification._environment

        def changed(*args, **kwargs):
            value = observe(*args, **kwargs)
            value["platform"]["dependency_revision"] = "new-shared-install"
            return value
        with patch.object(verification, "_environment", side_effect=changed):
            self.no_baseline(config)
            self.assertFalse(self.op(config, "capture_baseline")["reused"])

    def test_ignored_native_binary_is_part_of_original_guard(self):
        config, directory = self.start()
        self.ignore("*.so")
        binary = directory / "original-worktree/native.so"
        binary.write_bytes(b"first")
        self.op(config, "capture_baseline")
        binary.write_bytes(b"second")
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])

    def test_unavailable_probe_disables_cross_revision_reuse(self):
        config, directory = self.start(prepare_checks=[self.prepare()])
        self.ignore("linked")
        (directory / "original-worktree/linked").symlink_to(self.base, target_is_directory=True)  # not measured
        captured = self.op(config, "capture_baseline")
        self.assertFalse(ledger.get(directory, read_state(config).history,
                                    captured["artifact"])["reuse_guard"]["complete"])
        self.assertEqual(self.baseline(config), captured["artifact"])
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        self.op(config, "prepare_environment", {"target": "candidate"})
        self.no_baseline(config)

    def test_native_build_outputs_and_unfollowed_directories_are_not_invisible(self):
        config, directory = self.start()
        self.ignore("build/", "linked-native")
        build = directory / "original-worktree/build"
        build.mkdir()
        (build / "native.so").write_bytes(b"first")
        self.op(config, "capture_baseline")
        (build / "native.so").write_bytes(b"second")
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        # A link to the build directory itself is measured by where it leads: that directory is walked (A2).
        (directory / "original-worktree/linked-native").symlink_to(build, target_is_directory=True)
        captured = self.op(config, "capture_baseline")
        self.assertEqual((captured["reused"], captured["fingerprint_complete"]), (False, True))
        # One that leads out of the tree brings in what nothing measures.
        (directory / "original-worktree/linked-native").unlink()
        (directory / "original-worktree/linked-native").symlink_to(self.base, target_is_directory=True)
        captured = self.op(config, "capture_baseline")
        self.assertFalse(ledger.get(directory, read_state(config).history, captured["artifact"])["reuse_guard"]["complete"])
        self.assertEqual(captured["unmeasured"], {"unfollowed_directory_symlink": 1})

    def test_contract_change_and_legacy_baseline_need_recapture(self):
        config, _ = self.start()
        capture = guard.capture

        def unguarded(*args, **kwargs):  # a baseline saved before the guard existed
            result = capture(*args, **kwargs)
            result["baseline"].pop("reuse_guard")
            return result
        with patch.object(guard, "capture", side_effect=unguarded):
            self.op(config, "capture_baseline")
        self.no_baseline(config)
        self.assertFalse(self.op(config, "capture_baseline")["reused"])
        self.assertEqual(self.baseline(config), "baseline-2")
        # A new contract (the state head's, which save_contract and job-authorize move) binds the baseline no more.
        head = ledger.head
        with patch.object(ledger, "head", lambda progress: {**head(progress), "contract": "contract-2"}):
            self.no_baseline(config)
            self.assertFalse(self.op(config, "capture_baseline")["reused"])

    def test_corrupt_receipt_is_not_silently_replaced(self):
        config, directory = self.start()
        captured = self.op(config, "capture_baseline")
        wrapper = Path(ledger.get(directory, read_state(config).history, captured["artifact"])["baseline_path"])
        wrapper.write_text("{}")
        with patch.object(scoped, "capture_capability_baseline", wraps=scoped.capture_capability_baseline) as kernel:
            with self.assertRaises(execution.CheckpointInvalid):
                invoke(config, "capture_baseline")
            with self.assertRaises(execution.CheckpointInvalid):
                self.baseline(config)
        kernel.assert_not_called()
        self.assertEqual(self.last(directory)["status"], "error")
        self.assertEqual(self.artifacts(config, "baseline"), [captured["artifact"]])

    def test_an_original_that_changes_during_a_comparison_is_an_error_and_keeps_nothing(self):
        config, directory = self.start(seal=True)
        self.ignore("*.so")
        binary = directory / "original-worktree/native.so"
        binary.write_bytes(b"first")
        self.op(config, "capture_baseline")
        self.op(config, "test_candidate")
        verify = scoped.verify_capability_scope

        def rebuilt(*args, **kwargs):
            binary.write_bytes(b"rebuilt while the candidate's checks ran")
            return verify(*args, **kwargs)
        with patch.object(scoped, "verify_capability_scope", side_effect=rebuilt):
            with self.assertRaisesRegex(guard.OriginalChanged, r"during the comparison \(native\)"):
                invoke(config, "test_compare")
        self.assertEqual((self.last(directory)["status"], self.artifacts(config, "verification")), ("error", []))


if __name__ == "__main__":
    unittest.main()
