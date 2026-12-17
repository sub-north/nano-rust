# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts, revision requests and owner authorizations as plain functions (job_tools/contract.py).

The job is real (a reviewed manifest, a submitted configuration, plans made by plugin's planner
on the original checkout) and never launched: nothing here needs a worker, a tool call or a
check run. A comment names the scenario of the controller branches' tests (test_controller_revisions,
test_controller_messages and others) a test ports, and which part when the rest needs the tools
and the owner command.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_execution as fixture
from nanolize import execution as ex
from nanolize import rewrite, verification
from nanolize.capabilities import plan_capabilities
from nanolize.job_tools import OWNER, Refused, _append, contract, ledger, read_journal
from nanolize.knowledge import build_knowledge

PASS = [sys.executable, "-c", "pass"]


class ContractFixture(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    direct_job = fixture.ExecutionTests.direct_job
    private = fixture.ExecutionTests.private

    def start(self, *, knowledge=False, excluded=(), **options):
        """A submitted controller job whose requirements are core-contract and export-check (check-1
        and check-2 unless a test adds checks first); returns its configuration and the plan of
        its initial contract, stored as the job stores it."""
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit", "argv": PASS})
        if knowledge:
            self.manifest["knowledge"] = build_knowledge(
                plan_capabilities(self.root, self.manifest, excluded=[])["manifest"])
        controller = self.controller(strategy="controller", controller_policy={"runner_argv": PASS}, **options)
        self.selection = lambda controller: {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"],
                                             "retain_percent": 50, "locked": [], "excluded": list(excluded)}
        _, config = self.direct_job(controller)
        self.job = Path(config["job_dir"])
        self.marker = self.base / "a-proposed-check-ran"
        plan = ex._replan(config, self.root, config["manifest"])
        contract.store(self.job, "initial", plan)
        return config, plan

    def revision(self, name="extra-contract"):
        """One appended behavior check; running it would leave the marker file."""
        return {"reason": "Add explicit owner observation", "checks": [{
            "name": name, "capabilities": ["extra"], "compare": "exit",
            "argv": [sys.executable, "-B", "-c", "open(%r, 'w')" % str(self.marker)]}]}

    def rebuilt_library(self, plan, enrichment=None):
        """A whole library for the plan's manifest, as an owner builds a replacement."""
        manifest = copy.deepcopy(plan["manifest"])
        manifest.pop("knowledge")
        for check in manifest["checks"]:
            check.pop("knowledge_ids", None)
        return build_knowledge(manifest, enrichment)

    def retained(self, plan):
        return [check["name"] for check in plan["checks"]["retained"]]


class ContractPlanTests(ContractFixture):
    def test_each_contract_keeps_its_plan_and_plan_json_is_the_current_contracts(self):
        config, plan = self.start()
        _, subset = contract.save_contract(config, self.root, plan, "Diagnose the export", check_names=["check-2"])
        contract.store(self.job, "contract-3", subset)
        self.assertEqual((self.job / "plan.json").read_bytes(), (self.job / "plans" / "contract-3.json").read_bytes())
        self.assertEqual(contract.stored(self.job, "contract-3"), subset)
        self.assertEqual(contract.stored(self.job, "initial"), plan)  # an earlier contract's plan is never rewritten
        # Recovery to a checkpoint sealed under the earlier contract gets that contract's plan.json back.
        contract.install(self.job, "initial")
        self.assertEqual((self.job / "plan.json").read_bytes(), (self.job / "plans" / "initial.json").read_bytes())
        self.assertEqual(contract.stored(self.job, "contract-3"), subset)

    def test_a_later_contract_is_cut_into_scopes_as_the_jobs_requirements_are(self):
        # The scopes are cut from the plan in force, by the original's import table where the plan carries one
        # (file_imports) and as before where it does not. A job started before plans carried a table has
        # written scopes of the earlier cut; before, a contract saved after an upgrade was planned with a
        # table, and the plan in force then named other files under the same scope ids.
        from nanolize import scopes
        config, plan = self.start(excluded=[])
        self.assertIn("file_imports", plan)
        # As that job saved its plan: without the table, and without how its scopes are cut (the plan's scopes).
        earlier = {key: value for key, value in plan.items() if key not in ("file_imports", "scopes")}
        for requirements in (plan, earlier):
            carried = "file_imports" in requirements
            with self.subTest(table=carried):
                _, subset = contract.save_contract(config, self.root, requirements, "Diagnose", check_names=["check-2"])
                revised, _ = contract.validate_revision(config, self.root, requirements, self.revision())
                for later in (subset, revised):
                    self.assertEqual("file_imports" in later, carried)
                    self.assertEqual(later.get("file_imports"), requirements.get("file_imports"))
                    # Where the two cuts differ (the earlier limit holds one capability, today's both), the
                    # later contract's scopes are those of its requirements.
                    with patch.object(scopes, "MAX_TOKENS", 10 ** 6), patch.object(scopes, "EARLIER_MAX_TOKENS", 1):
                        self.assertEqual(scopes._scopes(later), scopes._scopes(requirements))
                        self.assertEqual(len(scopes._scopes(later)), 1 if carried else 2)

    def test_a_later_contract_states_the_rule_and_the_limit_of_the_jobs_plan_whatever_the_limit_is_by_then(self):
        # The other half of the test above, which holds that a job whose plan does not say how it is cut gets
        # nothing said later. A job whose plan says it (the plan's ``scopes``) makes every later plan like the
        # plan in force: it says its cut too, with the rule and the limit that plan states. Before, a later plan
        # was stamped with the constants of the version that made it: with another limit by then it stated that
        # one and was cut by it, so the scopes the job's authors had written named other files.
        from nanolize import scopes
        with patch.object(scopes, "MAX_TOKENS", 1):  # the limit when the job was submitted: a scope for each capability
            config, plan = self.start(excluded=[])
        self.assertEqual(plan["scopes"], {"rule": scopes.RULE, "max_tokens": 1})
        self.assertGreater(scopes.MAX_TOKENS, 1)  # and this version's limit by the time the job plans again
        _, subset = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"])
        revised, _ = contract.validate_revision(config, self.root, plan, self.revision())
        for later in (subset, revised):
            self.assertEqual(later.get("scopes"), plan["scopes"])
            self.assertEqual(scopes._scopes(later), scopes._scopes(plan))
            self.assertEqual(len(scopes._scopes(later)), 2)
        # A plan made now without the plan in force states this version's limit, which holds both in one scope.
        fresh = ex._replan(config, self.root, config["manifest"])
        self.assertEqual((fresh["scopes"], len(scopes._scopes(fresh))),
                         ({"rule": scopes.RULE, "max_tokens": scopes.MAX_TOKENS}, 1))

    def test_a_contract_id_cannot_name_a_file_outside_the_jobs_plans(self):
        config, plan = self.start()
        for identity in ("../config", "contract-0", "verification-3", "contract-3/x", "", None):
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "Not a contract id"):
                contract.store(self.job, identity, plan)
        self.assertEqual(sorted(path.name for path in (self.job / "plans").iterdir()), ["initial.json"])

    def test_requirements_changed_under_a_diagnostic_contract_are_refused(self):
        config, plan = self.start()
        record, subset = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"])
        contract.store(self.job, "contract-3", subset)
        self.assertEqual(contract.requirements_plan(self.job, "initial", record), plan)
        self.assertEqual(contract.requirements_plan(self.job, "initial"), plan)  # under the initial contract: no record
        changed = "requirements a diagnostic contract selected from changed"
        with self.assertRaisesRegex(ex.CheckpointInvalid, changed):  # the selection is not its own requirements
            contract.requirements_plan(self.job, "contract-3", record)
        ex._save(self.job / "plans" / "initial.json", subset)  # the requirements shrunk to the selection
        with self.assertRaisesRegex(ex.CheckpointInvalid, changed):
            contract.requirements_plan(self.job, "initial", record)


class SaveContractTests(ContractFixture):
    def test_a_diagnostic_contract_selects_checks_and_the_requirements_stay_whole(self):
        # test_agent_controller: revisions_retain_original_obligations_and_old_evidence (the contract's part)
        config, plan = self.start()
        before = copy.deepcopy(plan)
        record, subset = contract.save_contract(config, self.root, plan, "Explore a narrower comparison ",
                                                notes="Compare the export only", check_names=["check-2"],
                                                environment={"hypothesis": "locale-dependent output"})
        self.assertEqual(self.retained(subset), ["export-check"])
        self.assertEqual(plan, before)  # the requirements plan the selection was made from is untouched
        self.assertEqual({key: record[key] for key in ("parent", "requirements", "checks", "authorization", "reason")},
                         {"parent": "initial", "requirements": "initial", "checks": ["check-2"], "authorization": None,
                          "reason": "Explore a narrower comparison"})
        contract.store(self.job, "contract-3", subset)
        requirements = contract.requirements_plan(self.job, "initial", record)
        self.assertEqual(self.retained(requirements), ["core-contract", "export-check"])
        self.assertEqual(self.retained(ex._read(self.job / "plan.json")), ["export-check"])
        self.assertIn("does not remove", " ".join(record["limits"]))

    def test_no_selection_is_every_requirement_and_an_empty_one_is_none(self):
        config, plan = self.start()
        record, whole = contract.save_contract(config, self.root, plan, "Restore the complete contract")
        self.assertEqual(whole, plan)
        self.assertIsNone(record["checks"])
        record, empty = contract.save_contract(config, self.root, plan, "Diagnostic subset", check_names=[])
        self.assertEqual(self.retained(empty), [])
        self.assertEqual(record["checks"], [])
        # The scope is the owner's, not a contract's.
        self.assertEqual(empty["selection"]["kept"], plan["selection"]["kept"])

    def test_a_contract_cannot_introduce_a_check_the_owner_did_not_authorize(self):
        config, plan = self.start(excluded=["extra"])  # export-check is retired with its capability
        self.assertEqual(self.retained(plan), ["core-contract"])
        for names, problem in ((["shell"], "Not a behavior check"), (["check-9"], "Not a behavior check"),
                               (["check-2"], "Not a behavior check"), (["check-1", "check-1"], "each check once"),
                               ("check-1", "list of check ids"), ([1], "list of check ids")):
            with self.subTest(names=names), self.assertRaisesRegex(Refused, problem), \
                    patch.object(ex, "_replan", side_effect=AssertionError("planned a refused selection")):
                contract.save_contract(config, self.root, plan, "Invent a check", check_names=names)
        # Ids only, whoever calls: a name the job has is refused like one it lacks.
        for names in (["core-contract"], ["export-check"], ["check-1 "]):
            with self.subTest(names=names), self.assertRaisesRegex(Refused, "Not a behavior check"):
                contract.save_contract(config, self.root, plan, "By name", check_names=names)

    def test_a_selection_renumbers_the_current_ids_but_never_the_requirement_ids(self):
        # test_controller_feedback: subset_pass_cannot_clear_another_check_or_reuse_renumbered_alias (the ids' part)
        config, plan = self.start()
        _, subset = contract.save_contract(config, self.root, plan, "Subset renumbers aliases", check_names=["check-2"])
        self.assertEqual([item["id"] for item in rewrite.contract(subset)["behavior_obligations"]], ["check-1"])
        self.assertEqual(contract.obligations(plan, subset), [
            {"id": "check-1", "capabilities": ["core"], "comparison": "output", "current": None, "kind": "runtime_probe"},
            {"id": "check-2", "capabilities": ["extra"], "comparison": "exit", "current": "check-1", "kind": "runtime_probe"}])
        # With the frozen baseline's durations a controller also sees how long each ran on the original.
        timed = contract.obligations(plan, subset, {"core-contract": 12.34, "export-check": None})
        self.assertEqual([item.get("original_seconds") for item in timed], [12.3, None])
        designed = {**plan, "manifest": {**plan["manifest"], "checks": [
            {**check, "role": "contract", "test_nodes": ["tests/nanolize_contracts/extra/test_export.py"]} if index else check
            for index, check in enumerate(plan["manifest"]["checks"])]}}
        self.assertEqual([item["kind"] for item in contract.obligations(designed, designed)], ["runtime_probe", "leaf_test"])
        # The three kinds: tests of the original repository, other commands that observe the running code, leaf tests.
        python = sys.executable
        for argv, extra, expected in (([python, "-m", "pytest", "tests/test_core.py"], {}, "upstream_test"),
                                      ([python, "-m", "unittest", "tests.test_core"], {}, "upstream_test"),
                                      (["make", "check"], {"test_nodes": ["tests/test_core.py"]}, "upstream_test"),
                                      ([python, "-c", "import core"], {}, "runtime_probe"),
                                      # A contract its owner wrote is no designed test: only one with its test file is.
                                      ([python, "-c", "import core"], {"role": "contract"}, "runtime_probe"),
                                      ([python, "-m", "pytest", "tests/leaf/test_one.py"],
                                       {"role": "contract", "test_nodes": ["tests/leaf/test_one.py"]}, "leaf_test")):
            self.assertEqual(contract.kind({"argv": argv, **extra}), expected, argv)
        adapted = {**plan, "manifest": {**plan["manifest"], "checks": [{**plan["manifest"]["checks"][0], "role": "adapted"},
                                                                       *plan["manifest"]["checks"][1:]]}}
        self.assertEqual([item.get("adapted") for item in contract.obligations(adapted, adapted)], [True, None])
        # The next selection is made from the requirements again: check-1 is still core-contract.
        _, other = contract.save_contract(config, self.root, plan, "The other half", check_names=["check-1"])
        self.assertEqual(self.retained(other), ["core-contract"])
        self.assertEqual([item["current"] for item in contract.obligations(plan, plan)], ["check-1", "check-2"])

    def test_a_contract_record_and_its_refusals_never_name_a_check(self):
        config, plan = self.start()
        record, _ = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"])
        self.assertEqual(record["checks"], ["check-2"])
        refusals = []
        for names in (["check-1", "missing"], ["export-check"]):
            with self.assertRaises(Refused) as refused:
                contract.save_contract(config, self.root, plan, "Probe", check_names=names)
            refusals.append(str(refused.exception).replace(names[-1], "<value>"))
        self.assertEqual(refusals[0], refusals[1])  # a real name and a missing one are refused alike
        for text in (json.dumps(record), refusals[0], json.dumps(contract.obligations(plan, plan))):
            self.assertNotIn("export-check", text)
            self.assertNotIn("core-contract", text)

    def test_an_adaptation_and_the_check_it_adapts_are_selected_together(self):
        self.manifest["checks"].append({"name": "core-adapted", "role": "adapted", "adapts": "core-contract",
                                        "capabilities": ["core"], "test_nodes": ["tests/test_core.py"], "argv": PASS})
        config, plan = self.start()  # check-1 core-contract, check-2 core-adapted, check-3 export-check
        with self.assertRaisesRegex(Refused, "check-2 adapts check-1: select both"):
            contract.save_contract(config, self.root, plan, "Half of a pair", check_names=["check-2"])
        _, pair = contract.save_contract(config, self.root, plan, "The pair", check_names=["check-1", "check-2"])
        self.assertEqual(self.retained(pair), ["core-contract", "core-adapted"])

    def test_an_adaptation_outside_the_scope_goes_with_the_check_it_adapts(self):
        self.manifest["checks"].append({"name": "extra-adapted", "role": "adapted", "adapts": "core-contract",
                                        "capabilities": ["extra"], "argv": PASS})
        config, plan = self.start(excluded=["extra"])
        self.assertEqual([check["name"] for check in plan["checks"]["retired"]], ["extra-adapted", "export-check"])
        _, empty = contract.save_contract(config, self.root, plan, "Nothing selected", check_names=[])
        self.assertEqual([check["name"] for check in empty["manifest"]["checks"]], ["export-check"])
        _, whole = contract.save_contract(config, self.root, plan, "Everything")
        self.assertEqual(whole["checks"], plan["checks"])  # checks outside the scope stay as the planner classified them

    def test_a_contract_needs_a_reason_and_bounded_notes(self):
        config, plan = self.start()
        for arguments in ({"reason": "  "}, {"reason": None}, {"reason": "r" * 4001},
                          {"reason": "ok", "notes": "n" * 4001}, {"reason": "ok", "notes": None},
                          {"reason": "ok", "environment": ["a note"]},
                          {"reason": "ok", "environment": {"note": "n" * 4000}},
                          {"reason": "ok", "environment": {"note": {1, 2}}}):
            with self.subTest(arguments=str(arguments)[:60]), self.assertRaises(Refused):
                contract.save_contract(config, self.root, plan, **arguments)

    def test_a_contract_is_planned_on_the_source_of_its_requirements(self):
        config, plan = self.start()
        (self.root / "core.py").write_text("def read(config, key, default):\n    return default\n")
        self.git("commit", "--quiet", "-am", "A later candidate")
        with self.assertRaisesRegex(ex.SourceVersionChanged, "original source"):
            contract.save_contract(config, self.root, plan, "Planned on a candidate", check_names=["check-1"])

    def test_the_author_is_told_why_the_contract_in_force_was_saved(self):
        config, plan = self.start()
        record, _ = contract.save_contract(config, self.root, plan, "Narrow to the export", notes="Other checks pass",
                                           check_names=["check-2"], environment={"python": "3.12 assumed"})
        self.assertEqual(contract.refinement(record), {"reason": "Narrow to the export", "notes": "Other checks pass",
                                                       "environment": {"python": "3.12 assumed"}})
        self.assertEqual(contract.refinement(), {"reason": "Owner-selected input", "notes": "", "environment": {}})


class RevisionTests(ContractFixture):
    UNCHANGED = ({"reason": "Question only"}, {"reason": "Empty change", "checks": []},
                 {"reason": "Empty lists", "prepare_checks": [], "candidate_checks": [], "installation_checks": []})

    def test_a_revision_request_is_data_and_validating_it_runs_nothing(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (the proposal)
        config, plan = self.start()
        saved = (self.job / "config.json").read_bytes()
        with patch.object(verification, "_run_check", side_effect=AssertionError("a proposed check ran")), \
                patch.object(ex, "_checks_phase", side_effect=AssertionError("a proposed check ran")):
            request = contract.request_revision(config, self.root, plan, self.revision())
        self.assertEqual(request, {"schema_version": 1, "revision": self.revision(), "owner_revision": "initial"})
        self.assertFalse(self.marker.exists())
        self.assertEqual((self.job / "config.json").read_bytes(), saved)
        self.assertEqual(contract.stored(self.job, "initial"), plan)
        self.assertEqual(sorted(path.name for path in (self.job / "plans").iterdir()), ["initial.json"])

    def test_a_revision_only_appends_checks_and_changes_nothing_else(self):
        # test_controller_revisions: existing_checks_and_new_requirements_cannot_be_weakened (the validation)
        config, plan = self.start(candidate_checks=[{"name": "lint", "argv": PASS}])
        for revision, problem in (
                (self.revision("core-contract"), r"new names: checks names a check that exists"),
                ({"reason": "Weaker lint", "candidate_checks": [{"name": "lint", "argv": ["true"]}]},
                 r"new names: candidate_checks names a check that exists"),
                ({"reason": "More attempts", "max_attempts": 99}, "nothing else"),
                ({"reason": "Other scope", "checks": self.revision()["checks"], "selection": {"excluded": []}},
                 "nothing else"),
                ({"reason": "Not a list", "checks": {"name": "x"}}, "list of check definitions"),
                ({"checks": self.revision()["checks"]}, "reason is text"),
                ("append a check", "nothing else")):
            with self.subTest(revision=str(revision)[:50]), self.assertRaisesRegex(Refused, problem):
                contract.validate_revision(config, self.root, plan, revision)

    def test_a_reason_alone_or_an_empty_append_is_not_a_revision(self):
        # test_controller_messages: reason_only_and_empty_revisions_remain_invalid
        config, plan = self.start()
        for revision in self.UNCHANGED:
            with self.subTest(revision=revision), self.assertRaisesRegex(Refused, "does not contain a change"):
                contract.request_revision(config, self.root, plan, revision)

    def test_the_library_a_job_already_has_is_not_a_revision_either(self):
        config, plan = self.start(knowledge=True)
        same = {"reason": "The same library", "knowledge": copy.deepcopy(plan["manifest"]["knowledge"])}
        for revision in (*self.UNCHANGED, same):
            with self.subTest(revision=sorted(revision)), self.assertRaisesRegex(Refused, "does not contain a change"):
                contract.request_revision(config, self.root, plan, revision)

    def test_a_revision_may_append_owner_checks_validated_like_the_owners_own(self):
        config, plan = self.start(candidate_checks=[{"name": "lint", "argv": PASS}])
        install = {"name": "smoke", "argv": ["{python}", "-c", "import core"]}
        revision = {"reason": "Check the installed package", "installation_checks": [install],
                    "candidate_checks": [{"name": "types", "argv": PASS, "timeout": 60}],
                    "prepare_checks": [{"name": "build", "argv": PASS}]}
        _, grant = contract.validate_revision(config, self.root, plan, revision)
        self.assertEqual(grant["checks"], [])
        self.assertEqual(grant["candidate_checks"], [{"name": "types", "argv": PASS, "compare": "exit", "timeout": 60}])
        self.assertEqual([check["name"] for check in grant["installation_checks"]], ["smoke"])
        self.assertEqual([check["name"] for check in grant["prepare_checks"]], ["build"])
        for bad, problem in (
                ({"installation_checks": [{**install, "argv": [sys.executable, "-c", "import core"]}]}, "fresh interpreter"),
                ({"prepare_checks": [{"name": "build", "argv": []}]}, "prepare_checks: argv"),
                ({"candidate_checks": [{"name": "types", "argv": ["true"], "shell": True}]}, "candidate_checks: each")):
            with self.subTest(bad=str(bad)[:40]), self.assertRaisesRegex(Refused, problem):
                contract.validate_revision(config, self.root, plan, {"reason": "Malformed", **bad})

    def test_the_planner_refuses_a_proposed_check_it_cannot_plan(self):
        config, plan = self.start()
        for change, problem in (({"capabilities": ["payments"]}, "unknown capability"),
                                ({"test_nodes": ["tests/test_missing.py::test_export"]}, "does not exist in the repo"),
                                ({"argv": "pytest"}, "argv must be a nonempty list")):
            revision = self.revision()
            revision["checks"][0].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(Refused, problem):
                contract.validate_revision(config, self.root, plan, revision)

    def test_a_replacement_library_matches_the_source_and_scope_of_the_one_it_replaces(self):
        # test_controller_revisions: restored_candidate_receives_current_complete_knowledge (the revision's validity)
        config, plan = self.start(knowledge=True)
        library = self.rebuilt_library(plan, {"schema_version": 1, "contracts": [{
            "id": "owner-correction", "capabilities": ["core"], "kind": "interface", "status": "reviewed",
            "statement": "Owner revision preserves falsey values.", "evidence_ids": [], "details": {}}]})
        replaced, grant = contract.validate_revision(config, self.root, plan, {"reason": "Complete semantic correction",
                                                                             "knowledge": library})
        self.assertEqual(replaced["manifest"]["knowledge"], library)
        self.assertEqual(grant["knowledge"], library)
        self.assertEqual(grant["checks"], [])
        self.assertIn("Owner revision preserves falsey values.",
                      [item["statement"] for item in replaced["manifest"]["knowledge"]["contracts"]])
        other_scope = {**library, "capabilities_sha256": "0" * 64}
        other_source = {**library, "source_binding": {"graph_sha256": "1" * 64, "content_sha256": "2" * 64,
                                                      "git_head": "3" * 40}}
        for changed in (other_scope, other_source, {"overview": "Only an overview"}):
            with self.subTest(changed=sorted(changed)), self.assertRaisesRegex(Refused, "same source and scope"):
                contract.validate_revision(config, self.root, plan, {"reason": "Another library", "knowledge": changed})
        with self.assertRaisesRegex(Refused, "whole knowledge library"):
            contract.validate_revision(config, self.root, plan, {"reason": "A fragment", "knowledge": library["contracts"]})
        for malformed in ({**library, "contracts": 5}, {**library, "contracts": [{"id": ["x"]}, 7]}):
            with self.subTest(malformed=str(malformed["contracts"])), self.assertRaises(Refused):  # the planner's refusal
                contract.validate_revision(config, self.root, plan, {"reason": "Malformed", "knowledge": malformed})

class RefreezeTests(ContractFixture):
    AUTHORIZED = {"authorization": "authorization-5", "checks": None}  # all refreeze reads of a contract record

    def test_a_change_of_contract_owes_one_capture_and_only_a_whole_contracts_validates_leaf_tests(self):
        # test_controller_revisions: restored_candidate_receives_current_complete_knowledge (what is observed again).
        # Before, the first step was write_test_facts: for new requirements, once, with the facts policy and a library.
        config, plan = self.start(knowledge=True, check_validation={"design": True})
        record, _ = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"])
        self.assertEqual(contract.refreeze(config, record), [
            {"step": "capture_baseline", "needed": True, "validate_leaf_tests": False, "acceptance": False}])
        # Every requirement again: the final comparison runs under it, so its baseline is no diagnostic one.
        record, _ = contract.save_contract(config, self.root, plan, "Restore")
        whole = [{"step": "capture_baseline", "needed": True, "validate_leaf_tests": True, "acceptance": True}]
        self.assertEqual(contract.refreeze(config, record), whole)
        self.assertEqual((contract.whole(None), contract.whole(record), contract.whole({**record, "checks": []})),
                         (True, True, False))
        # New requirements: the same one step, whatever they append and whether or not the job has a library.
        self.assertEqual(contract.refreeze(config, self.AUTHORIZED), whole)
        none = {key: value for key, value in config.items() if key != "check_validation"}
        self.assertEqual(contract.refreeze(none, self.AUTHORIZED), [{**whole[0], "validate_leaf_tests": False}])


class AuthorizationTests(ContractFixture):
    HEAD = {"candidate": "candidate-2", "selected": {"id": "candidate-2", "reason": "Fewest failures"},
            "delivered": False, "contract": "initial", "requirements_contract": "initial", "owner_revision": "initial",
            "environment_revision": 0, "original_environment_revision": 0, "awaiting": None}

    def grant(self, config, plan, revision=None, chain=(), **options):
        """``config`` is config.json; ``chain`` the authorizations saved so far."""
        return contract.authorize(config, list(chain), self.root, plan, revision or self.revision(),
                                  allow_execution=True, **options)

    def test_an_authorization_is_a_record_and_config_json_never_changes(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (the grant)
        config, plan = self.start()
        saved, before = (self.job / "config.json").read_bytes(), copy.deepcopy(config)
        with self.assertRaisesRegex(PermissionError, "allow_execution"):
            contract.authorize(config, [], self.root, plan, self.revision())
        with patch.object(verification, "_run_check", side_effect=AssertionError("an authorized check ran")):
            record, revised = self.grant(config, plan)
        self.assertFalse(self.marker.exists())  # saving the grant executed nothing
        self.assertEqual({key: value for key, value in record.items() if key != "grant"},
                         {"schema_version": 1, "job_id": config["job_id"], "owner_profile": config["owner_profile"],
                          "base_commit": config["base_commit"], "parent": "initial",
                          "reason": "Add explicit owner observation", "request_id": None,
                          "manifest_sha256": revised["manifest_sha256"]})
        self.assertEqual([check["name"] for check in record["grant"]["checks"]], ["extra-contract"])
        self.assertEqual(self.retained(revised), ["core-contract", "export-check", "extra-contract"])
        effective = contract.effective_config(config, [("authorization-5", record)], "authorization-5")
        self.assertEqual([check["name"] for check in effective["manifest"]["checks"]],
                         ["core-contract", "export-check", "extra-contract"])
        self.assertEqual({key: value for key, value in effective.items() if key != "manifest"},
                         {key: value for key, value in config.items() if key != "manifest"})
        self.assertEqual(config, before)  # the saved configuration is extended in a copy, never in place
        self.assertEqual((self.job / "config.json").read_bytes(), saved)
        self.assertEqual(contract.stored(self.job, "initial"), plan)

    def test_only_an_authorization_extends_what_the_job_may_execute(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (no authority)
        config, plan = self.start()
        request = contract.request_revision(config, self.root, plan, self.revision())
        self.assertEqual(contract.effective_config(config, [], "initial"), config)
        # A request is no authorization: the journal's chain never holds one, and a head naming one is changed state.
        reference = ledger.put(self.job, "revision_request", request)
        _append(self.job, {"kind": "op", "session": 1, "tool": "request_revision", "caller": "strategy:controller",
                           "status": "ok", "started_at": "t", "artifacts": [reference]})
        history = read_journal(self.job, strict=True)
        self.assertEqual(contract.authorizations(self.job, history), [])
        self.assertEqual(contract.effective_config(config, contract.authorizations(self.job, history), "initial"), config)
        with self.assertRaisesRegex(ex.CheckpointInvalid, "names no chain of authorizations"):
            contract.effective_config(config, [(reference["id"], request)], reference["id"])

    def test_the_contract_of_an_authorization_carries_the_new_requirements(self):
        config, plan = self.start(knowledge=True, check_validation={"design": True})
        _, revised = self.grant(config, plan)
        saved = contract.authorized_contract("authorization-5", parent="contract-3")
        self.assertEqual(saved, {"schema_version": 1, "parent": "contract-3", "requirements": None, "checks": None,
                                 "authorization": "authorization-5", "reason": "The owner authorized new requirements",
                                 "notes": "", "environment": {}})
        contract.store(self.job, "contract-6", revised)
        self.assertEqual(contract.requirements_plan(self.job, "contract-6", saved), revised)
        # The owner's own reason stays with the authorization: it may name checks or paths, and this reaches the author.
        self.assertEqual(contract.refinement(saved)["reason"], "The owner authorized new requirements")
        steps = {step["step"]: step for step in contract.refreeze(config, saved)}
        self.assertEqual(list(steps), ["capture_baseline"])
        self.assertTrue(steps["capture_baseline"]["acceptance"])

    def test_authorizations_form_a_chain_and_each_extends_the_one_before(self):
        config, plan = self.start()
        first, revised = self.grant(config, plan)
        second, _ = self.grant(config, revised, {"reason": "Lint the candidate", "candidate_checks": [
            {"name": "lint", "argv": PASS}]}, chain=[("authorization-5", first)], owner_revision="authorization-5")
        self.assertEqual(second["parent"], "authorization-5")
        chain = [("authorization-5", first), ("authorization-9", second)]
        latest = contract.effective_config(config, chain, "authorization-9")
        self.assertEqual([check["name"] for check in latest["manifest"]["checks"]][-1], "extra-contract")
        self.assertEqual([check["name"] for check in latest["candidate_checks"]], ["lint"])
        self.assertEqual([contract.owner_revision(contract.lineage(chain, revision))
                          for revision in ("initial", "authorization-5", "authorization-9")],
                         ["initial", "authorization-5", "authorization-9"])
        for broken, revision in ((chain[1:], "authorization-9"), (chain, "authorization-7"),
                                 ([chain[0], ("authorization-9", {**second, "parent": "authorization-9"})],
                                  "authorization-9"), ([chain[0], ("authorization-9", {**second, "parent": None})],
                                                       "authorization-9")):
            with self.subTest(revision=revision), \
                    self.assertRaisesRegex(ex.CheckpointInvalid, "names no chain of authorizations"):
                contract.effective_config(config, broken, revision)
        # The second authorization cannot grant the first again: the check exists now.
        with self.assertRaisesRegex(Refused, "names a check that exists"):
            self.grant(config, revised, chain=chain[:1], owner_revision="authorization-5")

    def test_a_changed_authorization_is_refused_before_anything_is_computed(self):
        # test_controller_revisions: tampered_grant_fails_without_execution
        config, plan = self.start()
        record, _ = self.grant(config, plan)
        for field in ("owner_profile", "job_id", "base_commit"):
            with self.subTest(field=field), self.assertRaisesRegex(ex.CheckpointInvalid, "another job, owner, source"):
                contract.effective_config(config, [("authorization-1", {**record, field: "another-owner"})],
                                          "authorization-1")
        repeated = copy.deepcopy(record)
        repeated["grant"]["checks"][0]["name"] = "core-contract"  # a hand-made record replacing a reviewed check
        with self.assertRaisesRegex(ex.CheckpointInvalid, "replaces an existing check"):
            contract.effective_config(config, [("authorization-1", repeated)], "authorization-1")
        # As the ledger keeps it: the journal names the artifact's digest, so changed bytes are refused on reading.
        reference = ledger.put(self.job, "authorization", record)
        _append(self.job, {"kind": OWNER, "session": 1, "tool": "authorize", "caller": "owner", "status": "ok",
                           "started_at": "t", "artifacts": [reference]})
        history = read_journal(self.job, strict=True)
        self.assertEqual(contract.authorizations(self.job, history), [(reference["id"], record)])
        path = self.job / "artifacts" / (reference["id"] + ".json")
        weakened = ex._read(path)
        weakened["grant"]["checks"][0]["argv"] = ["true"]
        ex._save(path, weakened)
        with self.assertRaisesRegex(ex.CheckpointInvalid, "artifact changed"):
            contract.authorizations(self.job, history)
        self.assertFalse(self.marker.exists())

    def test_approving_a_request_takes_the_revision_as_it_was_proposed(self):
        # test_controller_revisions: pause_requires_matching_owner_grant_and_can_resume (the match)
        config, plan = self.start()
        request = ("revision_request-4", contract.request_revision(config, self.root, plan, self.revision()))
        different = self.revision()
        different["reason"] = "Other request"
        with self.assertRaisesRegex(Refused, "does not match"):
            self.grant(config, plan, different, request=request)
        first, revised = self.grant(config, plan, self.revision("other-contract"))
        with self.assertRaisesRegex(Refused, "does not match"):  # proposed before another authorization was granted
            self.grant(config, revised, request=request, chain=[("authorization-2", first)],
                       owner_revision="authorization-2")
        record, _ = self.grant(config, plan, request=request)
        self.assertEqual(record["request_id"], "revision_request-4")

    def test_an_authorization_advances_the_contract_and_both_revisions_and_keeps_the_code(self):
        # test_controller_revisions: proposal_has_no_authority_and_grant_invalidates_prior_observations (what expires)
        head = contract.advance({**self.HEAD, "contract": "contract-3", "environment_revision": 2},
                                "authorization-5", "contract-6")
        self.assertEqual(head, {**self.HEAD, "owner_revision": "authorization-5", "contract": "contract-6",
                                "requirements_contract": "contract-6", "environment_revision": 3,
                                "original_environment_revision": 1, "selected": None})
        self.assertEqual(self.HEAD["selected"]["id"], "candidate-2")  # the head it was given is not changed
        # The owner's decision (plan 10): an authorization reopens a delivered job; it delivers again after a resume.
        reopened = contract.advance({**self.HEAD, "delivered": True}, "authorization-5", "contract-6")
        self.assertEqual((reopened["delivered"], reopened["candidate"]), (False, "candidate-2"))

    def test_authorizing_a_revision_does_not_answer_a_pending_question(self):
        # test_controller_messages: authorizing_revision_does_not_resolve_unanswered_question
        question = {"kind": "clarification", "id": "clarification-1"}
        head = contract.advance({**self.HEAD, "awaiting": question}, "authorization-5", "contract-6")
        self.assertEqual(head["awaiting"], question)
        request = {"kind": "authorization", "id": "revision_request-4"}
        head = contract.advance({**self.HEAD, "awaiting": request}, "authorization-5", "contract-6")
        self.assertIsNone(head["awaiting"])

    def test_a_selection_after_an_authorization_keeps_every_authorized_requirement(self):
        # test_controller_revisions: existing_checks_and_new_requirements_cannot_be_weakened
        config, plan = self.start()
        record, revised = self.grant(config, plan)
        contract.store(self.job, "contract-6", revised)
        chain = [("authorization-5", record)]
        effective = contract.effective_config(config, chain, "authorization-5")
        selected, subset = contract.save_contract(effective, self.root, revised, "Diagnostic subset",
                                                  check_names=["check-1"], parent="contract-6", requirements_id="contract-6")
        contract.store(self.job, "contract-7", subset)
        self.assertEqual(self.retained(ex._read(self.job / "plan.json")), ["core-contract"])
        requirements = contract.requirements_plan(self.job, "contract-6", selected)
        self.assertEqual(self.retained(requirements), ["core-contract", "export-check", "extra-contract"])
        with self.assertRaisesRegex(Refused, "nothing else"):
            self.grant(config, revised, {"reason": "weaken", "max_attempts": 99}, chain=chain,
                       owner_revision="authorization-5")


class ReviewedGuaranteeTests(ContractFixture):
    """The guarantees a review of this module found missing (findings 1 to 11) or untested."""

    def test_a_library_the_authors_contract_cannot_be_compiled_from_is_no_revision(self):
        # Finding 1: the planner accepts it, the author's contract (rewrite.contract) cannot be built from it.
        config, plan = self.start(knowledge=True, excluded=["extra"])
        mixed = {"schema_version": 1, "contracts": [{
            "id": "owner-mixed", "capabilities": ["core", "extra"], "kind": "interface", "status": "reviewed",
            "statement": "Export uses the core reader.", "evidence_ids": [], "details": {}}]}
        revision = {"reason": "Corrected library", "knowledge": self.rebuilt_library(plan, mixed)}
        with self.assertRaisesRegex(Refused, "explicit scope adaptation"):
            contract.authorize(config, [], self.root, plan, revision, allow_execution=True)
        with self.assertRaisesRegex(Refused, "do not plan on the job's original source"):
            contract.request_revision(config, self.root, plan, revision)

    def test_controller_input_of_any_shape_is_refused_and_never_raised(self):
        # Finding 2: too deep, too long or too many digits must not leave as RecursionError, OSError or ValueError.
        config, plan = self.start()
        deep = []
        for _ in range(600):
            deep = [deep]
        check = {"name": "new-check", "capabilities": ["extra"], "argv": PASS}
        for arguments in ({"environment": {"note": deep}}, {"check_names": ["check-" + "9" * 5000]},
                          {"check_names": ["check-" + "9" * 7]}, {"reason": "r\x00"}, {"notes": "line\x1b[31m"}):
            with self.subTest(arguments=str(arguments)[:40]), self.assertRaises(Refused):
                contract.save_contract(config, self.root, plan, **{"reason": "Diagnose", **arguments})
        for revision in ({"reason": "r", "checks": [{**check, "inputs": deep}]},
                         {"reason": "r", "checks": [{**check, "test_nodes": ["tests/" + "x" * 300 + ".py::test"]}]},
                         {"reason": "r", "checks": [{**check, "inputs": ["x" * 1000] * 1001}]}):
            with self.subTest(revision=str(revision)[:60]), self.assertRaises(Refused):
                contract.request_revision(config, self.root, plan, revision)
        with self.assertRaisesRegex(Refused, "at most 1000000 characters"):
            contract.request_revision(config, self.root, plan, {"reason": "r", "checks": [{**check, "inputs": ["x" * 1000] * 1001}]})
        self.assertFalse(self.marker.exists())

    def test_requirements_that_no_longer_plan_are_changed_source_and_their_paths_are_not_named(self):
        # Finding 3: nothing the controller passes reaches the planner but a selection, so this is no refusal.
        self.manifest["checks"].append({"name": "core-adapted", "role": "adapted", "adapts": "core-contract",
                                        "capabilities": ["core"], "test_nodes": ["tests/test_core.py"], "argv": PASS})
        config, plan = self.start()
        other = self.base / "original-worktree"
        self.git("worktree", "add", "-q", "--detach", str(other))
        (other / "tests" / "test_core.py").unlink()
        with self.assertRaises(ex.SourceVersionChanged) as raised:
            contract.save_contract(config, other, plan, "Diagnose")
        self.assertNotIn("test_core", str(raised.exception))
        # The owner sees the planner's reason for refusing a proposal, without the job's private paths.
        revision = self.revision()
        revision["checks"][0]["test_nodes"] = ["tests/" + "y" * 400 + ".py"]  # the system's error names the full path
        with self.assertRaises(Refused) as refused:
            contract.validate_revision(config, self.root, plan, revision)
        self.assertIn("File name too long: '<private>/tests/yyy", str(refused.exception))
        self.assertNotIn(str(self.base), str(refused.exception))
        self.assertLessEqual(len(str(refused.exception)), ex.MAX_PROBLEM_LENGTH)

    def test_an_appended_check_takes_no_id_nanolize_gives_and_no_name_the_job_has(self):
        # Finding 4: a check named check-1 would shadow the alias of the first requirement.
        config, plan = self.start(candidate_checks=[{"name": "lint", "argv": PASS}])
        for name in ("check-1", "check-9", "candidate-check-1", "installation-1", "prepare-1", "initial", "contract-1",
                     " core-contract", "core-contract ", "lint "):
            field = "candidate_checks" if name.strip() == "lint" else "checks"
            revision = {"reason": "Add", field: [{**self.revision()["checks"][0], "name": name}]}
            if field != "checks":
                revision[field][0] = {"name": name, "argv": PASS}
            with self.subTest(name=name), self.assertRaisesRegex(Refused, "names a check that exists or an id"):
                contract.validate_revision(config, self.root, plan, revision)

    def owner_library(self):
        """A job whose reviewed check names a reviewed knowledge contract (no fact)."""
        self.manifest["checks"].append({"name": "export-check", "capabilities": ["extra"], "compare": "exit", "argv": PASS})
        note = {"schema_version": 1, "contracts": [{
            "id": "owner-note", "capabilities": ["core"], "kind": "interface", "status": "reviewed",
            "statement": "A present value is returned even when it is false.", "evidence_ids": [], "details": {}}]}
        self.manifest["knowledge"] = build_knowledge(plan_capabilities(self.root, self.manifest, excluded=[])["manifest"], note)
        self.manifest["checks"][0]["knowledge_ids"] = ["owner-note"]
        self.manifest["checks"].pop()  # start() appends export-check again
        return self.start()

    def test_a_replacement_library_keeps_every_contract_an_existing_check_names(self):
        # Finding 5a: a reviewed contract a check names must stay in a replaced library.
        config, plan = self.owner_library()
        library = self.rebuilt_library(plan)  # without owner-note
        with self.assertRaisesRegex(Refused, "knowledge_ids must name knowledge contracts"):
            contract.authorize(config, [], self.root, plan, {"reason": "Rebuilt", "knowledge": library},
                               allow_execution=True)
        kept = {**library, "overview": "A corrected overview.", "contracts": [*library["contracts"], next(
            item for item in plan["manifest"]["knowledge"]["contracts"] if item["id"] == "owner-note")]}
        record, revised = contract.authorize(config, [], self.root, plan, {"reason": "Rebuilt", "knowledge": kept},
                                             allow_execution=True)
        self.assertEqual(revised["manifest"]["checks"][0]["knowledge_ids"], ["owner-note"])
        # The configuration the job runs under follows the same rule, so it plans as the requirements do.
        effective = contract.effective_config(config, [("authorization-5", record)], "authorization-5")
        self.assertEqual(effective["manifest"]["knowledge"], record["grant"]["knowledge"])
        ex._replan(effective, self.root, effective["manifest"])

    def test_a_stored_contract_plan_is_written_once(self):
        # Finding 7: no caller turns a saved contract into another one; a link is never installed.
        config, plan = self.start()
        _, subset = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"])
        with self.assertRaisesRegex(ValueError, "already has another plan"):
            contract.store(self.job, "initial", subset)
        self.assertEqual(contract.stored(self.job, "initial"), plan)
        contract.store(self.job, "initial", plan)  # the same plan again: nothing changes
        contract.store(self.job, "contract-3", subset)
        with self.assertRaisesRegex(ValueError, "already has another plan"):  # before: its own freeze replaced it
            contract.store(self.job, "contract-3", plan)
        self.assertEqual(ex._read(self.job / "plan.json"), subset)
        elsewhere = self.base / "elsewhere.json"
        ex._save(elsewhere, subset)
        (self.job / "plans" / "contract-5.json").symlink_to(elsewhere)
        with self.assertRaises(ValueError):
            contract.install(self.job, "contract-5")
        self.assertEqual(ex._read(self.job / "plan.json"), subset)

    def test_an_authorization_the_state_head_does_not_name_grants_nothing(self):
        # Finding 8: the head is sealed; an authorization whose owner command ended before its seal is no grant.
        config, plan = self.start()
        first, revised = contract.authorize(config, [], self.root, plan, self.revision(), allow_execution=True)
        chain = [("authorization-5", first)]
        second, _ = contract.authorize(config, chain, self.root, revised, self.revision("later-contract"),
                                       owner_revision="authorization-5", allow_execution=True)
        chain.append(("authorization-9", second))
        names = [check["name"] for check in contract.effective_config(config, chain, "authorization-5")["manifest"]["checks"]]
        self.assertEqual(names, ["core-contract", "export-check", "extra-contract"])
        self.assertEqual(contract.effective_config(config, chain, "initial"), config)
        # Only the owner's authorize lines of the journal hold the chain, and of them only the authorization.
        authorization, saved = ledger.put(self.job, "authorization", first), ledger.put(self.job, "contract", {"x": 1})
        _append(self.job, {"kind": "op", "session": 1, "tool": "authorize", "caller": "owner", "status": "ok",
                           "started_at": "t", "artifacts": [ledger.put(self.job, "authorization", second)]})
        _append(self.job, {"kind": OWNER, "session": 1, "tool": "authorize", "caller": "owner", "status": "ok",
                           "started_at": "t", "artifacts": [authorization, saved]})
        self.assertEqual(contract.authorizations(self.job, read_journal(self.job, strict=True)),
                         [(authorization["id"], first)])

    def test_a_requirements_plan_is_the_one_a_diagnostic_contract_names(self):
        # Finding 11: a record of other requirements is changed evidence, even when their manifests are equal.
        config, plan = self.start()
        record, _ = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-2"],
                                           parent="contract-3", requirements_id="initial")
        self.assertEqual((record["parent"], record["requirements"]), ("contract-3", "initial"))
        contract.store(self.job, "contract-6", plan)  # an authorization's contract with the same manifest
        self.assertEqual(contract.requirements_plan(self.job, "initial", record), plan)
        with self.assertRaisesRegex(ex.CheckpointInvalid, "selected from changed"):
            contract.requirements_plan(self.job, "contract-6", record)
        under = contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-1"],
                                       parent="contract-7", requirements_id="contract-6")[0]
        self.assertEqual(under["requirements"], "contract-6")

    def test_the_controller_learns_no_planner_reason_and_the_owner_does(self):
        # Finding 10: the planner's text can say which paths and checks the source has.
        config, plan = self.start()
        revision = self.revision()
        revision["checks"][0]["test_nodes"] = ["tests/test_missing.py::test_export"]
        with self.assertRaises(Refused) as proposed:
            contract.request_revision(config, self.root, plan, revision)
        self.assertEqual(str(proposed.exception), contract.UNPLANNED)
        with self.assertRaisesRegex(Refused, "does not exist in the repository: tests/test_missing.py"):
            contract.authorize(config, [], self.root, plan, revision, allow_execution=True)

    def test_an_authorization_is_validated_under_the_configuration_its_chain_gives(self):
        # Finding 11: authorize takes config.json and the chain, so the caller cannot pass a configuration without
        # an earlier grant; a second grant of the same owner check is refused.
        config, plan = self.start()
        lint = {"reason": "Lint", "candidate_checks": [{"name": "lint", "argv": PASS}]}
        first, revised = contract.authorize(config, [], self.root, plan, lint, allow_execution=True)
        with self.assertRaisesRegex(Refused, "candidate_checks names a check that exists"):
            contract.authorize(config, [("authorization-5", first)], self.root, revised, lint,
                               owner_revision="authorization-5", allow_execution=True)
        for allowed in (1, "yes", [True], None):
            with self.subTest(allowed=allowed), self.assertRaises(PermissionError):
                contract.authorize(config, [], self.root, plan, self.revision(), allow_execution=allowed)


class KernelDetailTests(ContractFixture):
    """Details whose mutations no other test noticed (the review's surviving mutations)."""

    def test_the_effective_configuration_has_the_granted_library_and_every_owner_check_list(self):
        config, plan = self.start(knowledge=True, prepare_checks=[{"name": "build", "argv": PASS}])
        library = {**plan["manifest"]["knowledge"], "overview": "A corrected overview."}
        revision = {"reason": "Everything at once", "knowledge": library,
                    "prepare_checks": [{"name": "build-more", "argv": PASS}],
                    "installation_checks": [{"name": "smoke", "argv": ["{python}", "-c", "import core"]}]}
        record, _ = contract.authorize(config, [], self.root, plan, revision, allow_execution=True)
        effective = contract.effective_config(config, [("authorization-5", record)], "authorization-5")
        self.assertEqual(effective["manifest"]["knowledge"]["overview"], "A corrected overview.")
        self.assertEqual([check["name"] for check in effective["prepare_checks"]], ["build", "build-more"])
        self.assertEqual([check["name"] for check in effective["installation_checks"]], ["smoke"])

    def test_a_granted_library_is_the_planned_one(self):
        config, plan = self.start(knowledge=True)
        library = copy.deepcopy(plan["manifest"]["knowledge"])
        library["contracts"].append({"id": "a-first-note", "capabilities": ["core"], "kind": "interface",
                                     "status": "reviewed", "statement": "Zero is a value.", "evidence_ids": [],
                                     "details": {}})  # the planner sorts contracts by id
        _, grant = contract.validate_revision(config, self.root, plan, {"reason": "Note", "knowledge": library})
        self.assertNotEqual(grant["knowledge"], library)
        self.assertEqual([item["id"] for item in grant["knowledge"]["contracts"]],
                         sorted(item["id"] for item in library["contracts"]))

    def test_a_contract_is_planned_on_the_whole_original_not_only_its_commit(self):
        config, plan = self.start()
        (self.root / "untracked.py").write_text("x = 1\n")  # the same commit, another tree
        with self.assertRaisesRegex(ex.SourceVersionChanged, "original source"):
            contract.save_contract(config, self.root, plan, "Diagnose", check_names=["check-1"])
        with self.assertRaisesRegex(ex.SourceVersionChanged, "original source"):
            contract.validate_revision(config, self.root, plan, self.revision())

    def test_a_contract_is_planned_in_the_directory_its_requirements_were_planned_in(self):
        config, plan = self.start()
        copy_of_it = self.base / "another-checkout"
        self.git("worktree", "add", "-q", "--detach", str(copy_of_it))  # the same commit and files elsewhere
        with self.assertRaisesRegex(ex.SourceVersionChanged, "original source"):
            contract.save_contract(config, copy_of_it, plan, "Diagnose", check_names=["check-1"])

    def test_ids_count_the_whole_manifest_also_before_a_retained_check(self):
        self.manifest["checks"].insert(0, {"name": "extra-first", "capabilities": ["extra"], "argv": PASS})
        config, plan = self.start(excluded=["extra"])  # check-1 extra-first (retired), check-2 core-contract
        self.assertEqual([item["id"] for item in contract.obligations(plan, plan)], ["check-2"])
        record, subset = contract.save_contract(config, self.root, plan, "Core", check_names=["check-2"])
        self.assertEqual((record["checks"], self.retained(subset)), (["check-2"], ["core-contract"]))
        with self.assertRaisesRegex(Refused, "Not a behavior check"):
            contract.save_contract(config, self.root, plan, "Retired", check_names=["check-1"])

    def test_a_request_keeps_the_revision_as_it_was_proposed(self):
        config, plan = self.start()
        revision = self.revision()
        request = contract.request_revision(config, self.root, plan, revision)
        revision["checks"][0]["argv"] = ["true"]
        self.assertEqual(request["revision"], self.revision())

    def test_a_record_lists_its_checks_in_their_order(self):
        for number in range(2, 11):
            self.manifest["checks"].append({**self.manifest["checks"][0], "name": "core-" + str(number)})
        config, plan = self.start()  # check-11 is export-check
        record, _ = contract.save_contract(config, self.root, plan, "Two", check_names=["check-10", "check-2"])
        self.assertEqual(record["checks"], ["check-2", "check-10"])


if __name__ == "__main__":
    unittest.main()
