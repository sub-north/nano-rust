# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capabilities their owner keeps as the original's code on the review's page (a selection's ``carried``).

Before: code was kept as the original's only by what its owner typed when the run started
(``carry=auto``, ``carry=<paths>``); the review's page listed what else could be kept, with the text
to type, and a review had to be started again for it. Now a selection may name capabilities to keep
(``carried``): the review service takes such a submission with the review made again on the manifest
that carries those capabilities' files (ExecutionController.keeping, capabilities.owner_keeps), so
the job is what a run started with those paths after ``carry=`` would be, and the review owns it.

The repository is test_scope_submit's: a core and an optional module. No job runs here.
"""
import json
import unittest

from nanolize import capabilities, modes, run_dashboard
from nanolize.execution import ExecutionController
from nanolize.execution_server import ReviewServer, owner_profiles
from test_scope_submit import KEPT, Fixture


class ManifestTests(Fixture):
    def test_every_file_of_a_kept_capability_is_carried_as_its_owner_s_choice_and_a_whole_one_is_declared(self):
        plan = self.controller().plan
        manifest = capabilities.owner_keeps(plan, ["extra"])
        self.assertEqual(manifest["carry"], ["extra.py"])
        self.assertEqual(manifest["carry_reasons"], {"extra.py": "owner_choice"})
        self.assertEqual(manifest["carried_capabilities"],
                         [{"capability": "extra", "reason": "owner_choice", "note": capabilities.OWNER_KEEPS_NOTE}])
        # The plan it was made of is what it was, and so is its manifest.
        self.assertNotIn("carry_reasons", plan["manifest"])
        self.assertEqual(plan["manifest"].get("carry") or [], [])
        # Planned like any manifest: the capability is kept whole, and tests are still designed for it.
        planned = capabilities.plan_capabilities(self.root, manifest, excluded=[])
        self.assertEqual(capabilities.wholly_carried(planned), {"extra"})
        self.assertEqual(capabilities.carried_undesigned(planned["manifest"]), set())

    def test_names_that_add_nothing_change_nothing_and_a_name_the_plan_has_not_is_refused(self):
        plan = self.controller().plan
        self.assertEqual(capabilities.owner_keeps(plan, []), plan["manifest"])
        again = capabilities.plan_capabilities(self.root, capabilities.owner_keeps(plan, ["extra"]), excluded=[])
        self.assertEqual(capabilities.owner_keeps(again, ["extra"]), again["manifest"])
        with self.assertRaisesRegex(ValueError, "Unknown capability: nowhere"):
            capabilities.owner_keeps(plan, ["nowhere"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            capabilities.owner_keeps(plan, ["extra", "extra"])

    def test_a_capability_listed_as_not_in_this_edition_that_its_owner_keeps_is_listed_no_more(self):
        self.manifest["dropped_capabilities"] = [{"capability": "extra", "reason": "needs_gpu"}]
        plan = self.controller().plan
        self.assertEqual([entry["capability"] for entry in plan["manifest"]["dropped_capabilities"]], ["extra"])
        manifest = capabilities.owner_keeps(plan, ["extra"])
        self.assertEqual(manifest["dropped_capabilities"], [])
        capabilities.plan_capabilities(self.root, manifest, excluded=[])  # (a path under carry is never dropped: accepted)

    def test_a_selection_names_them_as_a_list_of_distinct_ids_or_not_at_all(self):
        base = self.selection(self.controller())
        self.assertEqual(modes.validate_selection(dict(base)), "rewrite")
        self.assertEqual(modes.carried_names(base), [])
        self.assertEqual(modes.carried_names({**base, "carried": ["extra", "core"]}), ["core", "extra"])
        for wrong in ("extra", ["extra", "extra"], [""], [1], ["x"] * (modes.MAX_CARRIED_NAMES + 1)):
            with self.assertRaisesRegex(ValueError, "carried"):
                modes.validate_selection({**base, "carried": wrong})


class ReviewTests(Fixture):
    def test_the_review_made_again_is_the_review_started_with_those_paths_carried(self):
        base = self.controller()
        kept = base.keeping(["extra"])
        self.assertIsNot(kept, base)
        self.assertEqual(kept.kept, ("extra",))
        self.assertIs(base.keeping(["extra"]), kept)  # made once
        self.assertIs(base.keeping([]), base)
        self.assertIs(kept.keeping([]), kept)
        named = ExecutionController(self.root, {**self.manifest, "carry": ["extra.py"],
                                                "carry_reasons": {"extra.py": "owner_choice"},
                                                "carried_capabilities": [{"capability": "extra", "reason": "owner_choice",
                                                                          "note": capabilities.OWNER_KEEPS_NOTE}]},
                                    self.state / "jobs", runner_argv=self.argv, allow_execution=True, strategy="fixed")
        self.assertEqual(kept.plan["manifest_sha256"], named.plan["manifest_sha256"])
        self.assertEqual(kept._profile, named._profile)
        self.assertNotEqual(kept._profile, base._profile)
        # Its sizes leave the kept file out, as a carried file's are.
        self.assertLess(kept.plan["size_measurement"]["total_tokens"], base.plan["size_measurement"]["total_tokens"])

    def test_a_job_of_it_holds_the_manifest_that_carries_and_is_read_again_as_its_own(self):
        kept = self.controller().keeping(["extra"])
        job = kept.submit(self.selection(kept, excluded=()), "kept-request-0001")
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertEqual(saved["manifest"]["carry"], ["extra.py"])
        self.assertEqual(saved["owner_profile"], kept._profile)
        self.assertEqual(ExecutionController.from_saved(self.state / "jobs", job["job_id"])._profile, kept._profile)


class ServiceTests(Fixture):
    def review(self):
        self.served = self.controller()
        self.directory = self.base / "review"
        self.directory.mkdir()
        (self.directory / "owner.json").write_text(json.dumps({
            "owner_profile": self.served._profile, "execution_state_root": str(self.state / "jobs"), "root": str(self.root)}))
        return self.serve(ReviewServer(self.served, auth_token=self.secret, document=b"<html>Review</html>", submit=KEPT,
                                       directory=self.directory))

    def page(self, server, key, **beside):
        body = {**self.selection(self.served, excluded=()), "operation_contract_digest": self.served.operation_contract_digest,
                **beside}
        return self.post(server, "/api/jobs", body, Authorization="Bearer " + self.secret, **{"Idempotency-Key": key})

    def saved(self, job_id):
        return json.loads((self.state / "jobs" / "jobs" / job_id / "config.json").read_text())

    def test_a_submission_that_keeps_a_capability_starts_a_job_of_the_review_made_again_and_the_review_owns_it(self):
        server = self.review()
        status, job = self.page(server, "page-request-0001", carried=["extra"])
        self.assertEqual((status, job["status"]), (202, "queued"), job)
        saved = self.saved(job["job_id"])
        self.assertEqual(saved["manifest"]["carry"], ["extra.py"])
        self.assertEqual(saved["manifest"]["carried_capabilities"][0]["reason"], "owner_choice")
        # The selection the job keeps is one of its own manifest, with the fields a selection always had.
        self.assertEqual(set(saved["selection"]), {"schema_version", "manifest_sha256", "retain_percent", "locked", "excluded"})
        self.assertNotEqual(saved["selection"]["manifest_sha256"], self.served.plan["manifest_sha256"])
        # The review's record names the profile, so who reads it knows the job as the review's.
        record = json.loads((self.directory / "owner.json").read_text())
        self.assertEqual(record["owner_profile"], self.served._profile)
        self.assertEqual(record["kept_profiles"], [saved["owner_profile"]])
        self.assertEqual(owner_profiles(record), {self.served._profile, saved["owner_profile"]})
        self.assertEqual(owner_profiles({"owner_profile": "a"}), {"a"})
        # The service answers for the job, and takes its controls.
        connection_status = server.owning(job["job_id"]).status(job["job_id"])
        self.assertEqual(connection_status["job_id"], job["job_id"])
        status, cancelled = self.post(server, "/api/jobs/" + job["job_id"] + "/cancel",
                                      {"operation_contract_digest": self.served.operation_contract_digest},
                                      Authorization="Bearer " + self.secret)
        self.assertEqual(status, 202, cancelled)
        with self.assertRaises(KeyError):
            server.owning("0" * 32)

    def test_a_submission_that_keeps_nothing_is_the_review_s_own_as_it_always_was(self):
        server = self.review()
        for key, beside in (("page-request-0001", {}), ("page-request-0002", {"carried": []})):
            status, job = self.page(server, key, **beside)
            self.assertEqual((status, job["status"]), (202, "queued"), job)
            saved = self.saved(job["job_id"])
            self.assertEqual(saved["owner_profile"], self.served._profile)
            self.assertNotIn("carry", saved["manifest"])
        self.assertNotIn("kept_profiles", json.loads((self.directory / "owner.json").read_text()))

    def test_what_cannot_be_kept_is_refused_and_starts_nothing(self):
        server = self.review()
        for wrong in (["nowhere"], "extra", ["extra", "extra"]):
            status, answer = self.page(server, "page-request-0009", carried=wrong)
            self.assertEqual(status, 400, answer)
        self.assertEqual(self.jobs(), [])
        # A selection made over another manifest than the review's is refused, kept capabilities or not.
        status, answer = self.post(server, "/api/jobs", {**self.selection(self.served, excluded=()), "manifest_sha256": "0" * 64,
                                                         "operation_contract_digest": self.served.operation_contract_digest,
                                                         "carried": ["extra"]},
                                   Authorization="Bearer " + self.secret, **{"Idempotency-Key": "page-request-0010"})
        self.assertEqual((status, self.jobs()), (400, []), answer)


class PageTests(Fixture):
    def test_the_overview_s_plan_and_the_function_graph_say_which_capabilities_are_kept_and_why(self):
        kept = self.controller().keeping(["extra"])
        shape = run_dashboard._plan_shape(kept.plan)
        by_id = {item["id"]: item for item in shape["capabilities"]}
        self.assertEqual(by_id["extra"]["kept"], {"state": "whole", "reason": "owner_choice"})
        self.assertNotIn("kept", by_id["core"])
        self.assertNotIn("extra.py", json.dumps(shape))  # a code and a word: no path
        # A plan that carries nothing says nothing of it.
        self.assertFalse(any("kept" in item for item in run_dashboard._plan_shape(self.controller().plan)["capabilities"]))
        # A manifest as it is submitted names paths: what it declares kept is whole by that declaration.
        declared = run_dashboard._kept_shape({"capabilities": [{"id": "core"}, {"id": "extra"}], "manifest": kept.plan["manifest"]})
        self.assertEqual(declared, {"extra": {"state": "whole", "reason": "owner_choice"}})
        # A capability that shares a kept file is kept in part.
        both = dict(kept.plan)
        both["capabilities"] = [{**node, "files": ["core.py", "extra.py"]} if node["id"] == "core" else node
                                for node in both["capabilities"]]
        self.assertEqual(run_dashboard._kept_shape(both)["core"], {"state": "part", "reason": "owner_choice"})


if __name__ == "__main__":
    unittest.main()
