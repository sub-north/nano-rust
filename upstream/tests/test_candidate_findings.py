# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A candidate is held to what its original could not read or parse only where it changed it.

An original with a Python file that does not parse in a capability its selection leaves out, or with a link
that leads nowhere among its documents, is planned and frozen: its selection does not use the file
(capabilities.selection_uses). Every reader of a candidate then judged the candidate's own snapshot by
``complete`` alone, so the untouched tree of such an original was never verified, its installation never
passed, no saved comparison could be bound to it and a repair by hand could not copy it. They now ask
capabilities.candidate_uses: such a finding is the original's own where the plan recorded the file's
fingerprint and the candidate's is the same one, and it stops a reader everywhere else: without a plan, for
a file the candidate changed or added, for a link of which no fingerprint is recorded."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from nanolize import capabilities, cli, execution, mcp_server, repository, rewrite, standalone_repair, workflow
from nanolize import capability_verification as scoped
from nanolize import verification as legacy
from nanolize.doctor import task_doctor
from nanolize.verification_bundle import export_verification_bundle, verify_verification_bundle

IDENT = ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "-c", "commit.gpgsign=false"]
SMOKE = [{"name": "smoke", "argv": ["{python}", "-c", "print('installed')"]}]


def git(root, *arguments):
    return subprocess.run(["git", *IDENT, *arguments], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


def project(root, files, links=()):
    """A committed repository at ``root`` with ``files`` (path: text) and ``links`` (path: link text)."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    for name, text in dict(links).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(text, root / name)
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "--all")
    git(root, "commit", "-qm", "The original")
    return root


def turned_out(tree):
    (tree / "docs" / "ref.md").unlink()
    os.symlink("../../../../../../etc/nonexistent_secret", tree / "docs" / "ref.md")


def turned_elsewhere(tree):
    (tree / "docs" / "ref.md").unlink()
    os.symlink("../ANOTHER_MISSING.md", tree / "docs" / "ref.md")


def other_syntax(tree):
    (tree / "retired.py").write_text("TOTALLY DIFFERENT BROKEN SYNTAX @@@ (\n")


def new_unparsable_file(tree):
    (tree / "extra.py").write_text("def nope(\n")


def new_dangling_link(tree):
    os.symlink("../NOWHERE.md", tree / "docs" / "new.md")


def retired_removed(tree):  # what a candidate does with a capability that is left out: the file is gone, committed
    git(tree, "rm", "-q", "retired.py")
    git(tree, "commit", "-qm", "A candidate without the capability that is left out")


class Original(unittest.TestCase):
    """One original, frozen once for the class: ``core.py`` is kept, ``retired.py`` does not parse and
    belongs to a capability the selection leaves out, ``docs/ref.md`` is a committed link to a document
    that is not there. Each candidate is a worktree of its commit."""

    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.base = Path(temporary.name).resolve()
        (cls.base / "original").mkdir()
        cls.root = project(cls.base / "original", {"core.py": "def val():\n    return 10\n",
                                                   "retired.py": "def broken(\n"},
                           {"docs/ref.md": "../MISSING_DOC.md"})
        manifest = {"schema_version": 1, "name": "A toy", "goal": "Keep the core",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
                                     {"id": "retired", "label": "Retired", "paths": ["retired.py"]}],
                    "checks": [{"name": "core", "argv": [sys.executable, "-c", "import core; print(core.val())"],
                                "compare": "output", "capabilities": ["core"]}]}
        cls.manifest = manifest
        cls.plan = capabilities.plan_capabilities(cls.root, manifest, 80, excluded=["retired"])
        cls.baseline = scoped.capture_capability_baseline(cls.root, cls.plan, allow_execution=True,
                                                          check_validation=False)

    def candidate(self, name, change=None):
        tree = self.base / name
        git(self.root, "worktree", "add", "--quiet", "-b", name, str(tree), "HEAD")
        if change is not None:
            change(tree)
        return tree

    def verified(self, tree, baseline=None):
        return scoped.verify_capability_scope(tree, baseline or self.baseline["baseline_path"], allow_execution=True)

    def said(self, result):
        return (result["status"], result["actual_size"]["complete"],
                "incomplete_snapshot" in {issue["code"] for issue in result["issues"]})

    def earlier_baseline(self):
        """The class's baseline as a version wrote it that recorded no fingerprint on a finding: the
        original's snapshot and the plan without them, both sealed again. Returns the wrapper's path."""
        wrapper = json.loads(Path(self.baseline["baseline_path"]).read_text())
        original = json.loads(Path(self.baseline["original_baseline_path"]).read_text())
        for finding in (*original["snapshot"]["findings"], *wrapper["plan"]["findings"]):
            finding.pop("sha256", None)
        directory = self.base / ("earlier-" + self._testMethodName)
        directory.mkdir()
        wrapper["plan_sha256"] = original["capability_plan_sha256"] = scoped.digest(wrapper["plan"])
        original.pop("integrity")
        original = legacy.seal(original)
        (directory / "original.json").write_text(json.dumps(original))
        wrapper["original_baseline"].update(path=str(directory / "original.json"),
                                            sha256=original["integrity"]["digest"])
        wrapper.pop("integrity")
        (directory / "wrapper.json").write_text(json.dumps(legacy.seal(wrapper)))
        return directory / "wrapper.json"


class ComparisonTests(Original):
    def test_the_plan_and_the_baseline_record_what_was_read_of_each_unused_file(self):
        self.assertTrue(self.plan["complete"])  # the selection uses neither file
        frozen = {finding["path"]: finding for finding in self.plan["findings"]}
        snapshot = json.loads(Path(self.baseline["original_baseline_path"]).read_text())["snapshot"]
        self.assertEqual(frozen["retired.py"]["sha256"], snapshot["files"]["retired.py"]["sha256"])
        self.assertEqual(frozen["docs/ref.md"]["sha256"], repository.fingerprint(b"", "../MISSING_DOC.md"))
        self.assertEqual({finding["path"]: finding["sha256"] for finding in snapshot["findings"]
                          if finding["blocking"]}, {name: finding["sha256"] for name, finding in frozen.items()})

    def test_the_untouched_tree_and_one_without_the_unused_file_are_compared_whole(self):
        for name, change in (("untouched", None), ("retired-removed", retired_removed)):
            with self.subTest(name):
                result = self.verified(self.candidate(name, change))
                self.assertEqual(self.said(result), ("checks_passed", True, False), result["issues"])
                self.assertNotEqual(result["budget_status"], "unverified")

    def test_a_finding_the_candidate_changed_or_made_stops_its_comparison(self):
        # The control first: what stops the others is their change, not the original's two files.
        self.assertEqual(self.said(self.verified(self.candidate("control"))), ("checks_passed", True, False))
        for change in (turned_out, turned_elsewhere, other_syntax, new_unparsable_file, new_dangling_link):
            with self.subTest(change.__name__):
                result = self.verified(self.candidate("changed-" + change.__name__.replace("_", "-"), change))
                self.assertEqual(self.said(result), ("unverified", False, True))
                self.assertEqual(result["budget_status"], "unverified")

    def test_a_baseline_that_recorded_no_fingerprint_is_read_and_holds_every_finding_against_a_candidate(self):
        tree = self.candidate("against-both")
        self.assertEqual(self.said(self.verified(tree)), ("checks_passed", True, False))
        earlier = self.earlier_baseline()
        wrapper, _, original = scoped.load_frozen_baseline(earlier)  # read as it was written: nothing is refused
        self.assertFalse([finding for finding in (*wrapper["plan"]["findings"], *original["snapshot"]["findings"])
                          if "sha256" in finding])
        # Nothing to hold the candidate's findings to: they stop the comparison, as they did when it was written.
        self.assertEqual(self.said(self.verified(tree, earlier)), ("unverified", False, True))

    def test_an_original_link_that_leads_out_of_the_repository_has_no_fingerprint_and_is_never_set_aside(self):
        # What such a link reaches differs from machine to machine: no fingerprint is taken of it (the finding
        # says so: None), so no candidate's finding is ever taken for the original's, and a tree that holds the
        # link is incomplete for it. The link inside the tree beside it has one.
        root = project(self.base / "leading-out", {"core.py": "VALUE = 1\n"},
                       {"docs/out.md": "../../elsewhere/NOTES.md", "docs/absolute.md": "/nonexistent/NOTES.md",
                        "docs/in.md": "../MISSING.md"})
        findings = {finding["path"]: finding for finding in repository.collect_snapshot(root)["findings"]}
        self.assertEqual({name: finding["sha256"] for name, finding in findings.items()},
                         {"docs/out.md": None, "docs/absolute.md": None,
                          "docs/in.md": repository.fingerprint(b"", "../MISSING.md")})
        manifest = {"schema_version": 1, "name": "A toy", "goal": "Keep the core", "checks": [],
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}]}
        stops = capabilities.candidate_uses(capabilities.plan_capabilities(root, manifest, 100))
        self.assertEqual({name: stops(finding) for name, finding in findings.items()},
                         {"docs/out.md": True, "docs/absolute.md": True, "docs/in.md": False})

    def test_a_bundle_carries_the_fingerprints_and_compares_the_untouched_tree_whole(self):
        exported = export_verification_bundle(self.root, self.baseline["baseline_path"], self.base / "bundle.json")
        tree = self.base / "copied"
        shutil.copytree(self.root, tree, symlinks=True,
                        ignore=shutil.ignore_patterns(".nanolize", ".git", "__pycache__"))

        def compared():
            result = verify_verification_bundle(tree, exported["bundle_path"], exported["bundle_sha256"],
                                                allow_execution=True)
            return self.said(result)
        self.assertEqual(compared(), ("checks_passed", True, False))
        turned_elsewhere(tree)
        self.assertEqual(compared(), ("unverified", False, True))


class OtherReaderTests(Original):
    """Who else judges a candidate's snapshot: an installation, the binding of saved evidence, a repair by
    hand, and the doctor, which reads the original before any selection is known."""

    def test_an_installation_passes_with_the_plan_and_fails_where_the_candidate_changed_an_unused_file(self):
        tree = self.candidate("installed")
        report = workflow.check_installation(tree, SMOKE, allow_execution=True, plan=self.plan)
        self.assertEqual((report["status"], report["complete"], [row["status"] for row in report["results"]]),
                         ("passed", True, ["passed"]))
        self.assertNotIn("inventory_incomplete", report)
        # The link is no source, test or dependency file: no hash of the identity holds it, so only the
        # fingerprint the plan recorded tells the candidate's link from the original's.
        turned_elsewhere(tree)
        report = workflow.check_installation(tree, SMOKE, allow_execution=True, plan=self.plan)
        self.assertEqual((report["status"], report["complete"], [row["status"] for row in report["results"]]),
                         ("failed", False, ["passed"]))
        # Steps that all passed do not fail without a word: the record names the file and says why.
        self.assertEqual(report["inventory_incomplete"], {
            "findings": [{"code": "broken_link", "path": "docs/ref.md", "why": "changed",
                          "message": "Cannot resolve docs/ref.md: FileNotFoundError"}],
            "total": 1,
            "reasons": {"changed": "The file is not as the plan recorded it of the original: the candidate changed it."}})
        # What a caller of the tool or the command gives as the plan and is none (its manifest) is refused.
        self.assertIs(workflow.capability_plan(self.plan), self.plan)
        with self.assertRaisesRegex(ValueError, r"plan must be a capability plan \(plan_capabilities\)"):
            workflow.capability_plan(self.plan["manifest"])

    def test_a_saved_comparison_is_bound_to_the_tree_it_was_made_of_and_not_to_one_with_another_link(self):
        tree = self.candidate("bound")
        report = self.verified(tree)
        self.assertTrue(workflow.bound_identity(tree, report)["complete"])
        turned_elsewhere(tree)
        with self.assertRaisesRegex(ValueError, "incomplete current source inventory"):
            workflow.bound_identity(tree, report)

    def test_a_plan_that_recorded_no_fingerprint_binds_nothing_to_such_a_tree(self):
        tree = self.candidate("earlier-plan")
        self.assertTrue(workflow._identity(tree, self.plan)["complete"])
        earlier = json.loads(json.dumps(self.plan))
        for finding in earlier["findings"]:
            del finding["sha256"]
        self.assertFalse(workflow._identity(tree, earlier)["complete"])

    def test_without_a_plan_nothing_is_set_aside_and_a_link_the_candidate_commits_stops_with_the_plan_too(self):
        # Without a plan there is nothing to hold a finding to: every file that could not be read or parsed
        # makes the inventory incomplete, as it always did, a committed link to a missing document among them.
        self.assertEqual([workflow._identity(self.root, plan)["complete"] for plan in (None, self.plan)], [False, True])
        (self.base / "document").mkdir()
        alone = project(self.base / "document", {"core.py": "VALUE = 1\n"}, {"docs/ref.md": "../MISSING_DOC.md"})
        self.assertFalse(workflow._identity(alone)["complete"])

        def own_link(tree):  # without the file that does not parse, and with a link of its own, committed
            git(tree, "rm", "-q", "retired.py")
            new_dangling_link(tree)
            git(tree, "add", "--all")
            git(tree, "commit", "-qm", "A candidate with a link of its own to a document that is not there")
        tree, stopped = self.candidate("own-link", own_link), []
        self.assertEqual([workflow._identity(tree)["complete"], workflow._identity(tree, self.plan, stopped)["complete"]],
                         [False, False])
        self.assertEqual([(item["path"], item["why"]) for item in stopped], [("docs/new.md", "added")])

    def test_what_makes_an_inventory_incomplete_is_named_with_why(self):
        def why(tree, plan):
            stopped = []
            workflow._identity(tree, plan, stopped)
            return {item["path"]: item["why"] for item in stopped}

        tree = self.candidate("named")
        self.assertEqual(why(tree, self.plan), {})
        self.assertEqual(why(tree, None), {"docs/ref.md": "no_plan", "retired.py": "no_plan"})
        earlier = json.loads(json.dumps(self.plan))
        for finding in earlier["findings"]:
            del finding["sha256"]
        self.assertEqual(why(tree, earlier), {"docs/ref.md": "earlier_plan", "retired.py": "earlier_plan"})
        # A plan saved before plans kept findings at all names what its snapshot was incomplete for in its
        # warnings alone: an earlier plan too, and nothing the candidate made.
        # (Such a plan's frozen measurement holds the snapshot's warnings, as measurements did then.)
        unnamed = {key: value for key, value in self.plan.items() if key != "findings"}
        unnamed["size_measurement"] = {**unnamed["size_measurement"], "warnings": list(unnamed["warnings"])}
        self.assertEqual(why(tree, unnamed), {"docs/ref.md": "earlier_plan", "retired.py": "earlier_plan"})
        # A plan of this version of a complete snapshot has no findings either, and may have a warning of its
        # measurement (a file it could not measure): a finding it does not hold is one the candidate made.
        (self.base / "measured").mkdir()
        (self.base / "measured" / "setup.cfg").write_bytes(b"[metadata]\nname = caf\xe9\n")
        measured = project(self.base / "measured", {"core.py": "VALUE = 1\n"})
        simple = {"schema_version": 1, "name": "A toy", "goal": "Keep the core", "checks": [],
                  "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}]}
        complete = capabilities.plan_capabilities(measured, simple, 100)
        self.assertEqual(("findings" in complete, complete["warnings"]),
                         (False, ["Token measurement unavailable for setup.cfg: UnicodeDecodeError"]))
        (measured / "docs").mkdir()
        new_dangling_link(measured)
        self.assertEqual(why(measured, complete), {"docs/new.md": "added"})
        # The same tree under a selection that keeps the capability of the file that does not parse.
        kept = capabilities.plan_capabilities(self.root, self.manifest, 80, excluded=[])
        self.assertEqual(why(tree, kept), {"retired.py": "used"})
        turned_out(tree)
        other_syntax(tree)
        new_unparsable_file(tree)
        self.assertEqual(why(tree, self.plan), {"docs/ref.md": "changed", "extra.py": "added", "retired.py": "changed"})
        # An original's link that leads out of the repository: no fingerprint is recorded, in the plan or in
        # the tree, so the untouched tree is incomplete for it, and the record says that it always will be.
        (self.base / "leads-out").mkdir()
        out = project(self.base / "leads-out", {"core.py": "VALUE = 1\n"}, {"docs/out.md": "../../elsewhere/NOTES.md"})
        planned = capabilities.plan_capabilities(out, simple, 100)
        self.assertEqual(why(out, planned), {"docs/out.md": "link_text"})
        self.assertIn("Removing the link from the candidate's commit clears it there; a job's candidates hold no "
                      "link their selection does not use, except one at a name the verifier keeps in every candidate",
                      workflow.INCOMPLETE["link_text"])
        # The candidate turns that link to a place inside the tree: the plan is this version's and says that no
        # fingerprint is taken of the original's link, so the candidate changed it. No plan made again helps.
        (out / "docs" / "out.md").unlink()
        os.symlink("../MISSING.md", out / "docs" / "out.md")
        self.assertEqual(why(out, planned), {"docs/out.md": "changed"})
        # A finding that stops every reader does so with a plan and without one.
        (self.base / "beside.md").write_text("no file of the repository\n")
        (self.base / "reaches-out").mkdir()
        beside = project(self.base / "reaches-out", {"core.py": "VALUE = 1\n"}, {"docs/beside.md": "../../beside.md"})
        self.assertEqual([why(beside, plan) for plan in (None, capabilities.plan_capabilities(beside, simple, 100))],
                         [{"docs/beside.md": "every_reader"}] * 2)
        self.assertEqual(set(workflow.INCOMPLETE), {"no_plan", "every_reader", "added", "changed", "used", "link_text",
                                                    "earlier_plan"})
        self.assertIn("Make the plan again.", workflow.INCOMPLETE["earlier_plan"])
        self.assertIn("a Python file that may be production source and does not parse, a link that leads nowhere",
                      workflow.INCOMPLETE["no_plan"])

    def test_a_plan_without_its_capabilities_is_refused_as_no_plan_where_a_finding_makes_the_code_read_them(self):
        # A plan without its capabilities breaks where its selection is asked about a file it keeps, which is
        # after the question is made: that is the plan's refusal too, and no KeyError of the reading.
        tree = self.candidate("no-plan")
        kept = capabilities.plan_capabilities(self.root, self.manifest, 80, excluded=[])
        broken = {key: value for key, value in kept.items() if key != "capabilities"}
        with self.assertRaisesRegex(ValueError, r"plan must be a capability plan \(plan_capabilities\)"):
            workflow._identity(tree, broken)

    def test_a_candidate_made_as_a_job_makes_it_holds_no_link_its_selection_does_not_use_and_is_compared_whole(self):
        # A job's candidate holds the files of its selection and the verifier's (rewrite.integrate), and its
        # commit drops the rest (execution._commit): a link that leads nowhere among the documents, also one of
        # which no fingerprint is taken, is in no such candidate. Only a tree that still holds it is incomplete.
        (self.base / "job-original").mkdir()
        root = project(self.base / "job-original", {"core.py": "def val():\n    return 10\n", "README.md": "# A toy\n"},
                       {"docs/out.md": "/nonexistent/NOTES.md"})
        manifest = {"schema_version": 1, "name": "A toy", "goal": "Keep the core",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": "core", "argv": [sys.executable, "-c", "import core; print(core.val())"],
                                "compare": "output", "capabilities": ["core"]}]}
        plan = capabilities.plan_capabilities(root, manifest, 100)
        baseline = scoped.capture_capability_baseline(root, plan, allow_execution=True, check_validation=False)
        frozen = {"original_baseline_path": baseline["original_baseline_path"]}
        kept, made = self.base / "job-kept", self.base / "job-made"
        for tree in (kept, made):
            git(root, "worktree", "add", "--quiet", "-b", tree.name, str(tree), "HEAD")
        authoring = self.base / "job-authoring"
        authoring.mkdir()
        (authoring / "core.py").write_text("def val():\n    return 10\n")
        rewrite.integrate(authoring, made, rewrite.protected_files(made, frozen, plan["inventory"]), baseline=frozen)
        execution._commit(made)
        self.assertEqual((os.path.lexists(made / "docs" / "out.md"), os.path.lexists(kept / "docs" / "out.md")),
                         (False, True))
        self.assertEqual([self.said(scoped.verify_capability_scope(tree, baseline["baseline_path"], allow_execution=True))
                          for tree in (made, kept)], [("checks_passed", True, False), ("unverified", False, True)])

    def test_a_candidate_made_as_a_job_makes_it_holds_a_link_at_a_name_the_verifier_keeps(self):
        # The exception to the test above: a dedicated pytest file is the verifier's in every candidate, a link
        # included. Without a fingerprint the candidate is incomplete for it (the doctor blocks for such an
        # original); with one the candidate holds the original's link unchanged and is compared whole.
        manifest = {"schema_version": 1, "name": "A toy", "goal": "Keep the core",
                    "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                    "checks": [{"name": "core", "argv": [sys.executable, "-c", "import core; print(core.val())"],
                                "compare": "output", "capabilities": ["core"]}]}
        said = {}
        for name, text in (("without", "/nonexistent/pytest.ini"), ("with", "../missing.ini")):
            (self.base / ("kept-original-" + name)).mkdir()
            root = project(self.base / ("kept-original-" + name), {"core.py": "def val():\n    return 10\n"},
                           {"sub/.pytest.ini": text})
            plan = capabilities.plan_capabilities(root, manifest, 100)
            baseline = scoped.capture_capability_baseline(root, plan, allow_execution=True, check_validation=False)
            frozen = {"original_baseline_path": baseline["original_baseline_path"]}
            made = self.base / ("kept-made-" + name)
            git(root, "worktree", "add", "--quiet", "-b", made.name, str(made), "HEAD")
            authoring = self.base / ("kept-authoring-" + name)
            authoring.mkdir()
            (authoring / "core.py").write_text("def val():\n    return 10\n")
            rewrite.integrate(authoring, made, rewrite.protected_files(made, frozen, plan["inventory"]), baseline=frozen)
            execution._commit(made)
            stopped = []
            workflow._identity(made, plan, stopped)
            said[name] = (os.readlink(made / "sub" / ".pytest.ini") == text, [item["why"] for item in stopped],
                          self.said(scoped.verify_capability_scope(made, baseline["baseline_path"], allow_execution=True)))
        self.assertEqual(said, {"without": (True, ["link_text"], ("unverified", False, True)),
                                "with": (True, [], ("checks_passed", True, False))})
        self.assertIn("With the plan of the candidate's original (plan or plan_path of the tool, --plan of the command)",
                      workflow.INCOMPLETE["no_plan"])

    def test_a_repair_by_hand_copies_the_candidate_with_the_originals_link(self):
        tree = self.candidate("to-repair")
        clone = self.base / "clone"
        standalone_repair._clone_candidate(tree, clone, "nanolize-repair/toy", plan=self.plan)
        self.assertEqual(os.readlink(clone / "docs" / "ref.md"), "../MISSING_DOC.md")
        self.assertEqual((clone / "retired.py").read_text(), "def broken(\n")
        self.assertEqual(workflow._identity(clone, self.plan),
                         {**workflow._identity(tree, self.plan), "complete": True})
        # A candidate with a finding of its own is no complete candidate to copy, with the plan or without.
        turned_elsewhere(tree)
        for plan in (self.plan, None):
            with self.subTest(plan=plan is not None), self.assertRaisesRegex(ValueError, "complete Git candidate"):
                standalone_repair._clone_candidate(tree, self.base / "refused", "nanolize-repair/refused", plan=plan)

    @mock.patch.dict(os.environ, {"NANOLIZE_CHECK_EXECUTOR": "local"})  # checks are kept here: no scheduler is asked
    def test_the_inventory_is_blocked_for_what_stops_every_reader_and_for_what_the_selection_uses(self):
        def inventory(root, manifest=None):
            result = task_doctor(root, manifest=manifest, runner_argv=[sys.executable])
            self.assertEqual(result["executed_commands"], [])
            return next(item for item in result["items"] if item["id"] == "source_inventory")

        self.assertEqual(inventory(self.root), {
            "id": "source_inventory", "status": "ready",
            "detail": "Static source inventory is complete but for what stops only a selection whose run uses the "
                      "file (a Python file that does not parse, a link that leads nowhere): docs/ref.md, retired.py. "
                      "With a manifest it is judged for the selection a review opens with."})
        (self.base / "outside.md").write_text("no file of the repository\n")
        (self.base / "external").mkdir()
        root = project(self.base / "external", {"core.py": "VALUE = 1\n"}, {"docs/out.md": "../../outside.md"})
        self.assertEqual(inventory(root), {
            "id": "source_inventory", "status": "blocked",
            "detail": "Review inventory warnings before freezing: Skipped external symbolic link: docs/out.md"})
        # A link that leads nowhere, one of which a fingerprint is taken and one of which none is (an absolute
        # text), in the item's three cases: no manifest, a manifest whose selection does not use the link, one
        # whose check names it. Neither link blocks where no selection uses it: a job's candidates do not hold
        # it. Of the one without a fingerprint the ready item adds what is true: a candidate that still holds
        # it cannot be compared by hand.
        by_hand = (" A candidate that still holds docs/out.md as it is cannot be compared by hand (no fingerprint is "
                   "taken of a link whose text is absolute, leads out of the repository or passes another link); a "
                   "job's candidates hold no link their selection does not use, except one at a name the verifier "
                   "keeps in every candidate, for which this item is blocked.")
        for name, link, text, added in (("with", "docs/in.md", "../MISSING.md", ""),
                                        ("without", "docs/out.md", "/nonexistent/NOTES.md", by_hand)):
            with self.subTest(fingerprint=name):
                (self.base / ("doctor-" + name)).mkdir()
                root = project(self.base / ("doctor-" + name), {"core.py": "VALUE = 1\n"}, {link: text})
                unused = {"schema_version": 1, "name": "A toy", "goal": "Keep the core", "checks": [],
                          "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}]}
                using = {**unused, "checks": [{"name": "reads", "argv": [sys.executable, "-c", "pass", link],
                                               "capabilities": ["core"]}]}
                self.assertEqual(inventory(root), {
                    "id": "source_inventory", "status": "ready",
                    "detail": "Static source inventory is complete but for what stops only a selection whose run uses "
                              "the file (a Python file that does not parse, a link that leads nowhere): " + link
                              + ". With a manifest it is judged for the selection a review opens with." + added})
                self.assertEqual(inventory(root, unused), {
                    "id": "source_inventory", "status": "ready",
                    "detail": "Static source inventory is complete for the default selection. Not read or not parsed "
                              "when the original was read, and no reason against this selection, which does not use "
                              "it: " + link + "." + added})
                self.assertEqual(inventory(root, using), {
                    "id": "source_inventory", "status": "blocked",
                    "detail": "Review inventory warnings before freezing: Cannot resolve " + link + ": FileNotFoundError"})
        # The exception: a link without a fingerprint at a name the verifier keeps in every candidate (a
        # dedicated pytest file, an ignore file). A job's candidate holds it as the original does and cannot be
        # compared, so the inventory is blocked for it, whatever is selected; its twin with a fingerprint is not.
        unused = {"schema_version": 1, "name": "A toy", "goal": "Keep the core", "checks": [],
                  "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}]}
        for name, link, text in (("ini", "sub/.pytest.ini", "/nonexistent/pytest.ini"),
                                 ("ignore", "sub/.gitignore", "/nonexistent/ignore"),
                                 ("toml", "conf/pytest.toml", "/nonexistent/pytest.toml")):
            (self.base / ("kept-" + name)).mkdir()
            root = project(self.base / ("kept-" + name), {"core.py": "VALUE = 1\n"}, {link: text})
            for manifest in (None, unused):
                with self.subTest(link=link, manifest=manifest is not None):
                    self.assertEqual(inventory(root, manifest), {
                        "id": "source_inventory", "status": "blocked",
                        "detail": "Review inventory warnings before freezing: A job's candidates hold " + link
                                  + " as the original does (the verifier keeps a file of that name in every "
                                    "candidate), and no fingerprint is taken of a link whose text is absolute, leads "
                                    "out of the repository or passes another link: such a candidate cannot be "
                                    "compared. Remove the link from the original, or give it a relative text that "
                                    "stays inside the repository and passes no other link"})
        (self.base / "kept-twin").mkdir()
        twin = project(self.base / "kept-twin", {"core.py": "VALUE = 1\n"}, {"sub/.pytest.ini": "../missing.ini"})
        self.assertEqual([inventory(twin, manifest)["status"] for manifest in (None, unused)], ["ready", "ready"])
        # With a manifest whose selection does not use them, the files that have a fingerprint block nothing.
        self.assertEqual(inventory(self.root, self.manifest), {
            "id": "source_inventory", "status": "ready",
            "detail": "Static source inventory is complete for the default selection. Not read or not parsed when the "
                      "original was read, and no reason against this selection, which does not use them: docs/ref.md, "
                      "retired.py."})


class PlanIsGivenTests(unittest.TestCase):
    """The four callers that give an installation check its plan: the tool, the command, a job, and (in
    tests/test_check_executor.py, on that module's fixture) a trial. Each fails where the plan is no longer passed."""

    PLAN = {"operation": "capability_plan", "manifest": {"name": "A toy"}, "findings": []}

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        (self.base / "plan.json").write_text(json.dumps(self.PLAN))
        (self.base / "manifest.json").write_text(json.dumps(self.PLAN["manifest"]))
        (self.base / "checks.json").write_text(json.dumps(SMOKE))
        self.asked = []

    def checked(self, path, checks, **more):
        self.asked.append(more.get("plan"))
        return {"schema_version": 1, "operation": "installation_check", "status": "passed", "results": []}

    def test_the_tool_gives_the_plan_it_is_given_as_an_object_or_as_a_file(self):
        with mock.patch.object(workflow, "check_installation", self.checked):
            for given in ({"plan": self.PLAN}, {"plan_path": str(self.base / "plan.json")}, {}):
                mcp_server.check_installation(str(self.base), SMOKE, allow_execution=True, **given)
            self.assertEqual(self.asked, [self.PLAN, self.PLAN, None])
            # What is given as the plan and is none is refused, and nothing is checked.
            for given in ({"plan": self.PLAN["manifest"]}, {"plan_path": str(self.base / "manifest.json")}):
                with self.assertRaisesRegex(Exception, r"plan must be a capability plan \(plan_capabilities\)"):
                    mcp_server.check_installation(str(self.base), SMOKE, allow_execution=True, **given)
            self.assertEqual(len(self.asked), 3)

    def test_the_command_gives_the_plan_it_is_given(self):
        import contextlib
        import io

        def run(*more):
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                status = cli.main(["install-check", str(self.base), "--checks", str(self.base / "checks.json"),
                                   "--allow-execution", "--json", *more])
            return status, printed.getvalue()

        with mock.patch.object(workflow, "check_installation", self.checked):
            self.assertEqual(run("--plan", str(self.base / "plan.json"))[0], 0)
            self.assertEqual(run()[0], 0)
            self.assertEqual(self.asked, [self.PLAN, None])
            status, printed = run("--plan", str(self.base / "manifest.json"))
            self.assertEqual((status == 0, "plan must be a capability plan (plan_capabilities)" in printed), (False, True))
            self.assertEqual(len(self.asked), 2)

    def test_a_job_gives_the_plan_of_its_record_and_none_where_that_cannot_be_read(self):
        job = self.base / "job"
        job.mkdir()
        with mock.patch.object(execution, "_installation_binding", return_value={}), \
                mock.patch.object(execution.workflow, "check_installation", return_value={"status": "passed"}) as checked, \
                mock.patch.object(execution, "_event"):
            (job / "plan.json").write_text(json.dumps(self.PLAN))
            execution._installation_phase({"job_dir": str(job), "installation_checks": SMOKE}, 1)
            self.assertEqual((checked.call_args.kwargs["plan"], checked.call_args.kwargs["manifest"]),
                             (self.PLAN, self.PLAN["manifest"]))
            # A job whose plan cannot be read gives none: its installation is then checked as without a plan,
            # where every file that could not be read or parsed makes the inventory incomplete, as it always did.
            (job / "plan.json").write_text("{no plan")
            execution._installation_phase({"job_dir": str(job), "installation_checks": SMOKE}, 2)
            self.assertEqual((checked.call_args.kwargs["plan"], checked.call_args.kwargs["manifest"]), (None, None))


if __name__ == "__main__":
    unittest.main()
