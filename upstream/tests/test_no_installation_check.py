# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A project whose installation check nothing proposes, and a review that has none.

Before: for a workspace root (a package.json without a name and version) the test environment
proposal held one sentence, "no installation check is proposed". A host read that as leave to
submit without one, and the job of a real project ended `completed_with_gaps` with the gap
`installation_not_passed` (`not_configured`) for an edition whose own build did not parse, which
nobody had been told before the Submit: neither the review's receipt nor the job said what the
missing list would cost.

Now the proposal says what a host's own list begins with and what it adds, and still proposes no
list that could be passed on as it is; a review without an installation check says in its
receipt what a job of it can end as (`submit_warnings`). A review with installation checks has
no such field, and a package that is packed is proposed what it always was.

No job runs here: the launch of a worker is stood in for, and nothing leaves loopback.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nanolize import execution, execution_server, node_environment as ne
from nanolize.execution_server import execution_review_status, start_execution_review, stop_execution_review

ROOT = Path(__file__).resolve().parents[1]
ENDS = "can end at best completed_with_gaps, with the gap installation_not_passed (not_configured)"
INSTALLED = [{"name": "import", "argv": ["{python}", "-I", "-c", "import core"]}]
YARN = ["{npm}", "exec", "--yes", "--package=yarn@1.22.22", "--", "yarn", "install", "--frozen-lockfile", "--ignore-scripts",
        "--non-interactive", "--cwd", "{repo}", "--cache-folder", "{environment}/.yarn-cache"]


class UnnamedRootTests(unittest.TestCase):
    """What is proposed for a root that no archive is named after."""

    def tree(self, files):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-unnamed-root-")))
        for name, content in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(content if isinstance(content, str) else json.dumps(content))
        return root

    WORKSPACE = {
        "package.json": {"private": True, "workspaces": ["packages/*"], "packageManager": "yarn@1.22.22",
                         "scripts": {"build": "node ./scripts/build-all.js", "test": "jest"}},
        "yarn.lock": "# yarn lockfile v1\n",
        "packages/core/package.json": {"name": "core", "version": "19.3.0", "main": "index.js"},
        "packages/core/index.js": "module.exports = 1\n",
        "packages/shared/package.json": {"name": "shared", "version": "0.0.0", "private": True},
        "packages/odd/package.json": {"name": "Not A Name", "version": "next"},
    }

    def test_a_workspace_root_gets_the_step_that_is_sure_and_no_list_to_pass_on(self):
        proposed = ne.installation_steps(self.tree(self.WORKSPACE))
        # Nothing that can be passed on as it is: a list that only installs dependencies would pass for an
        # edition that does not build or load.
        self.assertEqual(proposed["checks"], [])
        [first] = proposed["first_steps"]
        self.assertEqual((first["name"], first["argv"]), ("install-dependencies", YARN))
        execution._installation_checks(proposed["first_steps"])  # the form a job takes
        self.assertEqual(proposed["workspace_count"], 3)
        self.assertEqual(proposed["workspaces"], [
            {"directory": "packages/core", "name": "core", "version": "19.3.0", "private": False, "packs": True},
            # A name or a version that is not well formed is not repeated, and no archive is named after it.
            {"directory": "packages/odd", "name": None, "version": None, "private": False, "packs": False},
            {"directory": "packages/shared", "name": "shared", "version": "0.0.0", "private": True, "packs": True}])
        why, sure, add, tried = proposed["notes"]
        self.assertTrue(why.startswith(ne.NO_ARCHIVE + " (checks is empty). This is the root of 3 workspaces and no "
                                       "package itself"), why)
        self.assertIn("That is no reason to submit without an installation check: a job without one ends "
                      "completed_with_gaps at best, with the gap installation_not_passed (not_configured), whatever its "
                      "checks say.", why)
        self.assertIn("It proves nothing of an edition by itself: never pass it on alone.", sure)
        self.assertIn("links the workspaces' packages to each other by name", sure)
        self.assertTrue(add.startswith("Add after it (1) the step that makes what a user installs"), add)
        self.assertIn("package.json's scripts hold a build script, which may build far more than the selection keeps", add)
        self.assertIn("{npm} pack {repo}/<directory> --pack-destination {environment}", add)
        self.assertIn("(2) a {node} step that loads what (1) made and fails unless something of it is there", add)
        self.assertIn("Try the whole list on the original before Submit (the trial of the checks, "
                      "capture_capability_baseline's trial, runs the installation checks", tried)
        # No text a host reads at this point sends it to a marked tool that a run does not list (check_installation).
        self.assertNotIn("check_installation", tried)
        self.assertIn("Submit without installation_checks only where no list passes on the original", tried)

    def test_the_notes_say_only_what_is_so_of_the_project(self):
        # No lock file: no first step, and the note says which step the host writes first.
        bare = ne.installation_steps(self.tree({"package.json": {"private": True, "scripts": {"start": "node app.js"}}}))
        self.assertEqual((bare["checks"], "first_steps" in bare, "workspaces" in bare, "workspace_count" in bare),
                         ([], False, False, False))
        why, lock, add, _ = bare["notes"]
        self.assertIn("This is no package that is packed as it stands, and nothing here says what a user of the project "
                      "installs.", why)
        self.assertEqual(lock, "what builds or loads the project needs its dependencies, and the project has no lock "
                               "file: add the step that installs them before the others")
        self.assertTrue(add.startswith("Add after the step that installs the dependencies (1)"), add)
        self.assertIn("no build script: look for the build among the project's own scripts and its CI", add)
        self.assertNotIn("npm} pack", add)  # no workspace package that is published as its files stand
        # A workspace whose packages are all private: the pack of one is not offered either.
        private = dict(self.WORKSPACE)
        private["packages/core/package.json"] = {"name": "core", "version": "19.3.0", "private": True}
        self.assertNotIn("npm} pack", ne.installation_steps(self.tree(private))["notes"][2])
        # An npm lock file: the step is npm's own.
        locked = ne.installation_steps(self.tree({"package.json": {"workspaces": ["apps/*"]}, "package-lock.json": "{}",
                                                  "apps/site/package.json": {"name": "site", "version": "1.0.0"}}))
        self.assertEqual(locked["first_steps"][0]["argv"],
                         ["{npm}", "ci", "--prefix", "{repo}", "--ignore-scripts", "--no-audit", "--no-fund"])
        self.assertIn("This is the root of 1 workspace and no package itself", locked["notes"][0])

    def test_a_package_that_is_packed_and_a_file_that_does_not_parse_are_as_they_were(self):
        named = ne.installation_steps(self.tree({"package.json": {"name": "tool", "version": "1.0.0", "main": "index.js",
                                                                   "workspaces": ["packages/*"]},
                                                 "packages/a/package.json": {"name": "a", "version": "1.0.0"}}))
        self.assertEqual(sorted(named), ["checks", "notes"])
        self.assertEqual([check["name"] for check in named["checks"]], ["pack", "install-archive", "import-entry"])
        self.assertEqual(ne.installation_steps(self.tree({"package.json": "{not json"})),
                         {"checks": [], "notes": [ne.NO_ARCHIVE]})
        # The note on a missing lock file of a package that builds when it is packed reads as it did.
        packed = ne.installation_steps(self.tree({"package.json": {"name": "tool", "version": "1.0.0", "main": "index.js",
                                                                    "scripts": {"prepack": "tsc"}}}))
        self.assertIn("packing this package runs a script of its own (build, prepack or prepare) and the project has no "
                      "lock file: add the step that installs what that script needs before the others", packed["notes"])

    def test_many_workspaces_are_counted_and_the_first_are_named(self):
        files = {"package.json": {"workspaces": ["packages/*"]}}
        for index in range(ne.MAX_NAMED + 7):
            files["packages/p%03d/package.json" % index] = {"name": "p%03d" % index, "version": "1.0.0"}
        proposed = ne.installation_steps(self.tree(files))
        self.assertEqual((proposed["workspace_count"], len(proposed["workspaces"])), (ne.MAX_NAMED + 7, ne.MAX_NAMED))
        self.assertIn("the root of %d workspaces" % (ne.MAX_NAMED + 7), proposed["notes"][0])


class Fixture(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-no-installation-")))
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    return 42\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"}]}
        self.manifest_path = self.base / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        runner = self.base / "runner.py"
        runner.write_text("import sys\nsys.stdin.read()\n")
        self.argv = [sys.executable, str(runner), "{worktree}"]
        self.state = self.base / "state"


class SentenceTests(unittest.TestCase):
    def test_the_sentence_names_the_consequence(self):
        self.assertEqual(execution.no_installation_said(), "No installation check is configured: a job of this review "
                         + ENDS + ". Add installation_checks (the steps that install the project and load what the edition "
                         "writes; try them on the original with the trial of the checks, capture_capability_baseline's trial) "
                         "before Submit, or submit knowing this.")
        self.assertNotIn("check_installation", execution.no_installation_said())
        # The consequence is the acceptance's own: the gap and its reason, by the names a result carries.
        from nanolize.job_tools import acceptance
        source = Path(acceptance.__file__).read_text()
        self.assertIn('cap("installation_not_passed", {"status": "not_configured"}, "not_configured")', source)


class ReviewTests(Fixture):
    def start(self, **options):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", check_validation=False, **options)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        return receipt

    def test_the_receipt_warns_of_what_a_job_can_end_as_and_refuses_nothing_for_it(self):
        receipt = self.start()
        self.assertEqual(receipt["submit_warnings"], [execution.no_installation_said()])
        self.assertNotIn("submit_refusals", receipt)  # a Submit of this review is accepted
        # Said to the caller beside the receipt, as the refusals are: the review's own record and status are
        # as they were.
        self.assertNotIn("submit_warnings", execution_review_status(self.state, receipt["review_id"]))
        kept = json.loads((self.state / "reviews" / receipt["review_id"] / "receipt.json").read_text())
        self.assertNotIn("submit_warnings", kept)

    def test_a_review_with_installation_checks_has_no_warning(self):
        self.assertNotIn("submit_warnings", self.start(installation_checks=INSTALLED))


class SkillTests(unittest.TestCase):
    """What the run skill tells a host, as the code has it."""

    def page(self, *parts):
        return " ".join((ROOT / "skills" / "nanolize-run").joinpath(*parts).read_text(encoding="utf-8").split())

    def test_a_proposal_without_a_complete_installation_check_is_no_reason_to_submit_without_one(self):
        skill = self.page("SKILL.md")
        for said in (
                "A proposal without a complete installation check is no reason to submit without one: "
                "`node.installation.checks` is empty for a workspace root and for a package.json without a name and "
                "version, and the notes leave a step to you for yarn 2 and for a project without a lock file.",
                "Write the missing steps as the notes say, behind `node.installation.first_steps` where the proposal has "
                "it: the step that builds or packs what the edition is installed as, and a `{node}` step that loads it "
                "and fails unless something of it is there.",
                "Try the list on the original before Submit (the trial of step 11 runs the installation checks on a copy "
                "of the original) and correct it until the original passes: a step that fails on the original is the "
                "list's fault.",
                "Submit without `installation_checks` only where no list passes on the original, and tell the user so "
                "before the Submit, with what the result will then be: `completed_with_gaps` at best, with the gap "
                "`installation_not_passed` (`not_configured`), whatever the job's checks say.",
                "Where `node.installation.checks` is empty (a workspace root, a package.json without a name and "
                "version), the proposal holds what a list of yours starts with (`node.installation.first_steps`) and "
                "names the workspace packages (`node.installation.workspaces`): you write the list, as **The owner's own "
                "checks** of stage 02 says.",
                "- `submit_warnings`: what no Submit is refused for although it settles what a job of this review can "
                "end as; present only when there is one.",
                "Read it beside `submit_refusals`: stop the review and start a new one with `installation_checks` (**The "
                "owner's own checks**), or, where no list passes on the original, say the sentence to the user before "
                "anybody submits."):
            self.assertIn(said, skill)
        # The fields the skill names are the ones the proposal and the receipt carry.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "package.json").write_text(json.dumps({"workspaces": ["packages/*"]}))
        (root / "package-lock.json").write_text("{}")
        (root / "packages" / "a").mkdir(parents=True)
        (root / "packages" / "a" / "package.json").write_text(json.dumps({"name": "a", "version": "1.0.0"}))
        self.assertLessEqual({"checks", "first_steps", "workspaces", "notes"}, set(ne.installation_steps(root)))
        self.assertIn('"submit_warnings": warnings', Path(execution_server.__file__).read_text())

    def test_the_page_on_owner_checks_and_the_guide_say_the_same(self):
        owned = self.page("references", "owner-checks.md")
        for said in ("`node.installation.checks` is empty and nothing is passed on as it is",
                     "`first_steps` holds the one step that is sure, the lock file's install into the copy",
                     "A step that only installs dependencies proves nothing of an edition: never pass `first_steps` on "
                     "alone.",
                     "A build that writes where it stands is started from inside the copy, since a step has no working "
                     "directory of its own: a `{node} -e` step whose script changes into `{repo}` (its first argument) and "
                     "requires the project's build script from there.",
                     "Try the list on the original first (the trial of step 11 in the run skill): a step that fails there "
                     "is the list's fault.",
                     "Only where no list passes on the original is a review started without `installation_checks`, and "
                     "its receipt then says what a job ends as (`submit_warnings`)."):
            self.assertIn(said, owned)
        guide = " ".join((ROOT / "docs" / "node-projects.md").read_text(encoding="utf-8").split())
        for said in ("no installation check is proposed (`node.installation.checks` is empty)",
                     "the review's receipt carries the sentence under `submit_warnings` (present only when there is one, "
                     "beside `submit_refusals`). A review with installation checks has no such field."):
            self.assertIn(said, guide)


if __name__ == "__main__":
    unittest.main()
