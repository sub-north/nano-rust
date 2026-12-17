# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`nanolize reset`: only nanolize's own artifacts go; the repository and user branches stay."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from nanolize import run_dashboard as rd
from nanolize.execution import ExecutionController
from nanolize.execution_server import start_execution_review, stop_execution_review
from nanolize import run_reset
from nanolize.execution_backends import machine, process_identity
from nanolize.run_reset import plan_reset, reset

ROOT = Path(__file__).resolve().parents[1]


def git(repo, *argv):
    return subprocess.run(["git", "-C", str(repo), *argv], check=True, capture_output=True, text=True).stdout


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_repo(path):
    path.mkdir(parents=True)
    (path / "core.py").write_text("VALUE = 1\n")
    for argv in (["init", "-q", "-b", "main"], ["add", "."],
                 ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]):
        git(path, *argv)
    return path


def job(root, repository, status="succeeded"):
    """A job record owned by `repository`, as execution.py writes it (config trimmed to its root)."""
    job_id = uuid.uuid4().hex
    directory = root / "state" / "jobs" / "jobs" / job_id
    save(directory / "public.json", {"job_id": job_id, "status": status})
    save(directory / "config.json", {"root": str(repository)})
    return job_id


class ResetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.repo = self.base / "demo"
        self.repo.mkdir()
        (self.repo / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (self.repo / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.repo / "test_core.py").write_text("from core import answer\nprint(answer())\nassert answer()==42\n")
        for argv in [["init", "-q", "-b", "main"], ["add", "."],
                     ["-c", "user.name=Fixture", "-c", "user.email=t@example.test", "commit", "-qm", "init"]]:
            subprocess.run(["git", *argv], cwd=self.repo, check=True, capture_output=True)
        git(self.repo, "branch", "feature/mine")

    def user_file(self):
        (self.repo / "my-notes.txt").write_text("user work in progress\n")

    def test_dry_run_lists_only_nanolize_roots_and_changes_nothing(self):
        self.user_file()
        runs = self.base / "nanolize-runs"
        (runs / "demo" / "state" / "runs").mkdir(parents=True)
        (runs / "demo" / "test-env").mkdir()
        (runs / "demo" / "my-own-file.txt").write_text("keep me")
        (runs / "demo-2" / "notes").mkdir(parents=True)
        (runs / "demo-3").mkdir()                          # no nanolize markers
        (runs / "demo-extra" / "notes").mkdir(parents=True)  # not this repository's root name
        (runs / "other" / "notes").mkdir(parents=True)       # another repository's root
        (self.base / "demo-nanolize" / "notes").mkdir(parents=True)  # older layout beside the repository
        (self.base / "demo-nanolize-extra" / "notes").mkdir(parents=True)
        (self.base / "demo-other").mkdir()
        result = reset(self.repo)
        self.assertEqual(result["status"], "dry_run")
        roots = {str(Path(item["path"]).relative_to(self.base.resolve())): item for item in result["working_roots"]}
        self.assertEqual(set(roots), {"demo-nanolize", "nanolize-runs/demo", "nanolize-runs/demo-2"})
        self.assertEqual(roots["nanolize-runs/demo"]["remove"], ["state", "test-env"])
        self.assertEqual(roots["nanolize-runs/demo"]["keep_unknown"], ["my-own-file.txt"])
        self.assertEqual([Path(item["path"]).name for item in result["skipped"]], ["demo-3"])
        self.assertEqual(result["repository_changes_left_untouched"], ["?? my-notes.txt"])
        for name in ("nanolize-runs/demo", "nanolize-runs/demo-2", "nanolize-runs/demo-3", "nanolize-runs/demo-extra",
                     "nanolize-runs/other", "demo-nanolize", "demo-nanolize-extra", "demo-other"):
            self.assertTrue((self.base / name).is_dir(), name)

    def test_damaged_records_in_a_root_read_as_absent(self):
        # Reset works on leftovers: a torn or hand-edited record must not stop the plan.
        run = self.base / "nanolize-runs" / "demo" / "state" / "runs" / ("a" * 32)
        run.mkdir(parents=True)
        (run / "run.json").write_text("{not json")
        (run / "receipt.json").write_text("[]")
        result = reset(self.repo)
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual([Path(item["path"]).name for item in result["working_roots"]], ["demo"])

    def test_reset_removes_emptied_roots_and_keeps_other_repositories_roots(self):
        runs = self.base / "nanolize-runs"
        (runs / "demo" / "notes").mkdir(parents=True)
        (runs / "demo" / "notes" / "manifest.json").write_text("{}")
        (runs / "demo-2" / "test-env").mkdir(parents=True)
        (runs / "demo-2" / "test-env" / "nanolize-environment.json").write_text("{}")
        (runs / "other" / "notes").mkdir(parents=True)
        (self.base / "demo-nanolize" / "state" / "runs").mkdir(parents=True)
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(sorted(os.listdir(self.base)), ["demo", "nanolize-runs"])
        self.assertEqual(os.listdir(runs), ["other"])
        (runs / "demo" / "notes").mkdir(parents=True)
        os.rmdir(runs / "other" / "notes")
        os.rmdir(runs / "other")
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(os.listdir(self.base), ["demo"])  # the shared directory goes once it is empty

    def test_reset_stops_services_cancels_the_job_and_removes_only_its_git_artifacts(self):
        root = self.base / "nanolize-runs" / "demo"
        state = root / "state"
        (root / "notes").mkdir(parents=True)
        (root / "notes" / "capabilities.json").write_text("{}")
        (root / "unknown-user-file.txt").write_text("keep me")
        manifest = {"schema_version": 1, "name": "Demo", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"],
             "inputs": ["test_core.py"], "compare": "output"}]}
        manifest_path = root / "notes" / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        runner = self.base / "slow_runner.py"
        runner.write_text("import sys, time\nsys.stdin.read()\ntime.sleep(60)\n")
        argv = [sys.executable, str(runner), "{worktree}"]
        dashboard = rd.start_run_dashboard(self.repo, state)
        self.addCleanup(lambda: rd.stop_run_dashboard(state, dashboard["run_id"]) if state.exists() else None)
        secret = "private-test-token-" + "B" * 48
        review = start_execution_review(self.repo, manifest_path, state, runner_argv=argv, allow_execution=True, strategy="fixed",
                                        api_only=True, auth_token=secret)
        self.addCleanup(lambda: stop_execution_review(state, review["review_id"]) if state.exists() else None)
        controller = ExecutionController(self.repo, manifest, state / "jobs", runner_argv=argv, allow_execution=True, strategy="fixed")
        selection = {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": 50,
                     "locked": [], "excluded": ["extra"], "operation_contract_digest": controller.operation_contract_digest}
        with urlopen(Request(review["url"] + "/api/jobs", data=json.dumps(selection).encode(), headers={
                "Authorization": "Bearer " + secret, "Content-Type": "application/json",
                "Idempotency-Key": "reset-1234567890"}), timeout=10) as response:
            job_id = json.load(response)["job_id"]
        deadline, record = time.monotonic() + 90, {}
        while record.get("phase") != "refactoring":
            self.assertLess(time.monotonic(), deadline, record)
            self.assertNotIn(record.get("status"), {"failed", "succeeded", "completed_with_gaps", "cancelled"}, record)
            time.sleep(0.2)
            public = state / "jobs" / "jobs" / job_id / "public.json"
            record = json.loads(public.read_text()) if public.is_file() else {}
        self.assertIn("codex/nanolize-" + job_id, git(self.repo, "branch", "--list", "codex/nanolize-*"))
        plan = plan_reset(self.repo)
        self.assertEqual(plan["branches"], ["codex/nanolize-" + job_id])
        self.assertEqual(len(plan["worktrees"]), 1)
        services = plan["services"][str(root.resolve())]
        self.assertEqual((len(services["run_pages"]), len(services["reviews"])), (1, 1))
        public_record = json.loads((state / "jobs" / "jobs" / job_id / "public.json").read_text())
        self.assertTrue(services["jobs"][0]["active"], (services, {key: public_record.get(key) for key in ("status", "phase", "error")},
                                                        [event["phase"] for event in public_record.get("events", [])]))

        self.user_file()  # user work created just before the reset must survive it
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(git(self.repo, "branch", "--list", "codex/nanolize-*").strip(), "")
        self.assertIn("feature/mine", git(self.repo, "branch", "--list"))
        self.assertEqual(len(git(self.repo, "worktree", "list").splitlines()), 1)
        self.assertEqual((self.repo / "my-notes.txt").read_text(), "user work in progress\n")
        self.assertEqual((self.repo / "core.py").read_text(), "def answer():\n    x=42\n    return x\n")
        self.assertEqual(sorted(os.listdir(root)), ["unknown-user-file.txt"])
        for url in (dashboard["url"].partition("/?key=")[0] + "/api/run", review["url"] + "/api/health"):
            with self.assertRaises(URLError) as caught:  # nothing may still be serving, not even an error page
                urlopen(url, timeout=3)
            self.assertNotIsInstance(caught.exception, HTTPError, url)
        ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
        self.assertNotIn(str(runner), ps)

    def test_unsafe_targets_are_refused(self):
        plain = self.base / "plain"
        plain.mkdir()
        with self.assertRaisesRegex(ValueError, "Git repository"):
            plan_reset(plain)
        with self.assertRaisesRegex(ValueError, "Git repository"):
            plan_reset(self.repo / "sub" if (self.repo / "sub").mkdir() is None else None)
        for bad in (self.repo, self.repo / "inside", self.base):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "outside the repository"):
                plan_reset(self.repo, [bad])
        link = self.base / "linked-root"
        link.symlink_to(self.base / "demo-other-target", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            plan_reset(self.repo, [link])
        git(self.repo, "checkout", "-q", "-b", "codex/nanolize-" + "e" * 32)
        job = self.base / "nanolize-runs" / "demo" / "state" / "jobs" / "jobs" / ("e" * 32)
        job.mkdir(parents=True)
        (job / "public.json").write_text(json.dumps({"status": "succeeded"}))
        with self.assertRaisesRegex(ValueError, "checked out"):
            plan_reset(self.repo)

    def test_cli_dry_run_changes_nothing_and_yes_reports_each_step(self):
        self.user_file()
        (self.base / "nanolize-runs" / "demo" / "notes").mkdir(parents=True)
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        result = subprocess.run([sys.executable, "-m", "nanolize", "reset", str(self.repo)], capture_output=True,
                                text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reset plan (dry run; add --yes to act)", result.stdout)
        self.assertIn(str(Path("nanolize-runs") / "demo"), result.stdout)
        self.assertTrue((self.base / "nanolize-runs" / "demo" / "notes").is_dir())
        result = subprocess.run([sys.executable, "-m", "nanolize", "reset", str(self.repo), "--yes"], capture_output=True,
                                text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reset complete for " + str(self.repo.resolve()), result.stdout)
        self.assertIn("- done: delete " + str((self.base / "nanolize-runs" / "demo" / "notes").resolve()), result.stdout)
        self.assertFalse((self.base / "nanolize-runs").exists())



class ResetOwnershipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = make_repo(self.base / "demo")
        self.runs = self.base / "nanolize-runs"

    def live_lease(self, root, job_id):
        """A local backend lease naming a live process, as for a job that is still running."""
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        lease = root / "state" / "jobs" / "jobs" / job_id / "launches" / "g1" / "lease.json"
        save(lease, {"schema_version": 1, "kind": "local", "owner": "o", **process_identity(process.pid),
                     "machine": machine()})
        return process

    def test_a_sibling_repositorys_root_is_never_taken_for_a_numbered_run(self):
        sibling = make_repo(self.base / "demo-2")
        (self.runs / "demo" / "notes").mkdir(parents=True)
        (self.runs / "demo-2" / "notes").mkdir(parents=True)
        plan = plan_reset(self.repo)
        self.assertEqual([Path(item["path"]).name for item in plan["working_roots"]], ["demo"])
        [skipped] = plan["skipped"]
        self.assertEqual(Path(skipped["path"]).name, "demo-2")
        self.assertIn("sibling folder", skipped["reason"])

        job(self.runs / "demo-2", sibling)  # the sibling's own record settles it
        [skipped] = plan_reset(self.repo)["skipped"]
        self.assertIn("another repository", skipped["reason"])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertTrue((self.runs / "demo-2" / "notes").is_dir(), "another repository's state survives")

    def test_a_numbered_root_recording_this_repository_is_reset_even_beside_a_sibling(self):
        make_repo(self.base / "demo-2")
        job(self.runs / "demo-2", self.repo)
        plan = plan_reset(self.repo)
        self.assertEqual([Path(item["path"]).name for item in plan["working_roots"]], ["demo-2"])

    def test_older_layout_numbered_roots_are_found_and_repositories_are_not(self):
        (self.base / "demo-nanolize-2" / "notes").mkdir(parents=True)
        checkout = make_repo(self.base / "demo-nanolize-3")  # a repository that happens to share the pattern
        (checkout / "notes").mkdir()
        plan = plan_reset(self.repo)
        self.assertEqual([Path(item["path"]).name for item in plan["working_roots"]], ["demo-nanolize-2"])
        [skipped] = plan["skipped"]
        self.assertEqual(Path(skipped["path"]).name, "demo-nanolize-3")
        self.assertIn(".git", skipped["reason"])
        with self.assertRaisesRegex(ValueError, "contains .git"):
            plan_reset(self.repo, [checkout])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertFalse((self.base / "demo-nanolize-2").exists())
        self.assertTrue((checkout / "notes").is_dir())

    def test_dotfiles_and_unknown_files_in_a_root_are_kept(self):
        root = self.runs / "demo"
        (root / "notes").mkdir(parents=True)
        (root / ".my-hidden-config").write_text("user data")
        [item] = plan_reset(self.repo)["working_roots"]
        self.assertEqual((item["remove"], item["keep_unknown"]), (["notes"], [".my-hidden-config"]))
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual((root / ".my-hidden-config").read_text(), "user data")
        self.assertFalse((root / "notes").exists())

    def test_a_run_from_the_input_worktree_is_this_repositorys_and_a_reset_takes_what_it_made(self):
        # Review finding A-4. A job that runs from the run's input worktree records that worktree as its
        # repository: a folder in the working root's own state. The reset took it for another repository,
        # skipped the whole root and removed nothing; where it did act, it left the input branch behind while
        # it said the repository was back to before the run.
        from nanolize import input_branch
        root = self.runs / "demo"
        opened = input_branch.open_input(self.repo, root / "state")
        tree = Path(opened["path"])
        (tree / "test_core.py").write_text("import core\nassert core.VALUE == 1\n")
        git(tree, "config", "user.name", "Fixture")
        git(tree, "config", "user.email", "t@example.test")
        input_branch.commit_files(tree, ["test_core.py"])
        job_id = job(root, tree)  # as a controller records it: the repository is the input worktree
        save(root / "state" / "runs" / ("a" * 32) / "run.json", {"repository": str(tree)})
        git(self.repo, "branch", "codex/nanolize-" + job_id, opened["branch"])
        # A branch of that name that no record of this root names is not nanolize's by its name alone.
        git(self.repo, "branch", "nanolize/input-feedc0de")
        plan = plan_reset(self.repo)
        self.assertEqual(([Path(item["path"]).name for item in plan["working_roots"]], plan["skipped"]), (["demo"], []))
        # Review finding G-11: the plan says which commit an input branch is at, and whether a branch that
        # stays holds it. Here the job's result branch holds it and goes too.
        head = git(self.repo, "rev-parse", opened["branch"]).strip()
        self.assertEqual((plan["input_branches"], sorted(plan["branches"])),
                         ([{"branch": opened["branch"], "commit": head, "held_elsewhere": False}],
                          sorted(["codex/nanolize-" + job_id, opened["branch"]])))
        self.assertIn(str(tree), plan["worktrees"])
        self.assertEqual([item["branch"] for item in plan_reset(self.repo, [root])["input_branches"]],
                         [opened["branch"]])  # named outright too
        # Another repository's records still keep a root from being taken for this one's.
        other = make_repo(self.base / "other")
        foreign = input_branch.open_input(other, self.runs / "demo-2" / "state")
        job(self.runs / "demo-2", foreign["path"])
        [skipped] = plan_reset(self.repo)["skipped"]
        self.assertIn("another repository: " + str(other), skipped["reason"])
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertIn("delete branch " + opened["branch"] + " (it was at " + head + "; no branch holds that commit now: "
                      "git branch " + opened["branch"] + " " + head + " brings it back)", result["done"])
        self.assertEqual(git(self.repo, "branch", "--format=%(refname:short)").split(), ["main", "nanolize/input-feedc0de"])
        git(self.repo, "branch", opened["branch"], head)  # as the result says: the commit is still Git's
        self.assertIn("test_core.py", git(self.repo, "ls-tree", "--name-only", opened["branch"]).split())
        git(self.repo, "branch", "-D", opened["branch"])
        self.assertEqual((root.exists(), tree.exists()), (False, False))
        self.assertEqual(git(self.repo, "worktree", "list", "--porcelain").count("worktree "), 1)
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")
        # The other repository's root, its input worktree and its branch are as they were.
        self.assertTrue(Path(foreign["path"]).is_dir())
        self.assertIn(foreign["branch"], git(other, "branch", "--format=%(refname:short)").split())

    def test_a_run_whose_input_worktree_was_removed_is_still_this_repositorys(self):
        # Review finding G-2. After the clean-up a run's own text asks for (close_input removes the worktree
        # and keeps the branch), the job still names the worktree as its repository. The clean-up deleted the
        # record that says which repository that was, so the reset skipped the whole working root again and
        # said "Reset complete": the state, the job's branch and the input branch stayed. The record now
        # stays, marked closed.
        from nanolize import input_branch
        from nanolize.cli import main
        root = self.runs / "demo"
        opened = input_branch.open_input(self.repo, root / "state")
        tree = Path(opened["path"])
        (tree / "test_core.py").write_text("import core\nassert core.VALUE == 1\n")
        git(tree, "config", "user.name", "Fixture")
        git(tree, "config", "user.email", "t@example.test")
        head = input_branch.commit_files(tree, ["test_core.py"])["head"]
        job_id = job(root, tree)
        git(self.repo, "branch", "codex/nanolize-" + job_id, opened["branch"])
        git(self.repo, "branch", "mine", opened["branch"])  # the user took the tests: a branch that stays
        self.assertEqual(input_branch.close_input(tree)["branch_deleted"], False)
        self.assertFalse(tree.exists())
        plan = plan_reset(self.repo)
        self.assertEqual(([Path(item["path"]).name for item in plan["working_roots"]], plan["skipped"]), (["demo"], []))
        self.assertEqual(plan["input_branches"], [{"branch": opened["branch"], "commit": head, "held_elsewhere": True}])
        self.assertEqual(plan_reset(self.repo, [root])["skipped"], [])
        # A root that is skipped is said after a reset that acted, too.
        other = make_repo(self.base / "other")
        job(self.runs / "demo-2", other)
        import io
        from contextlib import redirect_stdout
        printed = io.StringIO()
        with redirect_stdout(printed):
            self.assertEqual(main(["reset", str(self.repo), "--yes"]), 0)
        said = printed.getvalue()
        self.assertIn("- done: delete branch " + opened["branch"] + " (it was at " + head + ")", said)
        self.assertRegex(said, "- skipped .*demo-2: its records name another repository")
        self.assertEqual(git(self.repo, "branch", "--format=%(refname:short)").split(), ["main", "mine"])
        self.assertFalse(root.exists())

    def test_an_explicit_root_recording_another_repository_is_refused(self):
        custom = self.base / "custom-root"
        job(custom, self.base / "elsewhere")
        with self.assertRaisesRegex(ValueError, "another repository"):
            plan_reset(self.repo, [custom])

    def test_a_failed_branch_delete_keeps_the_state_needed_to_retry(self):
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        branch = "codex/nanolize-" + job_id
        git(self.repo, "branch", branch)
        elsewhere = self.base / "checked-out-elsewhere"
        git(self.repo, "worktree", "add", "-q", str(elsewhere), branch)  # git refuses to delete it now
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any(error.startswith("delete branch " + branch) for error in result["errors"]), result["errors"])
        self.assertTrue(any(error.startswith("kept " + str(root)) for error in result["errors"]), result["errors"])
        self.assertTrue((root / "state" / "jobs" / "jobs" / job_id / "config.json").is_file())
        git(self.repo, "worktree", "remove", str(elsewhere))
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset", "the kept state lets a rerun finish")
        self.assertEqual(git(self.repo, "branch", "--list", branch).strip(), "")
        self.assertFalse(root.exists())

    def test_the_branch_of_a_job_claude_code_wrote_goes_too_and_no_other_branch_of_that_prefix(self):
        from nanolize.execution import job_branch
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", "settings.json"]
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        # Named after the agent that writes the result: Codex unless the author is a Claude Code adapter.
        self.assertEqual(job_branch(["codex", "exec", "-"], job_id), "codex/nanolize-" + job_id)
        self.assertEqual(job_branch([sys.executable, "runner.py"], job_id), "codex/nanolize-" + job_id)
        self.assertEqual(job_branch(["uv", "run", *adapter], job_id), "claude/nanolize-" + job_id)
        branch = job_branch(adapter, job_id)
        git(self.repo, "branch", branch)
        git(self.repo, "branch", "claude/nanolize-" + "e" * 32)  # of no job recorded here
        git(self.repo, "branch", "claude/my-own-work")
        self.assertEqual(plan_reset(self.repo)["branches"], [branch])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(git(self.repo, "branch", "--list", "claude/*").split(),
                         ["claude/my-own-work", "claude/nanolize-" + "e" * 32])

    def test_the_branch_of_a_job_antigravity_cli_wrote_goes_too_and_no_other_branch_of_that_prefix(self):
        from nanolize.execution import job_branch
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.agy_author", "--settings", "settings.json"]
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        self.assertEqual(job_branch(["uv", "run", *adapter], job_id), "agy/nanolize-" + job_id)
        branch = job_branch(adapter, job_id)
        git(self.repo, "branch", branch)
        git(self.repo, "branch", "agy/nanolize-" + "e" * 32)  # of no job recorded here
        git(self.repo, "branch", "agy/my-own-work")
        self.assertEqual(plan_reset(self.repo)["branches"], [branch])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(git(self.repo, "branch", "--list", "agy/*").split(),
                         ["agy/my-own-work", "agy/nanolize-" + "e" * 32])

    def test_the_branch_of_a_job_pi_wrote_goes_too_and_no_other_branch_of_that_prefix(self):
        from nanolize.execution import job_branch
        adapter = [sys.executable, "-P", "-m", "nanolize.runners.pi_author", "--settings", "settings.json"]
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        self.assertEqual(job_branch(["uv", "run", *adapter], job_id), "pi/nanolize-" + job_id)
        branch = job_branch(adapter, job_id)
        git(self.repo, "branch", branch)
        git(self.repo, "branch", "pi/nanolize-" + "e" * 32)  # of no job recorded here
        git(self.repo, "branch", "pi/my-own-work")
        self.assertEqual(plan_reset(self.repo)["branches"], [branch])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(git(self.repo, "branch", "--list", "pi/*").split(),
                         ["pi/my-own-work", "pi/nanolize-" + "e" * 32])

    def test_a_failed_worktree_removal_keeps_the_state_needed_to_retry(self):
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        location = root / "state" / "jobs" / "jobs" / job_id / "worktree"
        git(self.repo, "worktree", "add", "-q", "-b", "codex/nanolize-" + job_id, str(location))
        git(self.repo, "worktree", "lock", str(location))  # one --force cannot remove a locked worktree
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any(error.startswith("remove worktree") for error in result["errors"]), result["errors"])
        self.assertTrue(any(error.startswith("kept " + str(root)) for error in result["errors"]), result["errors"])
        self.assertTrue((root / "state" / "jobs" / "jobs" / job_id / "config.json").is_file())
        git(self.repo, "worktree", "unlock", str(location))
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertFalse(root.exists())
        self.assertEqual(git(self.repo, "branch", "--list", "codex/nanolize-" + job_id).strip(), "")

    def away(self):
        """A worktree of the user's, with work in it, whose folder is not there at the moment (a disk
        that is not mounted): Git lists it and calls it prunable."""
        theirs = self.base / "users-worktree"
        git(self.repo, "worktree", "add", "-q", "--detach", str(theirs))
        (theirs / "not-committed").write_text("theirs\n")
        theirs.rename(self.base / "not-mounted")
        return theirs

    def back(self, theirs):
        """The folder is there again, and Git still knows the worktree: its commit and what is in it."""
        (self.base / "not-mounted").rename(theirs)
        self.assertEqual((git(theirs, "status", "--porcelain"), git(theirs, "rev-parse", "HEAD")),
                         ("?? not-committed\n", git(self.repo, "rev-parse", "HEAD")))

    def listed(self):
        return [line[len("worktree "):] for line in git(self.repo, "worktree", "list", "--porcelain").splitlines()
                if line.startswith("worktree ")]

    def test_a_worktree_of_the_users_whose_folder_is_away_stays_and_a_jobs_whose_folder_is_gone_does_not(self):
        # Before: the reset ran ``git worktree prune`` on the user's repository, which dropped every worktree
        # whose folder was not there at that moment. With its folder back, Git no longer knew the user's.
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        directory, branch = root / "state" / "jobs" / "jobs" / job_id, "codex/nanolize-" + job_id
        git(self.repo, "worktree", "add", "-q", "-b", branch, str(directory / "worktree"))
        git(self.repo, "worktree", "add", "-q", "--detach", str(directory / "original-worktree"))
        shutil.rmtree(directory / "worktree")  # the job's own trees went without Git
        shutil.rmtree(directory / "original-worktree")
        theirs = self.away()
        plan = plan_reset(self.repo)
        self.assertEqual((sorted(plan["worktrees"]), plan["worktree_records"]),
                         ([str(directory / "original-worktree"), str(directory / "worktree")], []))
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(self.listed(), [str(self.repo), str(theirs)])
        self.assertFalse(any("prune" in line for line in result["done"]), result["done"])
        self.assertEqual(git(self.repo, "branch", "--list", branch).strip(), "")  # nothing of Git's kept it
        self.assertFalse(root.exists())
        self.back(theirs)

    def test_what_git_keeps_of_a_jobs_worktrees_goes_after_their_folders_were_deleted_by_hand(self):
        # No working root is left to find them by, and no record. The candidate's worktree is known by its two
        # names (the folder <job id>/worktree, the job's branch in it), the job's other trees by lying beside
        # it. What Git keeps of them stands in the way of deleting the branch; before, only the prune cleared it.
        from nanolize.cli import _render
        first, second = uuid.uuid4().hex, uuid.uuid4().hex
        directory, branch = self.runs / "demo" / "state" / "jobs" / "jobs" / first, "claude/nanolize-" + first
        fork = self.runs / "demo" / "state" / "jobs" / "forks" / (first + "-1a2b3c4d")
        private = self.base / "private-state" / "jobs" / "jobs" / second  # a state root of the owner's choosing
        for tree, name in ((directory, branch), (fork, branch + "-fork-1a2b3c4d"), (private, "codex/nanolize-" + second)):
            git(self.repo, "worktree", "add", "-q", "-b", name, str(tree / "worktree"))
        trees = [directory / "worktree", fork / "worktree", private / "worktree", directory / "original-worktree",
                 directory / "scope-baseline", fork / "original-worktree", private / "original-worktree"]
        mine = directory / "mine"  # beside a job's trees, and none a job makes
        for tree in trees[3:] + [mine]:
            git(self.repo, "worktree", "add", "-q", "--detach", str(tree))
        shutil.rmtree(self.runs)
        shutil.rmtree(self.base / "private-state")
        theirs = self.away()
        plan = plan_reset(self.repo)
        self.assertEqual((plan["working_roots"], plan["branches"]), ([], []))
        self.assertEqual((sorted(plan["worktrees"]), sorted(plan["worktree_records"])), (sorted(map(str, trees)),) * 2)
        self.assertIn("- remove worktree " + str(trees[0]) + " (what Git keeps of it: its folder is gone)",
                      _render({**plan, "status": "dry_run"}).splitlines())
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(sorted(self.listed()), sorted(map(str, [self.repo, mine, theirs])))
        # The branches stay, as before: no record says that they are a job's. Git lets their owner delete them now.
        self.assertEqual(git(self.repo, "branch", "--list", "claude/*").split(), [branch, branch + "-fork-1a2b3c4d"])
        git(self.repo, "branch", "-D", branch)
        self.back(theirs)

    def test_a_working_root_that_was_moved_is_reset_from_its_new_place(self):
        # Git lists the job's worktree where it was made. Before this test's rule a reset of the moved root
        # failed on the job's branch each time, since what Git keeps of the worktree held it.
        job_id = job(self.base / "custom", self.repo)
        directory, branch = self.base / "custom" / "state" / "jobs" / "jobs" / job_id, "codex/nanolize-" + job_id
        git(self.repo, "worktree", "add", "-q", "-b", branch, str(directory / "worktree"))
        git(self.repo, "worktree", "add", "-q", "--detach", str(directory / "original-worktree"))
        (self.base / "custom").rename(self.base / "moved")
        plan = plan_reset(self.repo, [self.base / "moved"])
        self.assertEqual((sorted(plan["worktree_records"]), plan["branches"]),
                         ([str(directory / "original-worktree"), str(directory / "worktree")], [branch]))
        result = reset(self.repo, [self.base / "moved"], yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual((self.listed(), git(self.repo, "branch", "--list", branch).strip()), ([str(self.repo)], ""))
        self.assertFalse((self.base / "moved").exists())

    def test_a_worktree_whose_folder_is_gone_is_a_jobs_only_where_both_of_its_names_say_so(self):
        ids = [uuid.uuid4().hex for _ in range(5)]
        jobs = self.runs / "demo" / "state" / "jobs" / "jobs"
        theirs = [
            (jobs / ids[0] / "worktree", None),                               # a job's place, and no job's branch
            (jobs / ids[1] / "worktree", "codex/nanolize-" + ids[2]),         # the branch of another job
            (self.base / "look", "codex/nanolize-" + ids[1]),                 # a job's branch, where its owner looked at it
            (jobs / ids[2] / "worktree" / "deeper", "codex/nanolize-" + ids[0]),
            (jobs / ids[3] / "original-worktree", None),                      # a job's tree with no candidate beside it
            (jobs / "mine" / "worktree", "claude/mine"),
        ]
        for tree, branch in theirs:
            git(self.repo, "worktree", "add", "-q", *(("-b", branch) if branch else ("--detach",)), str(tree))
        # Both names of a job's candidate, and somebody locked it: a lock tells Git that the folder will be back.
        locked = self.base / "elsewhere" / ids[4] / "worktree"
        git(self.repo, "worktree", "add", "-q", "-b", "codex/nanolize-" + ids[4], str(locked))
        (locked / "not-committed").write_text("theirs\n")
        git(self.repo, "worktree", "lock", str(locked))
        shutil.rmtree(self.runs)
        shutil.rmtree(self.base / "look")
        locked.rename(self.base / "not-mounted")
        before = self.listed()
        self.assertEqual(sorted(before), sorted(map(str, [self.repo, locked, *(tree for tree, _ in theirs)])))
        self.assertEqual(plan_reset(self.repo)["worktrees"], [])
        result = reset(self.repo, yes=True)
        self.assertEqual((result["status"], result["done"], self.listed()), ("reset", [], before))
        # Without the lock it is one a job left. Its folder is there again by the time the reset acts (the disk
        # was mounted): Git would delete the folder with what is in it, so it is left, and said.
        git(self.repo, "worktree", "unlock", str(locked))
        self.assertEqual(plan_reset(self.repo)["worktree_records"], [str(locked)])
        planned = run_reset.plan_reset

        def then_back(*arguments, **more):
            plan = planned(*arguments, **more)
            (self.base / "not-mounted").rename(locked)
            return plan
        with patch.object(run_reset, "plan_reset", then_back):
            result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("its folder is there again" in error for error in result["errors"]), result["errors"])
        self.assertEqual((git(locked, "status", "--porcelain"), self.listed()), ("?? not-committed\n", before))

    def test_a_worktree_of_the_users_in_a_working_root_beside_nanolizes_entries_is_kept_like_a_file_there(self):
        # Before: every worktree anywhere in a working root was removed by force, with what was in it, although
        # the reset keeps what it does not know in a root.
        root = self.runs / "demo"
        (root / "notes").mkdir(parents=True)
        mine = root / "my-worktree"
        git(self.repo, "worktree", "add", "-q", "--detach", str(mine))
        (mine / "not-committed").write_text("mine\n")
        plan = plan_reset(self.repo)
        self.assertEqual((plan["worktrees"], plan["working_roots"][0]["keep_unknown"]), ([], ["my-worktree"]))
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(((mine / "not-committed").read_text(), self.listed()), ("mine\n", [str(self.repo), str(mine)]))
        self.assertFalse((root / "notes").exists())

    def test_a_jobs_worktree_that_git_refuses_to_remove_goes_without_a_prune(self):
        # Code that ran in a job's tree can take the tree's ``.git`` file away, write another in its place, or
        # make a repository of its own there. Git then refuses to remove the worktree by its path; before, the
        # prune cleared the first of the three (in a second reset) and nothing the others. The folder is the
        # job's, so it goes first.
        theirs = self.away()
        elsewhere = self.base / "users-folder"
        elsewhere.mkdir()
        (elsewhere / "thesis.txt").write_text("theirs\n")
        for entry in ("gone", "a repository of its own", "another file", "a link that leads nowhere",
                      "a link to a folder of the user's", "a file in the folder's place"):
            with self.subTest(entry=entry):
                root = self.runs / "demo"
                job_id = job(root, self.repo)
                location, branch = root / "state" / "jobs" / "jobs" / job_id / "worktree", "codex/nanolize-" + job_id
                git(self.repo, "worktree", "add", "-q", "-b", branch, str(location))
                (location / ".git").unlink()
                if entry == "a repository of its own":
                    git(location, "init", "-q")
                elif entry == "another file":
                    (location / ".git").write_text("gitdir: " + str(self.base / "nowhere") + "\n")
                elif entry.startswith(("a link", "a file")):
                    shutil.rmtree(location)
                    if entry == "a file in the folder's place":
                        location.write_text("not a folder\n")
                    else:  # the link itself goes, never what it leads to
                        location.symlink_to(self.base / "nowhere" if "nowhere" in entry else elsewhere, target_is_directory=True)
                self.assertEqual(plan_reset(self.repo)["worktrees"], [str(location)])
                result = reset(self.repo, yes=True)
                self.assertEqual(result["status"], "reset", result["errors"])
                self.assertEqual(self.listed(), [str(self.repo), str(theirs)])
                self.assertEqual(git(self.repo, "branch", "--list", branch).strip(), "")
                self.assertFalse(root.exists())
                self.assertEqual((elsewhere / "thesis.txt").read_text(), "theirs\n")
        self.back(theirs)

    def test_a_link_in_the_place_of_a_jobs_worktree_goes_alone_also_where_git_would_follow_it(self):
        # Git follows a link at the end of a worktree's path: where the folder it leads to holds the worktree's
        # own ``.git`` file, Git takes that folder for the worktree and deletes what is in it (before: the
        # folder was emptied). The reset takes the link away first, so Git is never asked while it is there;
        # and it leaves the link where somebody locked the worktree.
        theirs = self.base / "users-folder"
        theirs.mkdir()
        for locked in (True, False):
            with self.subTest(locked=locked):
                root = self.runs / "demo"
                job_id = job(root, self.repo)
                location, branch = root / "state" / "jobs" / "jobs" / job_id / "worktree", "codex/nanolize-" + job_id
                git(self.repo, "worktree", "add", "-q", "-b", branch, str(location))
                (theirs / "thesis.txt").write_text("theirs\n")
                shutil.copy(location / ".git", theirs / ".git")
                shutil.rmtree(location)
                location.symlink_to(theirs, target_is_directory=True)
                if locked:
                    git(self.repo, "worktree", "lock", str(location))
                    for _ in range(2):
                        result = reset(self.repo, yes=True)
                        self.assertEqual(result["status"], "partial")
                        [error] = [error for error in result["errors"] if error.startswith("remove worktree")]
                        self.assertIn("a link is in the place of its folder, and the worktree is locked: it was left as it is", error)
                        self.assertTrue(location.is_symlink())
                        self.assertEqual(sorted(path.name for path in theirs.iterdir()), [".git", "thesis.txt"])
                    git(self.repo, "worktree", "unlock", str(location))
                else:  # where the locks are not known the link stays too, and the error quotes no Git: none was asked
                    listed = run_reset._registered
                    with patch.object(run_reset, "_registered",
                                      side_effect=lambda repo: [{**block, "lock_known": False} for block in listed(repo)]):
                        result = reset(self.repo, yes=True)
                    self.assertEqual(result["status"], "partial")
                    [error] = [error for error in result["errors"] if error.startswith("remove worktree")]
                    self.assertTrue(error.endswith("delete that yourself and run reset again. The worktree: " + str(location) + "."), error)
                    self.assertTrue(location.is_symlink())
                result = reset(self.repo, yes=True)
                self.assertEqual(result["status"], "reset", result["errors"])
                self.assertEqual(sorted(path.name for path in theirs.iterdir()), [".git", "thesis.txt"])
                self.assertEqual((theirs / "thesis.txt").read_text(), "theirs\n")
                self.assertEqual(self.listed(), [str(self.repo)])
                self.assertEqual(git(self.repo, "branch", "--list", branch).strip(), "")
                self.assertFalse(root.exists())

    def test_no_folder_is_deleted_through_a_link_or_for_a_worktree_somebody_locked(self):
        # A job's worktree that Git refuses to remove has its folder deleted first: never a folder that the
        # listed path only leads to through a link (it is elsewhere, and whoever made the link owns it), and
        # never one of a worktree that is locked.
        root = self.runs / "demo"
        first, second = job(root, self.repo), job(root, self.repo)
        jobs = root / "state" / "jobs" / "jobs"
        for job_id in (first, second):
            git(self.repo, "worktree", "add", "-q", "-b", "codex/nanolize-" + job_id, str(jobs / job_id / "worktree"))
        elsewhere = self.base / "users-data"
        (elsewhere / "worktree").mkdir(parents=True)
        (elsewhere / "worktree" / "thesis.txt").write_text("theirs\n")
        shutil.rmtree(jobs / first)
        (jobs / first).symlink_to(elsewhere, target_is_directory=True)
        (jobs / second / "worktree" / ".git").unlink()
        (jobs / second / "worktree" / "kept.txt").write_text("kept\n")
        git(self.repo, "worktree", "lock", str(jobs / second / "worktree"))
        for _ in range(2):  # a second reset gets no further by itself, so the first error must say what to do
            result = reset(self.repo, yes=True)
            self.assertEqual(result["status"], "partial")
            refused = [error for error in result["errors"] if error.startswith("remove worktree")]
            self.assertEqual(len(refused), 2, result["errors"])
            self.assertEqual(((elsewhere / "worktree" / "thesis.txt").read_text(), (jobs / second / "worktree" / "kept.txt").read_text()),
                             ("theirs\n", "kept\n"))
            self.assertTrue(root.is_dir())
        [through] = [error for error in refused if "leads through a link" in error]
        self.assertIn("Take the link away (not what it leads to) and run reset again; where the branch codex/nanolize-"
                      + first + " is still there after that, delete it yourself (git branch -D). The worktree: "
                      + str(jobs / first / "worktree") + ". Git: ", through)
        # What the error says: the link goes, and the lock is its owner's to take off. Then the reset ends.
        (jobs / first).unlink()
        git(self.repo, "worktree", "unlock", str(jobs / second / "worktree"))
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertEqual(self.listed(), [str(self.repo)])
        self.assertEqual((elsewhere / "worktree" / "thesis.txt").read_text(), "theirs\n")
        self.assertFalse(root.exists())
        # Nothing records the first job once its directory, the link, is away: its branch is left, as the
        # error said, and Git lets its owner delete it. The second job's branch went with the reset.
        self.assertEqual(git(self.repo, "branch", "--format=%(refname:short)", "--list", "codex/nanolize-*").split(),
                         ["codex/nanolize-" + first])
        git(self.repo, "branch", "-D", "codex/nanolize-" + first)

    def test_no_folder_is_deleted_where_this_git_does_not_say_which_worktrees_are_locked(self):
        # A Git before 2.31 lists no lock, so a list without one does not show that a worktree is not locked.
        # The stand-in is this machine's Git without ``-z`` for the list and without its ``locked`` lines.
        real = run_reset.run_git

        def older(repo, *argv, **options):
            if argv[:2] != ("worktree", "list"):
                return real(repo, *argv, **options)
            if "-z" in argv:
                return subprocess.CompletedProcess(argv, 129, b"", b"error: unknown switch `z'\n")
            result = real(repo, *argv, **options)
            result.stdout = b"".join(line for line in result.stdout.splitlines(keepends=True)
                                     if not line.startswith((b"locked", b"prunable")))
            return result

        root = self.runs / "demo"
        locked, free = job(root, self.repo), job(root, self.repo)
        jobs = root / "state" / "jobs" / "jobs"
        for job_id in (locked, free):
            git(self.repo, "worktree", "add", "-q", "-b", "codex/nanolize-" + job_id, str(jobs / job_id / "worktree"))
            (jobs / job_id / "worktree" / ".git").unlink()
            (jobs / job_id / "worktree" / "kept.txt").write_text("kept\n")
        git(self.repo, "worktree", "lock", str(jobs / locked / "worktree"))
        with patch.object(run_reset, "run_git", side_effect=older), patch.object(run_reset, "_lists_locks", return_value=False):
            result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        refused = [error for error in result["errors"] if error.startswith("remove worktree")]
        self.assertEqual(len(refused), 2, result["errors"])
        for error, job_id in zip(sorted(refused), sorted((locked, free))):
            self.assertIn("this Git does not say whether the worktree is locked, so what is at its path was left. If "
                          "it is not locked, delete that yourself and run reset again. The worktree: "
                          + str(jobs / job_id / "worktree") + ". Git: ", error)
        self.assertEqual([(jobs / job_id / "worktree" / "kept.txt").read_text() for job_id in (locked, free)], ["kept\n"] * 2)
        # A Git that has no ``-z`` for the list and says the locks (2.31 to 2.35), and then this machine's:
        # the one that is not locked goes, the locked one stays.
        with patch.object(run_reset, "run_git", side_effect=lambda repo, *argv, **options: (
                subprocess.CompletedProcess(argv, 129, b"", b"") if argv[:2] == ("worktree", "list") and "-z" in argv
                else real(repo, *argv, **options))), patch.object(run_reset, "_lists_locks", return_value=True):
            result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(self.listed(), [str(self.repo), str(jobs / locked / "worktree")])
        self.assertEqual((jobs / locked / "worktree" / "kept.txt").read_text(), "kept\n")
        self.assertEqual(reset(self.repo, yes=True)["status"], "partial")
        self.assertEqual((jobs / locked / "worktree" / "kept.txt").read_text(), "kept\n")

    def test_a_git_says_which_worktrees_are_locked_from_2_31(self):
        for said, expected in ((b"git version 2.30.2\n", False), (b"git version 2.31.0\n", True), (b"git version 1.9.5\n", False),
                               (b"git version 2.39.3 (Apple Git-146)\n", True), (b"git version 3.0.0\n", True),
                               (b"git version 2.4.11\n", False), (b"", False), (b"no version here\n", False)):
            with self.subTest(said=said), patch.object(
                    run_reset, "run_git", return_value=subprocess.CompletedProcess(["git", "version"], 0, said, b"")):
                self.assertIs(run_reset._lists_locks(self.repo), expected)

    def test_a_jobs_branch_that_a_worktree_of_the_users_holds_stops_the_reset_and_the_error_says_what_to_do(self):
        # The worktree is the user's, also where its folder is gone (before: the prune dropped it, and the
        # branch went). The reset does not, and names the worktree whole, however long its path, so that its
        # owner can remove that one: the advice is never a prune, which would drop the other one of theirs too.
        theirs = self.away()
        root = self.runs / "demo"
        job_id = job(root, self.repo)
        branch, look = "codex/nanolize-" + job_id, self.base / ("y" * 200) / ("a-look-at-the-result-" + "x" * 200)
        git(self.repo, "branch", branch)
        look.parent.mkdir()
        git(self.repo, "worktree", "add", "-q", str(look), branch)
        shutil.rmtree(look)
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        [error] = [error for error in result["errors"] if error.startswith("delete branch " + branch)]
        self.assertEqual(error, "delete branch " + branch + ": a worktree this reset does not remove has it checked out: "
                         + str(look) + " (its folder is not there). If that worktree is not needed, remove it alone, "
                         "by this path (git worktree remove), and run reset again")
        self.assertEqual(self.listed(), [str(self.repo), str(theirs), str(look)])
        self.assertTrue((root / "state" / "jobs" / "jobs" / job_id / "config.json").is_file())
        git(self.repo, "worktree", "remove", str(look))  # its owner's own decision, as the error words it
        self.assertEqual(self.listed(), [str(self.repo), str(theirs)])
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset")
        self.assertEqual(git(self.repo, "branch", "--list", branch).strip(), "")
        self.assertEqual(self.listed(), [str(self.repo), str(theirs)])
        self.back(theirs)

    def test_an_active_job_with_unloadable_state_that_is_not_running_no_longer_blocks_reset(self):
        root = self.runs / "demo"
        job_id = job(root, self.repo, status="running")  # its trimmed config cannot be loaded
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "reset", result["errors"])
        self.assertTrue(any(line.startswith("cancel job " + job_id[:8] + ": not running") for line in result["done"]),
                        result["done"])
        self.assertFalse(root.exists())

    def test_an_active_job_that_may_still_run_keeps_its_root(self):
        root = self.runs / "demo"
        job_id = job(root, self.repo, status="running")
        process = self.live_lease(root, job_id)
        result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("may still be running" in error for error in result["errors"]), result["errors"])
        self.assertTrue(any(error.startswith("kept " + str(root)) for error in result["errors"]), result["errors"])
        process.kill()
        process.wait()
        self.assertEqual(reset(self.repo, yes=True)["status"], "reset", "once it has stopped a rerun finishes")
        self.assertFalse(root.exists())

    def test_a_cancelled_job_that_does_not_stop_in_time_keeps_its_root(self):
        root = self.runs / "demo"
        job_id = job(root, self.repo, status="running")
        self.live_lease(root, job_id)

        class Stuck:
            def cancel(self, job_id):
                return {"status": "cancel_requested"}

            def status(self, job_id):
                return {"status": "running"}
        with patch.object(ExecutionController, "from_saved", return_value=Stuck()), \
                patch.object(run_reset, "CANCEL_WAIT", 0.3):
            result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")
        self.assertTrue(any("did not stop within 0.3 s" in error for error in result["errors"]), result["errors"])
        self.assertTrue((root / "state" / "jobs" / "jobs" / job_id / "config.json").is_file())

    def test_reset_forgets_codex_trust_only_for_the_job_folders_it_deletes(self):
        # Before: `codex exec --cd <authoring>` entries stayed in Codex's config after their folders were gone.
        home = self.base / "codex-home"
        home.mkdir()
        mine = self.runs / "demo" / "state" / "jobs" / "jobs" / job(self.runs / "demo", self.repo) / "authoring"
        busy = self.runs / "demo-2" / "state" / "jobs" / "jobs" / job(self.runs / "demo-2", self.repo, "running")
        self.live_lease(self.runs / "demo-2", busy.name)
        others = "".join(f'\n[projects."{path}"]\ntrust_level = "trusted"\n' for path in (
            busy / "authoring", self.base / "elsewhere" / "jobs" / "jobs" / ("e" * 32) / "authoring", self.repo))
        (home / "config.toml").write_text(f'\n[projects."{mine}"]\ntrust_level = "trusted"\n' + others)
        with patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            self.assertEqual(plan_reset(self.repo)["codex_trust"], [str(mine), str(busy / "authoring")])
            result = reset(self.repo, yes=True)
        self.assertEqual(result["status"], "partial")  # the running job keeps demo-2 and its trust entry
        self.assertIn("forget Codex trust for job folders: 1 removed", result["done"])
        self.assertEqual((home / "config.toml").read_text(), others)

    def test_git_runs_on_the_repository_even_when_the_environment_points_elsewhere(self):
        elsewhere = make_repo(self.base / "elsewhere")
        (self.runs / "demo" / "notes").mkdir(parents=True)
        with patch.dict(os.environ, {"GIT_DIR": str(elsewhere / ".git"), "GIT_WORK_TREE": str(elsewhere)}):
            plan = plan_reset(self.repo)
        self.assertEqual(plan["repository"], str(self.repo))
        self.assertEqual([Path(item["path"]).name for item in plan["working_roots"]], ["demo"])


if __name__ == "__main__":
    unittest.main()
