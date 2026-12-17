# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The measuring core of a task-effort study (nanolize.effort): what a snapshot of a code base
holds, one run of a task on a copy of it, what a judge's recorded commands prove, the tests a
solver changed, a run that was interrupted or killed, and the usage record with its budget.

Also the fixture of the other test_effort_* modules: a suite of one task (suite) and single runs
on a frozen copy (EffortScenario). The agents are test_effort_study's stand-in; only Git, Python
and short-lived owned helper processes execute.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from test_effort_study import StudyFixture, tasks
from nanolize import effort, prompts
from nanolize.effort_schema import TASK_TYPES, study_settings
from nanolize.effort_study import outcome, reason
from nanolize.execution_backends import process_identity

CHECK = "python -I -B .task-effort/runner/acceptance.py .task-effort/checks/accept.py"
# A judge's verdict that the task was not completed, for StudyFixture's judge hook.
FAILED = {"result": {"status": "failed", "checks": [{"name": "accept", "passed": False, "evidence": "no"}]}}
UNAVAILABLE = {"status": "unavailable", "input_tokens": None, "output_tokens": None, "cached_input_tokens": None,
               "total_tokens": None}


def suite(**changed):
    """A suite of one modify task (its id is modify), with ``changed`` fields of the task replaced."""
    value = tasks("modify")
    value["tasks"][0].update(changed)
    return value


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "-c", "protocol.file.allow=always", *args], cwd=cwd, check=True, capture_output=True)


def outage(role, usage=True):
    """A change for EffortScenario.wrapped: the first call of ``role`` exits non-zero, as a
    rate-limited CLI does: failed, and without ``usage`` before any turn reported one."""
    pending = {"outage": True}

    def change(kind, workspace, run_dir, receipt):
        if kind == role and pending["outage"]:
            pending["outage"] = False
            receipt.update(status="failed", result=None, **({} if usage else {"usage": dict(UNAVAILABLE)}))
    return change


class EffortScenario(StudyFixture):
    """Single runs of a task (effort.measure_run) on a frozen copy that lies where a study keeps
    a side's, and whole measurements (StudyFixture.measure), with StudyFixture's agent."""

    def setUp(self):
        super().setUp()
        self.snapshots = {}

    def agent(self, role, workspace, prompt, schema, run_dir, **named):
        """StudyFixture's agent, whose solver changes the source in a modify task only: one of
        another type that changes it fails its run (unexpected_source_edit)."""
        source = Path(workspace) / "core.py"
        before = source.read_bytes() if role == "solver" else None
        receipt = super().agent(role, workspace, prompt, schema, run_dir, **named)
        if role == "solver" and json.loads(prompt.rsplit("\n", 1)[-1])["type"] != "modify":
            source.write_bytes(before)
        return receipt

    def wrapped(self, change):
        """The agent with ``change(role, workspace, run_dir, receipt)`` applied to each receipt,
        which is then saved as run_agent saves it."""
        def dispatch(role, workspace, prompt, schema, run_dir, **named):
            receipt = self.agent(role, workspace, prompt, schema, run_dir, **named)
            change(role, Path(workspace), Path(run_dir), receipt)
            (Path(run_dir) / "run.json").write_text(json.dumps(receipt))
            return receipt
        return patch.object(effort.effort_runner, "run_agent", side_effect=dispatch)

    def designing(self, design):
        """The agent with an examiner that answers ``design``."""
        def change(role, workspace, run_dir, receipt):
            if role == "examiner":
                receipt["result"] = design
        return self.wrapped(change)

    def commit_original(self):
        """Commit the original as it is; it becomes a Git repository (the fixture's copies are plain directories)."""
        if not (self.original / ".git").exists():
            git(self.original, "init", "--quiet")
        git(self.original, "add", "-A")
        git(self.original, "commit", "--quiet", "-m", "Layout")

    def snapshot(self, copy=None):
        """The frozen snapshot of ``copy`` (the original unless given): (its directory, its inventory)."""
        copy = self.original if copy is None else copy
        if copy not in self.snapshots:
            source = self.study / "sides" / copy.name / "source"
            self.snapshots[copy] = (source, effort._snapshot(copy, source))
        return self.snapshots[copy]

    def one_run(self, kind="modify", number=1, *, copy=None, task=None, budget=10 ** 6, guard=None, **settings):
        """One run of a task on the frozen ``copy``: its sealed record. The task is the fixture's
        of type ``kind`` (which is its id) unless ``task`` gives another; ``settings`` are
        settings of the study, ``budget`` and ``guard`` those of its usage record."""
        task = tasks(kind, kind=kind)["tasks"][0] if task is None else task
        source, manifest = self.snapshot(copy)
        frozen = study_settings({"model": "fixture-model", "runner_argv": [sys.executable, "-B", "agent.py"], **settings})
        self.config = {**frozen, "keep_workspaces": False}
        self.ledger = effort._Ledger(self.study, {"settings_sha256": frozen["settings_sha256"],
                                                  "max_total_tokens": budget}, guard)
        self.run_dir = source.parent / "runs" / task["id"] / str(number)
        binding = {"side": source.parent.name, "source_snapshot_sha256": manifest["sha256"], "task_id": task["id"],
                   "run": number}
        return effort.measure_run(task, self.run_dir, binding, source, manifest, self.config, self.ledger,
                                  [str(self.study)])

    def billed(self, role):
        """The tokens on the study's usage record for the calls of ``role``."""
        calls = effort._read_sealed(self.study / "usage.json")["calls"].values()
        return sum(call["tokens"] or 0 for call in calls if call["role"] == role)


class EnclosingRepositoryTests(unittest.TestCase):
    """Git never applies an enclosing repository's rules to a snapshot."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def repository(self, path, files):
        path.mkdir(parents=True)
        for name, content in files.items():
            (path / name).parent.mkdir(parents=True, exist_ok=True)
            (path / name).write_text(content)
        git(path, "init", "--quiet")
        git(path, "add", "-A")
        git(path, "commit", "--quiet", "-m", "Fixture")
        return path

    def test_enclosing_exclude_rules_cannot_hide_private_snapshot_files(self):
        outer = self.repository(self.base / "outer", {"README.md": "outer\n"})
        with (outer / ".git/info/exclude").open("a") as stream:
            stream.write("/application/\n")
        snapshot = outer / "application/nanolize-runs/repo/state/snap"
        (snapshot / "pkg").mkdir(parents=True)
        (snapshot / "core.py").write_text("VALUE = 1\n")
        (snapshot / "pkg/mod.py").write_text("X = 1\n")
        self.assertEqual(set(effort._files(snapshot)), {"core.py", "pkg/mod.py"})

    def test_snapshot_inside_an_enclosing_repository_matches_its_source(self):
        for name, outer_ignore in (("ignoring", "state/\n"), ("plain", None)):
            with self.subTest(outer=name):
                outer = self.repository(self.base / name, {"README.md": "outer\n"})
                if outer_ignore:
                    (outer / ".gitignore").write_text(outer_ignore)
                inner = self.repository(outer / "repo", {"core.py": "VALUE = 1\n", "dist/bundle.js": "b\n"})
                (inner / ".gitignore").write_text("dist/\n")  # Tracked, yet ignored.
                git(inner, "add", ".gitignore")
                git(inner, "commit", "--quiet", "-m", "Ignore builds")
                manifest = effort._snapshot(inner, outer / "state/original-source")
                self.assertEqual(set(manifest["files"]), {".gitignore", "core.py", "dist/bundle.js"})

    def test_inventory_uses_the_shared_contained_git_runner(self):
        repo = self.repository(self.base / "repo", {"core.py": "VALUE = 1\n"})
        with patch.object(effort, "run_git", wraps=effort.run_git) as runner:
            self.assertEqual(set(effort._files(repo)), {"core.py"})
        runner.assert_called_once_with(repo.resolve(), "ls-files", "--cached", "--others", "--exclude-standard", "-z",
                                       contained=True)

    def test_inherited_git_location_cannot_redirect_the_inventory(self):
        repo = self.repository(self.base / "repo", {"core.py": "VALUE = 1\n"})
        other = self.repository(self.base / "other", {"other.py": "OTHER = 1\n"})
        with patch.dict(os.environ, {"GIT_DIR": str(other / ".git"), "GIT_WORK_TREE": str(other)}):
            self.assertEqual(set(effort._files(repo)), {"core.py"})

    def test_execution_snapshot_keeps_vendor_and_environment_modules(self):
        repo = self.repository(self.base / "repo", {"core.py": "VALUE = 1\n"})
        for directory in ("vendor", "env", "dist"):
            (repo / directory).mkdir()
            (repo / directory / "part.py").write_text("VALUE=1\n")
        for directory in (".nanolize", ".nanolize-previous", ".lma"):
            (repo / directory).mkdir()
            (repo / directory / "private.py").write_text("SECRET=1\n")
        files = effort._files(repo)
        self.assertTrue({"vendor/part.py", "env/part.py", "dist/part.py"} <= set(files))
        self.assertFalse(any("private.py" in name for name in files))


class RepositoryLayoutTests(EffortScenario):
    """A layout that a snapshot cannot isolate is refused before anything is copied or any agent
    runs; one that it can is measured."""

    def submodule(self):
        """The original with a populated submodule at vendor/library, committed."""
        source = self.base / "submodule-source"
        source.mkdir()
        (source / "lib.py").write_text("LIB = 1\n")
        git(source, "init", "--quiet")
        git(source, "add", "-A")
        git(source, "commit", "--quiet", "-m", "Library")
        self.commit_original()
        git(self.original, "submodule", "add", "--quiet", str(source), "vendor/library")
        self.commit_original()

    def assert_not_frozen(self, said):
        with self.assertRaisesRegex(effort.TaskSnapshotUnsupported, said):
            self.one_run()
        self.assertEqual(self.calls, [])
        self.assertFalse(self.study.exists())  # nothing was copied

    def test_a_populated_submodule_is_not_frozen(self):
        self.submodule()
        self.assert_not_frozen("submodule")

    def test_a_tracked_file_symlink_that_leaves_the_repository_is_not_frozen(self):
        # A directory link that leaves it: test_effort_directory_links; one that stays inside is copied as the link it is.
        (self.base / "outside.cfg").write_text("secret\n")
        (self.original / "shared.cfg").symlink_to(self.base / "outside.cfg")
        self.commit_original()
        # The last real runs: "Task snapshot file crosses the repository boundary" named neither the link nor
        # where it leads, in words that are not the tool's document's. So the outside file never enters a
        # study's evidence, and the person is told which entry to put right.
        self.assert_not_frozen("^The copy holds a link that leads out of it: shared.cfg -> " + re.escape(str(self.base / "outside.cfg"))
                               + "\\. A snapshot holds only what lies in the copy: take the link out of the copy, or put "
                               "what it leads to into the copy$")

    def test_uninitialized_submodule_in_a_fresh_worktree_is_measured(self):
        self.submodule()
        worktree = self.base / "fresh-worktree"
        git(self.original, "worktree", "add", "--quiet", str(worktree))
        self.assertEqual(list((worktree / "vendor/library").iterdir()), [])
        files = effort._files(worktree)
        self.assertIn(".gitmodules", files)
        self.assertFalse(any(name.startswith("vendor/library") for name in files))
        self.assertEqual(self.one_run(copy=worktree)["status"], "passed")

    def test_a_run_is_made_where_the_study_sits_inside_an_ignoring_repository(self):
        # The reported layout: targets under a directory that the enclosing repository's info/exclude
        # lists (/application/), with the evidence beside the target.
        outer = self.base / "outer"
        outer.mkdir()
        git(outer, "init", "--quiet")
        with (outer / ".git/info/exclude").open("a") as stream:
            stream.write("/application/\n")
        self.study = outer / "application/nanolize-runs/original/state"
        self.assertEqual(self.one_run()["status"], "passed")

    def test_a_snapshot_interrupted_while_copying_is_made_anew(self):
        # Before: the partial copy made every later attempt raise FileExistsError.
        class Cancelled(RuntimeError):
            pass
        real_copy = shutil.copy2

        def copy2(source, destination, *args, **kwargs):
            if "sides" in Path(destination).parts:
                raise Cancelled("a cancellation arrives as an exception in the copying thread")
            return real_copy(source, destination, *args, **kwargs)
        with patch.object(effort.shutil, "copy2", side_effect=copy2):
            with self.assertRaises(Cancelled):
                self.measure(runs=1)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.measure(runs=1)["status"], "measured")
        self.assertEqual(effort._files(self.study / "sides/original/source"), effort._files(self.original))


class WorkspaceControlTests(EffortScenario):
    """What a run's workspace may hold: its inventory, its control files and its declared artifacts."""

    def test_control_inputs_cannot_follow_solver_symlink(self):
        workspace = self.base / "standalone"
        workspace.mkdir()
        outside = self.base / "outside"
        outside.mkdir()
        (workspace / ".task-effort").symlink_to(outside, target_is_directory=True)
        with self.assertRaises(effort.BenchmarkIntegrityError):
            effort._write_inputs(workspace, [{"path": "test.py", "content": "pass"}], "checks")
        self.assertEqual(list(outside.iterdir()), [])

    def test_actual_venv_is_allowed_but_controls_and_declared_artifacts_stay_guarded(self):
        root = self.base / "guard-workspace"
        root.mkdir()
        effort._write_inputs(root, [{"path": "input.txt", "content": "frozen"}], "inputs")
        before = effort._control_files(root)
        env = root / ".task-effort/artifacts/environment"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(env)
        check = subprocess.run([str(env / "bin/python"), "-c", "import sys; assert sys.prefix != sys.base_prefix"], capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(effort._control_files(root), before)
        answer = root / ".task-effort/answers/result.json"
        answer.parent.mkdir()
        answer.write_text('{"result":1}')
        payload = {"artifacts": [".task-effort/answers/result.json"]}
        self.assertTrue(effort._safe_references(root, payload))
        recorded = effort._artifact_hashes(root, payload)
        answer.write_text('{"result":2}')
        self.assertNotEqual(effort._artifact_hashes(root, payload), recorded)
        answer.unlink()
        answer.symlink_to(env / "pyvenv.cfg")
        self.assertFalse(effort._safe_references(root, payload))
        (root / ".task-effort/checks").symlink_to(root / ".task-effort/answers", target_is_directory=True)
        with self.assertRaises(effort.BenchmarkIntegrityError):
            effort._control_files(root)

    def test_frozen_ignore_policy_cannot_hide_tracked_tests_or_new_source(self):
        self.commit_original()
        (self.original / ".gitignore").write_text("generated/\nmodel/configs\ntests/\n")
        (self.original / "tests").mkdir()
        (self.original / "tests/test_core.py").write_text("assert True\n")
        git(self.original, "add", "-f", ".gitignore", "tests/test_core.py")
        source = self.base / "snapshot"
        manifest = effort._snapshot(self.original, source)
        workspace = self.base / "inventory"
        effort._copy_snapshot(source, workspace, manifest)
        (workspace / "generated").mkdir()
        (workspace / "generated/ignored.py").write_text("pass\n")
        (workspace / "model").mkdir()
        (workspace / "model/configs").symlink_to(workspace / "generated", target_is_directory=True)
        self.assertEqual(effort._task_files(workspace, manifest["files"], source), manifest["files"])
        (workspace / ".gitignore").write_text("*\n")
        (workspace / "new.py").write_text("important = True\n")
        (workspace / "tests/test_core.py").write_text("assert False\n")
        observed = effort._task_files(workspace, manifest["files"], source)
        self.assertIn("new.py", observed)
        self.assertNotEqual(observed["tests/test_core.py"], manifest["files"]["tests/test_core.py"])
        (workspace / "model/configs").unlink()
        (workspace / "model/configs").symlink_to(self.base, target_is_directory=True)
        with self.assertRaises(ValueError):
            effort._task_files(workspace, manifest["files"], source)


class JudgeEvidenceTests(EffortScenario):
    """A judge's pass needs correctly formed launcher runs; its own failing runs fail it."""

    def test_passing_judge_with_unprovable_check_commands_is_unverified(self):
        # A passing verdict without proof of executed checks is missing evidence, never a confirmed
        # task failure: the run is no measurement.
        forms = {"cd_prefix": "bash -lc 'cd {root} && " + CHECK + "'",
                 "timeout": "timeout 300 " + CHECK,
                 "pipe": "bash -lc '" + CHECK + " | tail -5'",
                 "over_200_commands": None, "no_command": ""}
        for number, (name, template) in enumerate(forms.items(), 1):
            with self.subTest(form=name):
                def change(role, workspace, run_dir, receipt, template=template):
                    if role == "judge":
                        evidence = receipt["command_evidence"]
                        if template is None:
                            evidence["commands_complete"] = False
                        elif not template:
                            evidence.update(successful_commands=0, commands=[])
                        else:
                            evidence["commands"][0]["command"] = template.format(root=workspace)
                with self.wrapped(change):
                    record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("unverified", "acceptance_evidence_unconfirmed"))
                self.assertEqual(outcome(record), "no_verdict")

    def test_failing_judge_without_a_launcher_run_on_record_is_unverified(self):
        # Before: the judge's failed verdict alone was a confirmed failure, even
        # with no correctly formed run of the check on its record.
        self.judge = lambda call: FAILED
        for number, (name, command, code) in enumerate((("wrapped", "timeout 300 " + CHECK, 1), ("missing", None, 1),
                                                        ("unstarted", CHECK, 78)), 1):
            with self.subTest(form=name):
                def change(role, workspace, run_dir, receipt, command=command, code=code):
                    evidence = receipt["command_evidence"]
                    if role == "judge" and command is None:
                        evidence["commands"] = []
                    elif role == "judge":
                        evidence["commands"][0].update(command=command, exit_code=code)
                with self.wrapped(change):
                    record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("unverified", "acceptance_evidence_unconfirmed"))
                self.assertEqual(outcome(record), "no_verdict")

    def test_the_launcher_run_on_the_judges_record_decides_whatever_the_judge_says(self):
        # The second review: a judge that answered "blocked" after its own run of the check had failed
        # left a run without a verdict, which was made again, and the side's completion rate read N of N.
        # A check that ran and did not pass is a failure of the solution; a blocked judge whose checks
        # all passed has a completed run; with no run that decides, a blocked judge decides nothing.
        blocked = {"result": {"status": "blocked", "blocker": "data", "reason": "Could not be run to a result"}}
        cases = (("blocked, the check failed", blocked, CHECK, 1, ("failed", "acceptance_checks_failed"), "not_completed"),
                 ("blocked, the check ran out of time", blocked, CHECK, 124, ("failed", "acceptance_checks_failed"),
                  "not_completed"),
                 ("blocked, the check passed", blocked, CHECK, 0, ("passed", "independent_checks_passed"), "completed"),
                 ("blocked, the check could not be started", blocked, CHECK, 78,
                  ("blocked", "task_environment_unavailable"), "no_verdict"),
                 ("blocked, the interpreter was not found", blocked, CHECK, 127,
                  ("blocked", "task_environment_unavailable"), "no_verdict"),
                 ("blocked, no run on record", blocked, None, 0, ("blocked", "task_environment_unavailable"), "no_verdict"),
                 ("failed, the check passed", FAILED, CHECK, 0, ("failed", "grader_failed_run"), "not_completed"),
                 ("failed, the check failed", FAILED, CHECK, 1, ("failed", "acceptance_checks_failed"), "not_completed"),
                 ("passed, the check failed", {}, CHECK, 1, ("failed", "acceptance_command_failed"), "not_completed"),
                 ("no answer, the check failed", {"status": "timeout"}, CHECK, 1, ("failed", "acceptance_checks_failed"),
                  "not_completed"),
                 ("no answer, the check passed", {"status": "timeout"}, CHECK, 0,
                  ("unverified", "judge_execution_unavailable"), "no_verdict"))
        for number, (name, answer, command, code, ended, counts) in enumerate(cases, 1):
            with self.subTest(case=name):
                self.judge = lambda call, answer=answer: answer

                def change(role, workspace, run_dir, receipt, command=command, code=code):
                    evidence = receipt["command_evidence"]
                    if role == "judge" and command is None:
                        evidence.update(successful_commands=0, commands=[])
                    elif role == "judge":
                        evidence["commands"][0].update(command=command, exit_code=code)
                with self.wrapped(change):
                    record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"], outcome(record)), (*ended, counts))

    def test_passing_judge_whose_own_launcher_run_failed_is_a_failure(self):
        def change(role, workspace, run_dir, receipt):
            if role == "judge":
                receipt["command_evidence"]["commands"][0]["exit_code"] = 1
        with self.wrapped(change):
            record = self.one_run()
        self.assertEqual((record["status"], record["reason"]), ("failed", "acceptance_command_failed"))
        self.assertEqual(outcome(record), "not_completed")

    def test_launcher_runs_are_classified_per_frozen_check(self):
        root = self.base / "runs"
        root.mkdir()
        effort._write_inputs(root, [{"path": "acceptance.py", "content": effort._acceptance_launcher()}], "runner")
        files = [{"path": "a.py"}, {"path": "b.py"}]

        def classified(*runs, complete=True):
            commands = [{"command": command.replace("CHECK", ".task-effort/checks/" + name), "exit_code": code}
                        for name, code, command in runs]
            return effort._check_runs({"command_evidence": {"commands_complete": complete, "commands": commands}},
                                      files, root)
        launch = "python -I -B .task-effort/runner/acceptance.py CHECK"
        cases = {"passed": [("a.py", 0, launch), ("b.py", 0, launch)],
                 # A first run without the workspace venv failed; a correct rerun passed.
                 "passed_after_rerun": [("a.py", 1, launch), ("a.py", 0, ".venv/bin/" + launch), ("b.py", 0, launch)],
                 "failed": [("a.py", 0, launch), ("b.py", 1, launch)],
                 "failed_once_more": [("a.py", 1, launch), ("b.py", 0, launch), ("a.py", 2, launch)],
                 # Wrapped or missing runs are no evidence either way.
                 "unconfirmed_wrapper": [("a.py", 0, launch), ("b.py", 1, "timeout 9 " + launch)],
                 "unconfirmed_missing": [("a.py", 0, launch)],
                 # The system Python lacked the venv's dependencies; activating .venv passed.
                 "passed_after_activation": [("a.py", 1, launch), ("a.py", 0, "bash -lc '. .venv/bin/activate && " + launch + "'"),
                                             ("b.py", 0, "source ./.venv/bin/activate && " + launch)],
                 # Only the workspace .venv, and only before the frozen launcher, counts.
                 "failed_other_activation": [("a.py", 1, launch), ("a.py", 0, ". /tmp/other/bin/activate && " + launch),
                                             ("b.py", 0, launch)],
                 "unconfirmed_activated_pytest": [("a.py", 0, launch), ("b.py", 0, ". .venv/bin/activate && pytest CHECK")]}
        expected = {"passed": "passed", "passed_after_rerun": "passed", "failed": "failed",
                    "failed_once_more": "failed", "unconfirmed_wrapper": "unconfirmed", "unconfirmed_missing": "unconfirmed",
                    "passed_after_activation": "passed", "failed_other_activation": "failed",
                    "unconfirmed_activated_pytest": "unconfirmed"}
        for name, runs in cases.items():
            with self.subTest(case=name):
                self.assertEqual(classified(*runs), expected[name])
        # A bounded record may omit the successful rerun of a failed check.
        self.assertEqual(classified(*cases["failed"], complete=False), "unconfirmed")
        self.assertFalse("passed" == effort._check_runs({"command_evidence": {"commands_complete": True, "commands": [
            {"command": launch.replace("CHECK", ".task-effort/checks/a.py"), "exit_code": 1}]}}, files[:1], root))

    def test_judge_commands_need_real_explicit_check_invocations(self):
        files = [{"path": "accept.py"}]
        effort._write_inputs(self.original, [{"path": "acceptance.py", "content": effort._acceptance_launcher()}], "runner")

        def record(command):
            return {"command_evidence": {"commands_complete": True, "commands": [{"command": command, "exit_code": 0}]}}
        for command in ("echo .task-effort/checks/accept.py", "python --version .task-effort/checks/accept.py",
                        "node --check .task-effort/checks/accept.py", "python -m pytest --collect-only .task-effort/checks/accept.py",
                        "python -O .task-effort/checks/accept.py", "python -B .task-effort/checks/accept.py",
                        "python -I -O .task-effort/runner/acceptance.py .task-effort/checks/accept.py",
                        "pytest .task-effort/checks/accept.py::only_passing_test",
                        "pytest -k only_passing_test .task-effort/checks/accept.py",
                        "python -c \"if False: import runpy; runpy.run_path('.task-effort/checks/accept.py')\""):
            self.assertFalse("passed" == effort._check_runs(record(command), files, self.original))
        for command in (CHECK, "/bin/bash -lc " + shlex.quote(CHECK)):
            self.assertTrue("passed" == effort._check_runs(record(command), files, self.original))

    def test_acceptance_launcher_rejects_real_false_success_commands(self):
        effort._write_inputs(self.original, [{"path": "acceptance.py", "content": effort._acceptance_launcher()}], "runner")
        effort._write_inputs(self.original, [
            {"path": "bad.py", "content": 'assert False, "must fail"\n'},
            {"path": "test_bad.py", "content": 'def test_bad():\n    assert False, "must fail"\n'},
            {"path": "main_bad.py", "content": 'if __name__ == "__main__":\n    assert False, "must fail"\n'},
            {"path": "early_exit.py", "content": 'import os\nos._exit(0)\nassert False\n'},
            {"path": "skipped.py", "content": 'if False: assert False\n'},
            {"path": "good.py", "content": 'from core import VALUE\nif __name__ == "__main__":\n    assert VALUE == 1\n'}], "checks")
        runner = ".task-effort/runner/acceptance.py"
        for check, args in (("bad.py", ["-O"]), ("test_bad.py", []),
                            ("main_bad.py", ["-c", "import runpy; runpy.run_path('.task-effort/checks/main_bad.py')"])):
            command = [sys.executable, *args]
            if "-c" not in args:
                command.append(".task-effort/checks/" + check)
            raw = subprocess.run(command, cwd=self.original, capture_output=True)
            self.assertEqual(raw.returncode, 0, raw.stderr)
            receipt = {"command_evidence": {"commands_complete": True, "commands": [
                {"command": shlex.join(command), "exit_code": raw.returncode}]}}
            self.assertFalse("passed" == effort._check_runs(receipt, [{"path": check}], self.original))
        for check in ("bad.py", "test_bad.py", "main_bad.py", "early_exit.py", "skipped.py"):
            observed = subprocess.run([sys.executable, "-I", "-B", runner, ".task-effort/checks/" + check],
                                      cwd=self.original, capture_output=True)
            self.assertNotEqual(observed.returncode, 0, check)
        optimized = subprocess.run([sys.executable, "-I", "-O", runner, ".task-effort/checks/good.py"],
                                   cwd=self.original, capture_output=True)
        self.assertNotEqual(optimized.returncode, 0)
        good = subprocess.run([sys.executable, "-I", "-B", runner, ".task-effort/checks/good.py"],
                              cwd=self.original, capture_output=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        # The launcher says that the check's code started, then how it ended.
        self.assertEqual([json.loads(line) for line in good.stdout.splitlines()],
                         [{"nanolize_acceptance": "started"}, {"nanolize_acceptance": "passed", "assertions": 1}])

    def test_changed_acceptance_launcher_cannot_supply_success_evidence(self):
        effort._write_inputs(self.original, [{"path": "acceptance.py", "content": "raise SystemExit(0)\n"}], "runner")
        receipt = {"command_evidence": {"commands_complete": True, "commands": [{"exit_code": 0,
            "command": "python -I -B .task-effort/runner/acceptance.py .task-effort/checks/bad.py"}]}}
        self.assertFalse("passed" == effort._check_runs(receipt, [{"path": "bad.py"}], self.original))

    def test_closed_environment_prefixes_preserve_exact_acceptance_proof(self):
        root = self.base / "acceptance-proof"
        root.mkdir()
        effort._write_inputs(root, [{"path": "acceptance.py", "content": effort._acceptance_launcher()}], "runner")
        canonical = "python -I -B .task-effort/runner/acceptance.py .task-effort/checks/check.py"

        def proof(command):
            return "passed" == effort._check_runs({"command_evidence": {"commands_complete": True,
                "commands": [{"command": command, "exit_code": 0}]}}, [{"path": "check.py"}], root)
        for prefix in ['OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 ',
                       'env VECLIB_MAXIMUM_THREADS=2 BLIS_NUM_THREADS=2 ',
                       'env TMPDIR="$PWD/.task-effort/scratch/tmp" PYTHONNOUSERSITE=1 ',
                       'env PATH="$PWD/.venv/bin:$PATH" TORCH_HOME="$PWD/.task-effort/cache/torch" ']:
            self.assertTrue(proof(prefix + canonical), prefix)
            self.assertTrue(proof("/bin/bash -lc " + shlex.quote(prefix + canonical)))
        for prefix in ['VECLIB_MAXIMUM_THREADS=0 ', 'BLIS_NUM_THREADS=1025 ', 'OMP_NUM_THREADS=-2 ',
                       'OMP_NUM_THREADS=2.0 ', 'OMP_NUM_THREADS=٢ ', 'OMP_NUM_THREADS=2 OMP_NUM_THREADS=3 ',
                       'PYTHONPATH=/tmp ', 'PYTHONOPTIMIZE=1 ', 'LD_PRELOAD=/tmp/preload.so ',
                       'env -i ', 'env --unset=PYTHONPATH ', 'OMP_NUM_THREADS=$(echo 2) ',
                       'echo ok; ', 'true && ', 'TMPDIR=/tmp ', 'TMPDIR="$PWD/.task-effort/../tmp" ']:
            self.assertFalse(proof(prefix + canonical), prefix)
        self.assertFalse(proof(canonical.replace("python ", "python_fake ")))
        self.assertFalse(proof("OMP_NUM_THREADS=2 " + canonical.replace("-I -B", "-I -O")))


class TestEditTests(EffortScenario):
    """Existing tests are restored to their frozen bytes, then the judge decides."""

    def watch(self, *watched, verdict=None):
        """Have every judge note which of the ``watched`` paths its workspace holds, then answer
        ``verdict`` (a pass unless given); the notes."""
        seen = []

        def judge(call):
            seen.append(sorted(name for name in watched if (Path(call["workspace"]) / name).exists()))
            return verdict
        self.judge = judge
        return seen

    def frozen_test(self):
        (self.original / "tests").mkdir()
        (self.original / "tests/test_core.py").write_text("assert True\n")

    def test_editing_an_existing_test_restores_it_and_the_judge_decides(self):
        self.assertIn("existing test", prompts.text("solver.prompt"))
        self.assertIn("existing test files", prompts.text("examiner.prompt"))
        # The files nanolize wrote for its own checks are no part of the project: with many scenario files in
        # the tree an examiner read and ran them and spent its whole session there (three sessions of two real jobs).
        self.assertIn("tests/nanolize_contracts/", prompts.text("examiner.prompt"))
        self.assertIn("Do not read or run them", prompts.text("examiner.prompt"))
        self.frozen_test()
        seen = []

        def solve(call):
            (Path(call["workspace"]) / "tests/test_core.py").write_text("assert True  # adjusted\n")
        self.solve = solve
        self.judge = lambda call: seen.append((Path(call["workspace"]) / "tests/test_core.py").read_text())
        for kind in ("modify", "understand"):
            with self.subTest(kind=kind):
                record = self.one_run(kind)
                self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))
                self.assertEqual(record["tests_restored"], ["tests/test_core.py"])
                self.assertIn("judge", record)
                saved = json.loads((self.run_dir / "changes.json").read_text())
                self.assertIn("tests/test_core.py", {item["path"] for item in saved["files"]})
        self.assertEqual(seen, ["assert True\n", "assert True\n"])

    def test_tests_added_outside_modify_tasks_are_removed_and_the_judge_decides(self):
        # A diagnose solver's reproduction test and conftest: removed before the
        # judge, recorded, kept in the saved changes; the verdict stands either way.
        added = ["conftest.py", "tests/test_repro.py"]
        for prompt in ("solver", "examiner"):
            self.assertIn("Outside modify tasks", prompts.text(prompt + ".prompt"))

        def add_tests(call):
            workspace = Path(call["workspace"])
            (workspace / "tests").mkdir(exist_ok=True)
            (workspace / "tests/test_repro.py").write_text("assert False, 'reproduces the defect'\n")
            (workspace / "conftest.py").write_text("collect_ignore = []\n")
        self.solve = add_tests
        seen = self.watch(*added)
        record = self.one_run("diagnose")
        self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))
        self.assertEqual(record["tests_removed"], added)
        self.assertNotIn("tests_restored", record)
        saved = json.loads((self.run_dir / "changes.json").read_text())
        self.assertTrue(set(added) <= {item["path"] for item in saved["files"]})
        seen_failed = self.watch(*added, verdict=FAILED)
        record = self.one_run("diagnose", 2)
        self.assertEqual((record["status"], record["reason"]), ("failed", "acceptance_checks_failed"))
        self.assertEqual(record["tests_removed"], added)
        # No judge saw the added tests: the one that passed the run and the one that failed it.
        self.assertEqual(seen + seen_failed, [[], []])

    def test_declared_test_artifact_outside_modify_tasks_stays_a_deliverable(self):
        def add_declared(call):
            workspace = Path(call["workspace"])
            (workspace / "tests").mkdir(exist_ok=True)
            (workspace / "tests/test_repro.py").write_text("assert True\n")
            return {"result": {"artifacts": ["tests/test_repro.py"]}}
        self.solve = add_declared
        seen = self.watch("tests/test_repro.py")
        record = self.one_run("diagnose")
        self.assertEqual(record["status"], "passed")
        self.assertNotIn("tests_removed", record)
        self.assertEqual(seen, [["tests/test_repro.py"]])

    def test_new_source_outside_modify_tasks_still_fails(self):
        for number, name in enumerate(("helper.py", "requirements-extra.txt"), 1):
            with self.subTest(file=name):
                def solve(call, name=name):
                    workspace = Path(call["workspace"])
                    (workspace / name).write_text("HELPER = 1\n")
                    (workspace / "tests").mkdir(exist_ok=True)
                    (workspace / "tests/test_helper.py").write_text("assert True\n")
                self.solve = solve
                record = self.one_run("diagnose", number)
                self.assertEqual((record["status"], record["reason"]), ("failed", "unexpected_source_edit"))
                self.assertNotIn("judge", record)
                self.assertNotIn("tests_removed", record)

    def test_tests_added_in_modify_tasks_are_kept(self):
        def add_test(call):
            workspace = Path(call["workspace"])
            (workspace / "tests").mkdir(exist_ok=True)
            (workspace / "tests/test_feature.py").write_text("assert True\n")
        self.solve = add_test
        seen = self.watch("tests/test_feature.py")
        record = self.one_run("modify")
        self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))
        self.assertNotIn("tests_removed", record)
        self.assertEqual(seen, [["tests/test_feature.py"]])

    def test_wrong_implementation_still_fails_after_a_test_edit(self):
        self.frozen_test()

        def solve(call):
            (Path(call["workspace"]) / "tests/test_core.py").unlink()
        self.solve, self.judge = solve, lambda call: FAILED
        record = self.one_run()
        self.assertEqual((record["status"], record["reason"]), ("failed", "acceptance_checks_failed"))
        self.assertEqual(record["tests_restored"], ["tests/test_core.py"])
        self.assertEqual(outcome(record), "not_completed")


class SolverAnswerTests(EffortScenario):
    """What a solver's answer and its changes make of its run before any judge is asked."""

    def test_a_solver_that_cites_files_of_the_task_still_has_its_run_judged(self):
        # python-dotenv: an original run that changed the source as asked also cited the probe it had written in
        # .task-effort/scratch, the run was invalid_task_evidence and the job had no task baseline.
        cited = [{"path": "core.py", "line": 1}, {"path": ".task-effort/scratch/probe.py", "line": 1},
                 {"path": ".task-effort/inputs/input.txt", "line": 1}]

        def solve(call):
            scratch = Path(call["workspace"]) / ".task-effort/scratch"
            scratch.mkdir(parents=True, exist_ok=True)
            (scratch / "probe.py").write_text("print(7)\n")
            return {"result": {"source_references": list(self.cited)}}
        self.solve, self.cited = solve, cited
        for kind in TASK_TYPES:
            record = self.one_run(kind)
            self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"), kind)
            # The record keeps what the solver returned; the judge is handed the project's file only.
            self.assertEqual(record["solver"]["result"]["source_references"], cited)
        judged = [call["payload"]["solver_submission"]["source_references"] for call in self.roles("judge")]
        self.assertEqual(judged, [[{"path": "core.py", "line": 1}]] * len(TASK_TYPES))
        # A solver whose only evidence is its own probe has none: the task that needs evidence fails as before.
        # (That a reference to the hidden checks or the runner stays invalid is tested with the rule itself.)
        self.cited = [{"path": ".task-effort/scratch/probe.py", "line": 1}]
        invalid = {kind for kind in TASK_TYPES if self.one_run(kind, 2)["reason"] == "invalid_task_evidence"}
        self.assertEqual(invalid, {"understand"})

    def test_a_solver_that_reports_a_blocker_ends_its_run_blocked_and_no_judge_is_asked(self):
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "resource"}}
        record = self.one_run()
        self.assertEqual((record["status"], record["reason"], record["complete"]),
                         ("blocked", "task_environment_unavailable", True))
        self.assertEqual([call["role"] for call in self.calls], ["solver"])
        # The second review: a solver that gave up this way was no verdict, was made again, and left the
        # completion rate. It had its session and did not do the task: the run is not completed.
        self.assertEqual((outcome(record), reason(record)), ("not_completed", "solver_gave_up"))
        # Only a session whose record shows that it could not work at all says nothing of the task: no
        # command and no tool call of it succeeded.
        refused = {"command_count": 1, "successful_commands": 0, "failed_commands": 1, "commands_complete": True, "commands": [
            {"id": "1", "exit_code": 1, "command": "ls"}]}
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "resource"}, "commands": refused}
        record = self.one_run(number=2)
        self.assertEqual((outcome(record), reason(record)), ("no_verdict", "solver_blocked_resource"))
        # A tool call that succeeded is such evidence where the runner names its tool calls (the Claude role adapter).
        self.solve = lambda call: {"result": {"status": "blocked", "blocker": "resource"}, "commands": refused, "events": [
            {"type": "nanolize.tool", "schema_version": 1, "tool": "Read", "ok": True},
            {"type": "nanolize.tool", "schema_version": 1, "tool": "Write", "ok": False}]}
        record = self.one_run(number=3)
        self.assertEqual((record["tools"], outcome(record), reason(record)),
                         ({"solver": {"calls": 2, "succeeded": 1}}, "not_completed", "solver_gave_up"))

    def unchanged(self, call):
        """Undo the stand-in solver's change of the source: the workspace's root."""
        root = Path(call["workspace"])
        (root / "core.py").write_bytes((self.original / "core.py").read_bytes())
        return root

    def test_modify_rejects_noop_tests_only_and_generated_outputs_only(self):
        def submit_without_implementation(call, value):
            root = self.unchanged(call)
            if value == "test_only":
                (root / "test_feature.py").write_text("assert True\n")
            elif value == "test_config_only":
                (root / "pytest.ini").write_text("[pytest]\naddopts=-q\n")
            elif value == "task_output_only":
                output = root / ".task-effort/outputs/result.py"
                output.parent.mkdir()
                output.write_text("ANSWER = 2\n")
        for number, value in enumerate(("noop", "test_only", "test_config_only", "task_output_only"), 1):
            with self.subTest(value=value):
                self.solve = lambda call, value=value: submit_without_implementation(call, value)
                start = len(self.calls)
                record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("failed", "implementation_change_required"))
                self.assertEqual(len(self.calls) - start, 1)

    def test_modify_allows_dependency_or_source_classified_runtime_config_change(self):
        def change_implementation(call, value):
            if value == "declared_existing_source":
                return {"result": {"artifacts": ["core.py"]}}
            root = self.unchanged(call)
            if value == "declared_new_module":
                module = root / "package/exporter.py"
                module.parent.mkdir()
                module.write_text("def export(value):\n    return str(value)\n")
                return {"result": {"artifacts": ["package/exporter.py"]}}
            name = "requirements.txt" if value == "dependency" else "runtime_config.py"
            (root / name).write_text("example-package==1\n" if value == "dependency" else "FEATURE_ENABLED = True\n")
        for number, value in enumerate(("dependency", "runtime_config", "declared_existing_source", "declared_new_module"), 1):
            with self.subTest(value=value):
                self.solve = lambda call, value=value: change_implementation(call, value)
                record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))


class SealedRunTests(EffortScenario):
    """A sealed run is returned as it is, and only for the inputs it was made on."""

    def test_a_saved_run_is_not_made_again_and_stands_only_for_its_binding_and_its_snapshot(self):
        record = self.one_run()
        self.assertEqual(self.one_run(), record)
        self.assertEqual([call["role"] for call in self.calls], ["solver", "judge"])  # asked again: no agent
        source, manifest = self.snapshot()
        task = tasks("modify", kind="modify")["tasks"][0]
        with self.assertRaisesRegex(effort.BenchmarkIntegrityError, "belongs to different inputs"):
            effort.measure_run(task, self.run_dir, {**record["binding"], "run": 7}, source, manifest, self.config,
                               self.ledger, [])
        saved = self.run_dir / "record.json"
        saved.write_text(json.dumps({**record, "status": "failed"}))  # changed, and not sealed again
        with self.assertRaisesRegex(effort.BenchmarkIntegrityError, "Frozen task evidence has changed"):
            self.one_run()
        (source / "core.py").write_text("VALUE = 0\n")  # the frozen source every run starts from
        with self.assertRaisesRegex(effort.BenchmarkIntegrityError, "source snapshot changed"):
            self.one_run(number=2)
        self.assertEqual(len(self.calls), 2)

    def test_a_stop_from_the_guard_propagates_before_any_call_and_changes_nothing(self):
        class Cancelled(RuntimeError):
            pass

        def guard():
            raise Cancelled("cancel")
        with self.assertRaises(Cancelled):
            self.one_run(guard=guard)
        self.assertEqual(self.calls, [])
        self.assertFalse(self.run_dir.exists())
        self.assertEqual((self.original / "core.py").read_text(), "VALUE = 1\n# the original\n")


class OutageTests(EffortScenario):
    """A run whose agent could not run is made once more at once; any other outcome is sealed."""

    def test_a_judge_that_could_not_run_has_its_run_made_again_at_once(self):
        # Before: one rate-limited call sealed an unverified run that nothing made again. (A solver's
        # outage: test_effort_study.)
        with self.wrapped(outage("judge")):
            record = self.one_run()
        self.assertEqual((record["status"], record["reason"]), ("passed", "independent_checks_passed"))
        self.assertEqual([call["role"] for call in self.calls], ["solver", "judge", "solver", "judge"])
        self.assertEqual(len(list(self.run_dir.parent.glob("1-interrupted-*"))), 1)
        # The measurement's usage is its own solver session's (a judge's outage doubled it once);
        # the calls of the run that was set aside stay billed.
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        self.assertNotIn("solver_invocations", record["solver"])
        self.assertEqual((self.billed("solver"), self.billed("judge")), (2020, 200))
        calls = effort._read_sealed(self.study / "usage.json")["calls"].values()
        self.assertEqual(sum(call["status"] == "failed" and call["role"] == "judge" for call in calls), 1)

    def test_a_first_call_that_failed_without_usage_is_made_again(self):
        for role in ("examiner", "solver"):
            with self.subTest(role=role):
                self.study = self.base / ("study-" + role)
                self.calls.clear()
                with self.wrapped(outage(role, usage=False)):
                    # The examiner is the usage record's first call when it designs the tasks, else
                    # the first solver is.
                    result = self.measure(runs=1, **({"tasks": None} if role == "examiner" else {}))
                # Before: unverified, usage_unavailable, and no call was made again.
                self.assertEqual((result["status"], result["stops"]), ("measured", []))
                self.assertEqual(len(self.roles(role)), 2)

    def test_an_adapter_that_reports_no_usage_still_stops_after_the_run_is_made_again(self):
        self.solve = lambda call: {"usage": dict(UNAVAILABLE)}
        with self.wrapped(outage("solver", usage=False)):
            result = self.measure(runs=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["usage_unavailable"])
        self.assertEqual([call["role"] for call in self.calls], ["solver", "solver"])  # made again, then no judge

    def test_a_timeout_or_unusable_answer_is_sealed_not_made_again(self):
        # Before: each of these deterministic outcomes stopped the job on every resume.
        for number, (role, status) in enumerate((("solver", "timeout"), ("solver", "output_limit"), ("judge", "timeout"),
                                                 ("judge", "invalid_result")), 1):
            with self.subTest(role=role, status=status):
                self.calls.clear()

                def change(kind, workspace, run_dir, receipt, role=role, status=status):
                    if kind == role:
                        receipt.update(status=status, result=None)
                with self.wrapped(change):
                    record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"], record["complete"]),
                                 ("unverified", role + "_execution_unavailable", True))
                self.assertEqual(len(self.roles(role)), 1)
                # A solver that ran into its limit did not complete the task; a judge that did says nothing of it.
                self.assertEqual(outcome(record), "not_completed" if role == "solver" else "no_verdict")

    def test_an_examiner_without_a_usable_answer_is_not_asked_again(self):
        def change(role, workspace, run_dir, receipt):
            if role == "examiner":
                receipt.update(status="invalid_result", result=None)
        with self.wrapped(change):
            result = self.measure(tasks=None, runs=1)
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["examiner_unavailable"])
        self.assertEqual([call["role"] for call in self.calls], ["examiner"])

    def test_a_call_whose_processes_are_not_released_seals_its_run_and_keeps_the_workspace(self):
        # Such a run could not be made again while its processes may live, so it is no outage to repeat.
        for number, status in enumerate(("completed", "failed"), 1):
            with self.subTest(status=status):
                self.calls.clear()

                def change(role, workspace, run_dir, receipt, status=status):
                    receipt.update(status=status, cleanup={"state": "cleanup_pending"})
                with self.wrapped(change):
                    record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"], record["complete"]),
                                 ("unverified", "solver_execution_unavailable", True))
                self.assertEqual([call["role"] for call in self.calls], ["solver"])
                self.assertTrue(record["workspace_retained"])
                retained = Path((self.run_dir / "workspace-root").read_text()) / "workspace"
                self.assertTrue(retained.is_dir(), "the run records where its workspace stays")


class InterruptedRunTests(EffortScenario):
    """A run that was begun and not sealed is metered, set aside and made again; what it paid stays billed."""

    class Cancelled(RuntimeError):
        pass

    def test_interrupted_run_is_made_again_and_its_solver_call_stays_billed(self):
        pending = {"stop": True}

        def change(role, workspace, run_dir, receipt):
            if role == "solver" and pending["stop"]:
                pending["stop"] = False
                raise self.Cancelled("after a metered solver call")
        with self.wrapped(change):
            with self.assertRaises(self.Cancelled):
                self.one_run()
            record = self.one_run()
        self.assertEqual(record["status"], "passed")
        self.assertEqual(len(list(self.run_dir.parent.glob("1-interrupted-*"))), 1)
        self.assertEqual(list(effort._workspace_base().iterdir()), [], "the interrupted run left no workspace")
        # The interrupted call stays billed, but it is no part of the measurement: that is the
        # usage of the run's own solver session.
        self.assertNotIn("solver_invocations", record["solver"])
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        self.assertEqual(self.billed("solver"), 2020)

    def test_a_run_interrupted_while_judging_keeps_only_its_final_solver_cost(self):
        pending = {"cancel": True}

        def change(role, workspace, run_dir, receipt):
            if role == "judge" and pending["cancel"]:
                pending["cancel"] = False
                receipt.update(status="cancelled", result=None, usage={"status": "partial", "total_tokens": 50})
                (run_dir / "run.json").write_text(json.dumps(receipt))  # run_agent saves this receipt, then re-raises
                raise self.Cancelled("the owner cancelled while judging")
        with self.wrapped(change):
            with self.assertRaises(self.Cancelled):
                self.one_run()
            record = self.one_run()
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        self.assertNotIn("solver_invocations", record["solver"])
        self.assertEqual((self.billed("solver"), self.billed("judge")), (2020, 150))  # Both calls stay billed.


@unittest.skipUnless(sys.platform.startswith("linux"), "Process leases need Linux /proc")
class HardKillRecoveryTests(EffortScenario):
    """A run whose leased processes all exited is made again after a hard kill."""

    def identity(self, *, alive):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        identity = process_identity(process.pid)
        if alive:
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
        else:
            process.kill()
            process.wait()
        return identity

    @staticmethod
    def abandon(run_dir, role, identity, usage=True):
        """Leave what a SIGKILLed coordinator leaves: request, lease and events, no run.json. Without
        ``usage`` the events say that a turn started and nothing more."""
        run_dir.mkdir(parents=True)
        (run_dir / "request.json").write_text(json.dumps({"schema_version": 1, "invocation_id": "abandoned",
            "role": role, "synthetic": True, "max_output_bytes": 1 << 20, "settings": {"model_pinned": True}}))
        (run_dir / "processes.json").write_text(json.dumps({"invocation_id": "abandoned",
            "supervisor": identity, "processes": [identity]}))
        (run_dir / "stdout.ndjson").write_text(json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 290, "output_tokens": 10}} if usage else {"type": "turn.started"}) + "\n")

    def killed_once(self, role, identity, usage=True):
        pending = {"kill": True}

        def runner(kind, workspace, prompt, schema, run_dir, **named):
            if kind == role and pending["kill"]:
                pending["kill"] = False
                self.abandon(Path(run_dir), role, identity, usage)
                raise KeyboardInterrupt  # Nothing after this point runs in the coordinator.
            return self.agent(kind, workspace, prompt, schema, run_dir, **named)
        return patch.object(effort.effort_runner, "run_agent", side_effect=runner)

    def test_hard_killed_solver_is_recovered_metered_and_rerun(self):
        with self.killed_once("solver", self.identity(alive=False)):
            with self.assertRaises(KeyboardInterrupt):
                self.one_run()
            record = self.one_run()
        self.assertEqual(record["status"], "passed")
        interrupted = list(self.run_dir.parent.glob("1-interrupted-*"))
        self.assertEqual(len(interrupted), 1)
        recovered = json.loads((interrupted[0] / "solver/run.json").read_text())
        self.assertEqual((recovered["status"], recovered["recovered"]), ("interrupted", True))
        self.assertEqual(recovered["cleanup"]["state"], "released")
        self.assertEqual(recovered["usage"]["total_tokens"], 300)
        self.assertEqual(self.billed("solver"), 300 + 1010)  # The killed call stays billed.
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        self.assertEqual(list(effort._workspace_base().iterdir()), [], "the killed run's workspace went with it")

    def test_hard_killed_examiner_is_recovered_and_redone(self):
        with self.killed_once("examiner", self.identity(alive=False)):
            with self.assertRaises(KeyboardInterrupt):
                self.measure(tasks=None, runs=1)
            result = self.measure(tasks=None, runs=1)
        self.assertEqual(result["status"], "measured")
        recovered = [json.loads(path.read_text()) for path in (self.study / "design").glob("*/run.json")]
        self.assertEqual(sorted(item["status"] for item in recovered), ["completed", "interrupted"])
        self.assertEqual(result["report"]["cost"]["examiner_tokens"], 300 + 100)

    def test_a_live_leased_process_still_blocks_resumption(self):
        with self.killed_once("solver", self.identity(alive=True)):
            with self.assertRaises(KeyboardInterrupt):
                self.one_run()
        # No changed evidence: a resume waits for the process (before: a BenchmarkIntegrityError).
        with self.assertRaisesRegex(effort.TaskProcessesRunning, "released before resuming"):
            self.one_run()
        self.assertEqual(self.calls, [])

    def test_a_first_call_killed_without_usage_is_made_again(self):
        # A first call killed before it reported any usage is charged as an outage is, so the
        # measurement that comes after it can make it again.
        for role in ("examiner", "solver"):
            with self.subTest(role=role):
                self.study = self.base / ("study-" + role)
                options = {"tasks": None} if role == "examiner" else {}
                with self.killed_once(role, self.identity(alive=False), usage=False):
                    with self.assertRaises(KeyboardInterrupt):
                        self.measure(runs=1, **options)
                    result = self.measure(runs=1, **options)
                # Before: unverified, usage_unavailable, and the killed call was never run again.
                self.assertEqual((result["status"], result["stops"]), ("measured", []))
                calls = effort._read_sealed(self.study / "usage.json")["calls"].values()
                self.assertEqual(sorted(call["status"] for call in calls if call["role"] == role),
                                 ["completed", "interrupted"])  # the killed call stays on the record


class SingleRunFaultTests(EffortScenario):
    """One workspace's fault becomes that run's outcome, with its receipts."""

    def assert_unverified_run(self, record, reason, *, solver_status="completed"):
        self.assertEqual((record["status"], record["reason"], record["complete"]), ("unverified", reason, True))
        self.assertEqual(record["solver"]["status"], solver_status)
        self.assertEqual(outcome(record), "no_verdict")

    def test_a_solvers_link_out_of_the_workspace_is_a_run_that_is_not_completed(self):
        # The third review: what a solver left in its workspace sealed the run "no verdict" although the
        # solution was wrong, and the run was made again. A leftover of the solver's never buys that.
        def solve(call):
            workspace = Path(call["workspace"])
            (workspace / "env/bin").mkdir(parents=True)
            (workspace / "env/bin/python").symlink_to(sys.executable)
        self.solve = solve
        record = self.one_run()
        self.assertEqual((record["status"], record["reason"], record["complete"], outcome(record)),
                         ("failed", "workspace_leftover", True, "not_completed"))
        self.assertRegex(record["detail"], "^The solver left its workspace in a state that cannot be graded: the link "
                                           "'env/bin/python' leads out of the workspace")
        self.assertFalse((self.run_dir / "execution-error.json").exists())  # no fault of the machine
        self.assertEqual([call["role"] for call in self.calls], ["solver"])  # nothing is graded through such a link
        self.solve = lambda call: {}
        self.assertEqual(self.one_run(number=2)["status"], "passed")  # the other runs keep their evidence

    def test_what_a_solver_leaves_in_its_workspace_never_buys_a_run_without_a_verdict(self):
        # The third review's probe: beside a wrong solution, a link that leads nowhere, a link out of the
        # workspace, a named pipe, a directory or a file without permissions, a name that is no UTF-8 and a
        # control directory closed to writing each ended "no verdict (task_inventory_unavailable)".
        def left(leave):
            def solve(call):
                leave(Path(call["workspace"]))
            return solve
        graded, ungraded = ("failed", "acceptance_checks_failed"), ("failed", "workspace_leftover")
        cases = [("a link that leads nowhere", lambda root: os.symlink("nothing-here", root / "dangling"), graded, "passed"),
                 ("a link to a directory of the workspace", lambda root: ((root / "pkg").mkdir(), os.symlink("pkg", root / "alias")),
                  graded, "passed"),
                 ("a link to a file of the workspace", lambda root: os.symlink("core.py", root / "alias.py"), graded, "passed"),
                 ("a link to a directory outside", lambda root: os.symlink("/usr/lib", root / "libs"), ungraded, "failed"),
                 ("a named pipe", lambda root: os.mkfifo(root / "pipe"), ungraded, "failed"),
                 ("a control directory closed to writing", lambda root: os.chmod(root / ".task-effort", 0o555), ungraded, "failed")]
        if os.geteuid() != 0:  # permissions bind no superuser
            cases += [("a directory without permissions", lambda root: ((root / "closed").mkdir(), os.chmod(root / "closed", 0)),
                       ungraded, "failed"),
                      ("a file without permissions", lambda root: ((root / "closed.txt").write_text("x"),
                                                                    os.chmod(root / "closed.txt", 0)), ungraded, "failed")]
        else:
            cases = [case for case in cases if case[0] != "a control directory closed to writing"]
        number = 0
        for name, leave, wrong, right in cases:
            with self.subTest(leftover=name):
                self.solve = left(leave)
                self.judge = lambda call: FAILED  # the solution is wrong: a check fails
                number += 1
                record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"], outcome(record)), (*wrong, "not_completed"))
                self.judge = lambda call: {}  # the solution is right: only what can be graded safely is
                number += 1
                record = self.one_run(number=number)
                self.assertEqual(record["status"], right, record.get("detail"))
                self.assertNotEqual(outcome(record), "no_verdict")
        self.assertEqual(list((self.base / "cache/nanolize/task-workspaces").iterdir()), [])  # no workspace stays

    def test_a_test_directory_a_solver_made_a_link_of_is_a_run_that_is_not_completed(self):
        # The frozen tests cannot be put back through a link: the solver's doing, and no fault of the machine.
        (self.original / "tests").mkdir()
        (self.original / "tests/test_core.py").write_text("assert True\n")

        def solve(call):
            workspace = Path(call["workspace"])
            shutil.rmtree(workspace / "tests")
            (workspace / "elsewhere").mkdir()
            os.symlink("elsewhere", workspace / "tests")
        self.solve = solve
        record = self.one_run()
        self.assertEqual((record["status"], record["reason"], outcome(record)), ("failed", "workspace_leftover", "not_completed"))
        self.assertIn("a directory above the test 'tests/test_core.py' was replaced by a link", record["detail"])

    def test_solver_virtual_environment_outside_dot_venv_is_not_inventoried(self):
        self.assertIn("only at .venv", prompts.text("solver.prompt"))

        def solve(call):  # Its interpreter links leave the workspace.
            venv.EnvBuilder(with_pip=False, symlinks=True).create(Path(call["workspace"]) / "env")
        self.solve = solve
        self.assertEqual(self.one_run()["status"], "passed")

    def test_more_files_than_the_inventory_takes_are_a_run_that_is_not_completed(self):
        def solve(call):
            for index in range(3):
                (Path(call["workspace"]) / f"generated-{index}.txt").write_text("x\n")
        self.solve = solve
        with patch.object(effort, "MAX_FILES", 3):
            record = self.one_run()
        # More files than the tool takes stock of are the solver's own: not completed, and no run again.
        self.assertEqual((record["status"], record["reason"], outcome(record)), ("failed", "workspace_leftover", "not_completed"))
        self.assertIn("the workspace holds more than the tool takes stock of (3 files, 256 MiB)", record["detail"])

    def test_supervisor_deadline_is_one_unverified_run_with_its_receipt(self):
        def change(role, workspace, run_dir, receipt):
            if role == "solver":
                receipt["status"] = "cancelled"  # run_agent saves this receipt, then re-raises.
                (run_dir / "run.json").write_text(json.dumps(receipt))
                raise TimeoutError("Task agent supervisor exceeded its cleanup deadline")
        with self.wrapped(change):
            record = self.one_run()
        self.assert_unverified_run(record, "solver_execution_unavailable", solver_status="cancelled")
        self.assertEqual(record["solver"]["usage"]["total_tokens"], 1010)
        # A raised workspace fault is no agent outage: the run is not made again.
        self.assertEqual([call["role"] for call in self.calls], ["solver"])

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root ignores directory permissions")
    def test_read_only_scratch_cannot_cost_a_passed_run_its_record(self):
        def solve(call):
            cache = Path(call["workspace"]) / ".task-effort/scratch/module-cache/pkg"
            cache.mkdir(parents=True)
            (cache / "mod.go").write_text("package pkg\n")
            cache.chmod(0o555)
            cache.parent.chmod(0o555)
        self.solve = solve
        record = self.one_run()
        self.assertEqual(record["status"], "passed")
        self.assertFalse(record["workspace_retained"])
        self.assertEqual(list(effort._workspace_base().iterdir()), [])

    def test_solver_tampering_with_task_controls_fails_only_its_run(self):
        tampering = {"changed_input": lambda root: (root / ".task-effort/inputs/input.txt").write_text("tampered"),
                     "link_in_inputs": lambda root: os.symlink("input.txt", root / ".task-effort/inputs/alias.txt"),
                     "directory_at_check_path": lambda root: (root / ".task-effort/checks/accept.py").mkdir(parents=True),
                     "linked_controls": lambda root: (root / ".task-effort/runner").symlink_to(
                         root / ".task-effort/inputs", target_is_directory=True)}
        for number, (name, tamper) in enumerate(tampering.items(), 1):
            with self.subTest(tampering=name):
                def solve(call, tamper=tamper):
                    tamper(Path(call["workspace"]))
                self.solve = solve
                record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("failed", "task_inputs_changed"))
                self.assertNotIn("judge", record)
                self.assertEqual(outcome(record), "not_completed")
        self.solve = lambda call: {}
        self.assertEqual(self.one_run(number=len(tampering) + 1)["status"], "passed")

    def test_judge_tampering_inside_its_workspace_leaves_the_run_unverified(self):
        def declare_output(call):
            workspace = Path(call["workspace"])
            (workspace / ".task-effort/outputs").mkdir(parents=True, exist_ok=True)
            (workspace / ".task-effort/outputs/result.txt").write_text("output")
            return {"result": {"artifacts": [".task-effort/outputs/result.txt"]}}
        tampering = {"removed_declared_output": lambda root: (root / ".task-effort/outputs/result.txt").unlink(),
                     "changed_declared_output": lambda root: (root / ".task-effort/outputs/result.txt").write_text("repaired"),
                     "linked_hidden_check": lambda root: os.symlink("accept.py", root / ".task-effort/checks/alias.py"),
                     "changed_hidden_check": lambda root: (root / ".task-effort/checks/accept.py").write_text("pass\n"),
                     "changed_solution": lambda root: (root / "core.py").write_text("judge fixed it"),
                     "new_source": lambda root: (root / "new_solution.py").write_text("VALUE=2\n")}
        self.solve = declare_output
        for number, (name, tamper) in enumerate(tampering.items(), 1):
            with self.subTest(tampering=name):
                def judge(call, tamper=tamper):
                    tamper(Path(call["workspace"]))
                self.judge = judge
                record = self.one_run(number=number)
                self.assertEqual((record["status"], record["reason"]), ("unverified", "judge_changed_solution"))
                # A grader fault leaves the task ungraded; it is never charged to the solver.
                self.assertEqual(outcome(record), "no_verdict")


class BudgetTests(EffortScenario):
    """Missing usage is never free, but only reported usage exhausts the budget."""

    def receipt(self, tokens, status="completed"):
        usage = {"status": "complete", "total_tokens": tokens} if tokens is not None else {"status": "unavailable", "total_tokens": None}
        return {"status": status, "usage": usage, "cleanup": {"state": "released"}}

    def record(self, name, budget):
        return effort._Ledger(self.base / name, {"settings_sha256": "0" * 64, "max_total_tokens": budget}, None)

    def test_missing_usage_is_charged_conservatively(self):
        ledger = self.record("ledger", 1500)
        ledger.add("solver", "solver", self.receipt(1000))
        ledger.check()
        ledger.add("judge", "judge", self.receipt(None))
        self.assertEqual(ledger.spent(), (1000, 2000))  # reported, and counted against the budget
        # The estimate alone reached the budget: usage is unavailable, not exhausted,
        # and a running call is not cancelled for it.
        with self.assertRaises(effort.BenchmarkUsageUnavailable):
            ledger.check()
        ledger.check_running()
        ledger.add("solver-2", "solver", self.receipt(600))
        with self.assertRaises(effort.BenchmarkBudgetExceeded):
            ledger.check()
        with self.assertRaises(effort.BenchmarkBudgetExceeded):
            ledger.check_running()
        unknown = self.record("unknown", 1500)
        unknown.add("solver", "solver", self.receipt(None))
        with self.assertRaises(effort.BenchmarkUsageUnavailable):
            unknown.check()

    def test_missing_usage_is_charged_at_its_roles_largest_usage(self):
        # A killed or timed-out Codex turn reports no usage at all.
        ledger = self.record("ledger", 1_000_000)
        ledger.add("examiner", "examiner", self.receipt(300_000))
        for index in range(3):
            ledger.add(f"solver-{index}", "solver", self.receipt(60_000))
            ledger.add(f"judge-{index}", "judge", self.receipt(15_000))
        ledger.add("programmatic-judge", "judge", self.receipt(0))
        for index in range(2):
            ledger.add(f"cancelled-judge-{index}", "judge", self.receipt(None, "cancelled"))
        self.assertEqual(ledger.spent(), (525_000, 525_000 + 2 * 15_000))  # Was 2 x 300,000 more.
        ledger.check()
        # Zero-token programmatic checks are no reference for an agent judge.
        programmatic = self.record("programmatic", 1_000_000)
        programmatic.add("solver", "solver", self.receipt(1000))
        programmatic.add("checks", "judge", self.receipt(0))
        programmatic.add("agent-judge", "judge", self.receipt(None, "timeout"))
        self.assertEqual(programmatic.spent()[1], 2000)

    def test_estimates_never_cancel_a_running_call(self):
        ledger = self.record("ledger", 1500)
        ledger.add("solver", "solver", self.receipt(1000))

        def running(role, workspace, prompt, schema, run_dir, *, config, guard=None, private=None):
            # A concurrent call ends without usage: 2,000 charged by estimate.
            ledger.add("concurrent", "judge", self.receipt(None, "timeout"))
            guard()  # A running call polls its guard until it exits.
            Path(run_dir).mkdir(parents=True)
            receipt = self.receipt(200)
            (Path(run_dir) / "run.json").write_text(json.dumps(receipt))
            return receipt
        (self.base / "workspace").mkdir()
        with patch.object(effort.effort_runner, "run_agent", side_effect=running):
            receipt = effort._call("solver", self.base / "workspace", "prompt", {"type": "object"},
                                   self.base / "run", {"run_timeout": 5}, ledger, None)
        self.assertEqual(receipt["usage"]["total_tokens"], 200)  # Finished, metered, not cancelled.
        self.assertEqual(ledger.spent()[0], 1200)
        with self.assertRaises(effort.BenchmarkUsageUnavailable):
            ledger.check()  # But no new call starts.

    def test_unreported_usage_stops_new_calls_as_usage_unavailable(self):
        self.solve = lambda call: {"usage": dict(UNAVAILABLE)}
        result = self.measure(runs=1)
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]),
                         ("incomplete", ["usage_unavailable"]))
        self.assertEqual([call["role"] for call in self.calls], ["solver"])

    def test_estimated_charges_stop_new_calls_as_usage_unavailable_and_exhaust_no_budget(self):
        # Run 1 reports 1,110 tokens; run 2's solver reports none and is charged
        # 1,010, so its judge would cross 2,000 only by estimate.
        self.assertEqual(self.one_run(budget=2000)["status"], "passed")
        self.solve = lambda call: {"usage": dict(UNAVAILABLE)}
        with self.assertRaises(effort.BenchmarkUsageUnavailable):
            self.one_run(number=2, budget=2000)
        self.assertEqual(self.ledger.spent(), (1110, 2120))
        self.assertEqual([call["role"] for call in self.calls], ["solver", "judge", "solver"])


if __name__ == "__main__":
    unittest.main()
