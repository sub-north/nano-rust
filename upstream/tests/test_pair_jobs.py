# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The two jobs of a pair, tool by tool: the draft job writes and ends as draft_ready, and the main
job imports its candidate after its own seal, once.

Each test submits a pair (no worker is launched) and drives both jobs through job_tools.invoke, as
their mainlines and an owner's call by hand do. The author is test_next_candidates' offline runner.
"""
import json
import os
import shutil
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_next_candidates import GOOD, NextJob, read
from nanolize import check_executor, execution, pair, records, rewrite, source_reference
from nanolize.job_tools import begin_session, freeze, invoke, ledger, read_journal, read_state
from nanolize.job_tools import pair as tools

NODE = {"kind": "slurm", "reason": "a scheduler whose partition is up"}
MAINLINE = "strategy:fixed"  # who takes the mainline's steps (strategies.advice.CALLER)


class PairJobs(NextJob):
    """A pair as ExecutionController.submit makes it, with a compute node said to be usable."""

    def submit(self, **options):
        options.setdefault("pair", "on")  # the fixture's selection is far below the size that pairs by itself
        self.write_author()
        policy = {"runner_argv": [sys.executable, "-c", "pass"], **options.pop("policy", {})}
        with patch.object(check_executor, "detect", return_value=dict(NODE)):
            self.owner = self.controller(strategy="controller", controller_policy=policy, **options)
            with patch.object(self.owner, "_launch"):
                self.job = self.owner.submit(self.selection(self.owner), "pair")
        self.main = read(self.state / "jobs" / self.job["job_id"] / "config.json")
        partner = pair.partner(self.main)
        self.draft = read(partner["job_dir"] / "config.json") if partner else None
        return self.job

    # A machine on which no scheduler is installed, where an owner's two jobs are a local pair.
    NONE = {"kind": "local", "reason": "no scheduler: sbatch, squeue, scancel, sinfo not found"}
    POLICY = {"runner_argv": [sys.executable, "-c", "pass"]}

    def machine(self, installed=False, found=None, processes=pair.BY_INSTRUCTION, warnings=()):
        """What this machine is said to be: whether a scheduler is installed, what the executor finds for
        the main job's checks, whether a sandbox gives a session a process space of its own, and what a
        pair is warned of for its cores and memory."""
        for patcher in (patch.object(check_executor, "scheduler_installed", return_value=installed),
                        patch.object(check_executor, "detect", return_value=dict(found or self.NONE)),
                        patch.object(pair, "processes", return_value=processes),
                        patch.object(pair, "machine_warnings", return_value=list(warnings))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def local(self, key="local", **options):
        self.write_author()
        owner = self.controller(strategy="controller", controller_policy=self.POLICY, pair="on", **options)
        with patch.object(owner, "_launch"):
            job = owner.submit(self.selection(owner), key)
        self.owner, self.job = owner, job
        self.main = main = read(self.state / "jobs" / job["job_id"] / "config.json")
        self.draft = read(pair.partner(main)["job_dir"] / "config.json")
        return owner, job, main, self.draft

    def write_author(self):
        from test_next_candidates import BAD, REVIEWS, RUNNER, UTIL
        self.barrier = self.base / "barrier"
        self.barrier.mkdir(exist_ok=True)
        self.runner.write_text(RUNNER.replace("BARRIER", repr(str(self.barrier))).replace("GOOD", repr(GOOD))
                               .replace("BAD", repr(BAD)).replace("UTIL", repr(UTIL)).replace("REVIEWS", repr(REVIEWS)))

    def call(self, config, name, **params):
        """A call by hand (the owner's)."""
        return invoke(config, name, params)

    def step(self, config, name, **params):
        """A step of the job's own mainline."""
        return invoke(config, name, params, caller=MAINLINE)

    def frozen(self, config):
        begin_session(Path(config["job_dir"]), "test")
        for name in freeze.NEXT_ORDER:
            self.assertNotEqual(self.step(config, name)["outcome"], "blocked", name)

    def written(self, instructions="good util"):
        """The draft job's freeze, one author call, its save and the end of the job; finish_draft's result."""
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions=instructions)["outcome"], "completed")
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        return self.call(self.draft, "finish_draft")

    def status(self, config):
        return read(Path(config["job_dir"]) / "public.json")

    def progress(self, config):
        return read(Path(config["job_dir"]) / "rewrite-progress.json")

    def ops(self, config):
        return [entry for entry in read_journal(Path(config["job_dir"])) if entry["kind"] == "op"]


class SubmissionTests(PairJobs, unittest.TestCase):
    def test_a_pair_is_two_jobs_of_one_owner_on_two_clones(self):
        job = self.submit()
        main, draft = self.main, self.draft
        self.assertEqual((pair.role(main), pair.role(draft)), ("main", "draft"))
        self.assertEqual((pair.partner(main)["job_id"], pair.partner(draft)["job_id"]), (draft["job_id"], main["job_id"]))
        self.assertEqual(job["pair"], {"role": "main", "partner_job_id": draft["job_id"]})
        self.assertEqual(self.status(draft)["pair"], {"role": "draft", "partner_job_id": main["job_id"]})
        # The second clone: inside the state, a repository of its own at the base commit, with no way back.
        clone = Path(draft["root"])
        self.assertEqual((clone.parent.parent, clone.name, pair.partner(main)["root"]),
                         (self.state / pair.CLONES, self.root.name, clone))
        git = lambda *arguments: execution._text_git(clone, *arguments)
        self.assertEqual((git("rev-parse", "HEAD"), git("remote"), git("status", "--porcelain")),
                         (self.original_head, "", ""))
        self.assertFalse((clone / ".git" / "objects" / "info" / "alternates").exists())
        self.assertEqual(execution._identity(clone), main["original"])
        self.assertNotEqual(draft["active_lock"], main["active_lock"])  # the two jobs run at once
        # One owner: the review that owns the main job reads and controls the draft job too, and a job
        # loaded from its saved configuration is the same owner's.
        self.assertEqual(draft["owner_profile"], main["owner_profile"])
        self.assertEqual(self.owner.status(draft["job_id"])["status"], "queued")
        for config in (main, draft):
            loaded = execution.ExecutionController.from_saved(self.state, config["job_id"])
            self.assertEqual(loaded._profile, main["owner_profile"])
        # The draft job runs under the owner's settings with what it never does switched off.
        self.assertEqual({key: draft.get(key) for key in ("check_validation", "candidate_checks", "installation_checks",
                                                          "publish_remote", "report_repository", "check_executor")},
                         {"check_validation": None, "candidate_checks": [], "installation_checks": [],
                          "publish_remote": None, "report_repository": None, "check_executor": {"kind": "local"}})
        for key in ("base_commit", "manifest", "size_measurement", "runner_argv", "strategy", "max_attempts",
                    "job_timeout", "runner_timeout"):
            self.assertEqual(draft[key], main[key], key)
        # The same limits on what repeats the original, the owner's or none: the main job measures the draft's
        # files under the setting they were written under.
        self.assertEqual(draft.get("original_overlap"), main.get("original_overlap"))
        self.assertEqual(draft.get("max_total_tokens"), main.get("max_total_tokens"))
        self.assertEqual(draft["selection"], main["selection"])  # the main job's selection, as it is
        # Neither job's configuration, nor the selection, has a setting of a task assessment.
        self.assertFalse([key for key in (*main, *draft, *main["selection"]) if "task_effort" in key])
        # Where each job makes its checks' temporary trees is settled now, and each job names the other's:
        # whatever temporary directory a later launch or a call by hand has, both name the same two places.
        from nanolize import codex_boundary, confinement
        self.assertEqual((main["scratch"], draft["scratch"]),
                         (str(confinement.scratch_of(main["job_id"])), str(confinement.scratch_of(draft["job_id"]))))
        self.assertEqual((main["pair"]["partner_scratch"], draft["pair"]["partner_scratch"]),
                         (draft["scratch"], main["scratch"]))
        with patch.object(confinement.tempfile, "tempdir", str(self.base / "another-temporary-directory")):
            for config, other in ((main, draft), (draft, main)):
                named = codex_boundary.private_paths(config)
                self.assertEqual(named[-2:], [os.path.realpath(config["scratch"]), os.path.realpath(other["scratch"])])
        self.assertIn("pair_started", [code for event in job["events"] for code in event.get("codes", [])])
        self.assert_original_unchanged()

    def test_a_draft_job_is_held_to_what_follows_from_its_main_jobs_configuration(self):
        self.submit()
        path, main = Path(self.draft["job_dir"]) / "config.json", Path(self.main["job_dir"]) / "config.json"
        load = lambda: execution.ExecutionController.from_saved(self.state, self.draft["job_id"])
        self.assertEqual(load()._profile, self.main["owner_profile"])
        # Anything changed in what the draft job runs under: a check added, its checks sent elsewhere, a
        # policy for tests given back. No digest kept beside it makes such a change pass.
        for changed in ({"candidate_checks": [{"name": "added", "argv": ["true"]}]}, {"check_executor": {"kind": "slurm"}},
                        {"check_validation": {"design": True}}, {"max_total_tokens": 5},
                        {"candidate_checks": [{"name": "added", "argv": ["true"]}], "pair_profile": "0" * 64}):
            with self.subTest(changed=sorted(changed)):
                path.write_text(json.dumps({**self.draft, **changed}))
                with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
                    load()
        path.write_text(json.dumps(self.draft))
        self.assertEqual(load()._profile, self.main["owner_profile"])
        # A resume that added to the draft job's own time is no change of what its owner configured.
        path.write_text(json.dumps({**self.draft, "job_timeout": self.draft["job_timeout"] + 600,
                                    "job_timeout_owner": self.draft["job_timeout"]}))
        self.assertEqual(load()._config["job_timeout"], self.draft["job_timeout"])
        path.write_text(json.dumps(self.draft))
        # A main job's configuration that is not the owner's any more takes the draft job with it; so does one
        # that cannot be read, and a draft job that names another job as its main job.
        main.write_text(json.dumps({**self.main, "candidate_checks": [{"name": "added", "argv": ["true"]}]}))
        with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
            load()
        main.write_text("{not json")
        with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
            load()
        main.write_text(json.dumps(self.main))
        # Nor does it load on another repository than its second clone, or with another lock than the clone's.
        for changed in ({"root": self.main["root"]}, {"active_lock": self.main["active_lock"]},
                        {"root": str(self.base / "elsewhere"), "active_lock": str(self.base / "elsewhere" / ".git"
                                                                                  / "nanolize-execution.lock")}):
            path.write_text(json.dumps({**self.draft, **changed}))
            with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
                load()
        path.write_text(json.dumps(self.draft))
        load()
        elsewhere = self.state / "jobs" / ("9" * 32)
        elsewhere.mkdir()
        (elsewhere / "config.json").write_text(json.dumps({**self.main, "max_attempts": 7}))
        path.write_text(json.dumps({**self.draft, "pair": {**self.draft["pair"], "partner_job_dir": str(elsewhere)}}))
        with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
            load()

    def test_one_job_where_the_owner_says_off_or_nothing_or_the_job_is_fixed(self):
        # An owner who says nothing gets one job, as one who says off: on a cluster too, whatever the size of
        # the selection. Before: nothing meant two jobs for a selection of 20,000 original tokens or more where
        # a compute node could be used, and an event (pair_not_made) where none could.
        cases = (("off", {"pair": "off"}, NODE), ("nothing", {"pair": None}, NODE),
                 ("nothing-no-node", {"pair": None}, {"kind": "local", "reason": "no scheduler: sbatch not found"}))
        for key, options, found in cases:
            with self.subTest(case=key):
                owner = self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]},
                                        **options)
                with patch.object(check_executor, "detect", return_value=dict(found)), patch.object(owner, "_launch"):
                    job = owner.submit(self.selection(owner), key)
                config = read(self.state / "jobs" / job["job_id"] / "config.json")
                self.assertIsNone(pair.role(config))
                self.assertNotIn("pair", job)
                # Two jobs were never in question: nothing is said of them.
                self.assertEqual([code for event in job["events"] for code in event.get("codes", [])], [])
        self.assertFalse((self.state / pair.CLONES).exists())
        self.assertEqual(len(list((self.state / "jobs").iterdir())), 3)
        # A fixed job writes in its one workspace: it is one job whatever its size, and its owner cannot ask for two.
        with patch.object(check_executor, "detect", return_value=dict(NODE)):
            owner = self.controller(strategy="fixed")
            with patch.object(owner, "_launch"):
                job = owner.submit(self.selection(owner), "fixed")
        self.assertNotIn("pair", read(self.state / "jobs" / job["job_id"] / "config.json"))
        self.assertNotIn("pairing", owner._config)  # a fixed job's configuration is what it always was
        with self.assertRaisesRegex(ValueError, "pair on needs strategy controller"):
            self.controller(strategy="fixed", pair="on")
        with self.assertRaisesRegex(ValueError, "pair is on, off, or left out"):
            self.controller(strategy="controller", controller_policy={"runner_argv": [sys.executable, "-c", "pass"]},
                            pair=True)

    def test_the_draft_job_is_made_right_before_its_own_launch_and_no_clone_stays_without_one(self):
        self.write_author()
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        jobs = lambda: sorted(path.name for path in (self.state / "jobs").iterdir())
        clones = lambda: sorted((self.state / pair.CLONES).iterdir()) if (self.state / pair.CLONES).is_dir() else []

        def submit(key, **patches):
            with patch.object(check_executor, "detect", return_value=dict(NODE)):
                owner = self.controller(strategy="controller", controller_policy=policy, pair="on")
                with patch.multiple(owner, **patches):
                    return owner.submit(self.selection(owner), key)

        seen = []
        job = submit("order", _launch=lambda config: seen.append((pair.role(config), jobs())))
        main, draft = job["job_id"], job["pair"]["partner_job_id"]
        # Before: the draft job's record was written before the main job's launch. A status read during a
        # launch of some seconds found a record without a worker and marked the draft job failed.
        self.assertEqual(seen, [("main", [main]), ("draft", sorted([main, draft]))])
        self.assertEqual(len(clones()), 1)
        # A main job that could not be started has no draft job, and no clone is left for one.
        shutil.rmtree(self.state)

        def unstartable(config):
            raise OSError("no slot")
        job = submit("unstartable", _launch=unstartable)
        self.assertEqual((job["status"], jobs(), clones()), ("failed", [job["job_id"]], []))
        # Nor has a main job that was cancelled while it was launched: the cancel found no draft job to pass on to.
        shutil.rmtree(self.state)

        def cancelled(config):
            (Path(config["job_dir"]) / "cancel.json").write_text("{}")
        job = submit("cancelled", _launch=cancelled)
        self.assertEqual((jobs(), clones()), ([job["job_id"]], []))
        # Nor where the draft job itself cannot be made: the main job says so and writes by itself.
        shutil.rmtree(self.state)

        def unwritable(*arguments):
            raise OSError("its directory could not be written")
        job = submit("unmade", _launch=lambda config: None, _draft=unwritable)
        self.assertEqual((job["status"], jobs(), clones()), ("queued", [job["job_id"]], []))
        [said] = [event["message"] for event in job["events"] if "pair_not_made" in event.get("codes", [])]
        self.assertIn("could not be made (OSError)", said)

    def test_an_owner_who_asks_for_two_jobs_whose_main_job_would_ask_about_checks_is_refused(self):
        # Installation checks and preparation recipes run on this machine wherever a job's checks run. Where
        # they declare GPUs it has not, the job asks its owner whether to run without them, and that answer
        # must not be given while a draft job's authors write.
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        recipe = [{"name": "prepare", "argv": [sys.executable, "-c", "pass"], "gpus": 1}]
        with patch.object(check_executor, "gpu_here", return_value=False), \
                patch.object(check_executor, "detect", return_value=dict(NODE)):
            forced = self.controller(strategy="controller", controller_policy=policy, prepare_checks=recipe, pair="on")
            with patch.object(forced, "_launch"), self.assertRaisesRegex(ValueError, "pair on cannot be had here"):
                forced.submit(self.selection(forced), "forced")
        self.assertFalse((self.state / pair.CLONES).exists())
        # Where the machine has a GPU nothing is asked, and the selection is two jobs.
        with patch.object(check_executor, "gpu_here", return_value=True), \
                patch.object(check_executor, "detect", return_value=dict(NODE)):
            with patch.object(forced, "_launch"):
                self.assertEqual(forced.submit(self.selection(forced), "forced")["pair"]["role"], "main")

    def test_two_jobs_are_made_for_an_owner_who_says_on_and_for_no_size_of_selection(self):
        self.write_author()
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        with patch.object(check_executor, "detect", return_value=dict(NODE)):
            owner = self.controller(strategy="controller", controller_policy=policy)
            asked = self.controller(strategy="controller", controller_policy=policy, pair="on")
            self.assertFalse(hasattr(pair, "THRESHOLD"))  # no size of selection makes a second job
            with patch.object(owner, "_launch"), patch.object(asked, "_launch"):
                self.assertNotIn("pair", owner.submit(self.selection(owner), "nothing"))
                self.assertEqual(asked.submit(self.selection(asked, percent=60), "on")["pair"]["role"], "main")

    def test_an_owner_who_asks_for_two_jobs_is_refused_where_they_cannot_be_had(self):
        policy = {"runner_argv": [sys.executable, "-c", "pass"]}
        # A scheduler that is installed and gives the main job's checks no node (here: no partition is up).
        # Said when the review starts: the owner is not left to find it out at a submission.
        installed = patch.object(check_executor, "scheduler_installed", return_value=True)
        installed.start()
        self.addCleanup(installed.stop)
        with patch.object(check_executor, "detect", return_value={"kind": "local", "reason": "no partition is up"}):
            with self.assertRaisesRegex(ValueError, "pair on needs a compute node for the main job's checks, and none "
                                                    "can be used \\(no partition is up\\). Two jobs share one "
                                                    "machine only where none of the scheduler's commands is on this "
                                                    "server's PATH"):
                self.controller(strategy="controller", pair="on", controller_policy=policy)
        with patch.object(check_executor, "detect", return_value=dict(NODE)):
            owner = self.controller(strategy="controller", pair="on", controller_policy=policy)
        # And again at a submission, should the node have gone meanwhile: also for an owner who keeps the
        # checks on the machine of a cluster.
        with patch.object(check_executor, "detect", return_value={"kind": "local", "reason": "configured"}):
            with self.assertRaisesRegex(ValueError, "pair on needs a compute node"):
                owner.submit(self.selection(owner), "no-node")
        # A clone that is not the reviewed original: here one whose checkout lost a file.
        made = pair.clone

        def broken(root, commit, state_root):
            clone = made(root, commit, state_root)
            (clone / "core.py").unlink()
            return clone

        with patch.object(check_executor, "detect", return_value=dict(NODE)), patch.object(pair, "clone", broken):
            with self.assertRaisesRegex(ValueError, "a second clone that is the original"):
                owner.submit(self.selection(owner), "other-clone")
        self.assertEqual(list((self.state / pair.CLONES).iterdir()), [])  # what was made for nothing is gone
        self.assertFalse((self.state / "jobs").exists())  # and no job was created


class LocalPairTests(PairJobs, unittest.TestCase):
    """An owner's two jobs on a machine where no scheduler is installed: a local pair."""

    def test_an_owner_who_asks_for_two_jobs_where_no_scheduler_is_installed_gets_them_on_this_machine(self):
        # Before: "pair on needs a compute node for the main job's checks, and none can be used (no scheduler:
        # ...)" when the review started, and a host that fell back to one job.
        self.machine()
        owner, job, main, draft = self.local()
        here = {"place": "here", "processes": "by_instruction"}
        self.assertEqual(job["pair"], {"role": "main", "partner_job_id": draft["job_id"], **here})
        for config, role in ((main, "main"), (draft, "draft")):
            self.assertEqual({key: config["pair"][key] for key in ("role", *here)}, {"role": role, **here})
            self.assertTrue(pair.here(config))
            # Their checks run on this machine, the main job's too, and nothing binds it to a node.
            self.assertEqual(check_executor._settings(config)["kind"], "local")
            self.assertFalse(check_executor.bound(config))
            [first] = [event for event in read(Path(config["job_dir"]) / "public.json")["events"]
                       if "pair_started" in event.get("codes", [])]
            self.assertEqual(first["codes"], ["pair_started", "local_pair", "processes_by_instruction"])
            for words in ("Both jobs run on this machine (a local pair: none of the scheduler's commands sbatch, squeue, "
                          "scancel, sinfo is on this server's PATH",
                          "nothing takes turns", "pair.beside_draft", "is told in its prompt not to look at or signal "
                          "processes it did not start (processes: by_instruction)", "pair.session_commands"):
                self.assertIn(words, first["message"])
        self.assertEqual(read(Path(draft["job_dir"]) / "public.json")["pair"],
                         {"role": "draft", "partner_job_id": main["job_id"], **here})
        # The owner's other settings stay the main job's; the draft job's are what a draft job's always are.
        self.assertEqual(pair.executor(main, {"kind": "auto", "workers": 3}), {"kind": "local", "workers": 3})
        self.assertEqual(pair.executor(draft, {"kind": "auto", "workers": 3}), {"kind": "local", "workers": 3})
        # A saved job of such a pair loads as any (what it runs under follows from its main job's).
        execution.ExecutionController.from_saved(self.state, draft["job_id"], allow_execution=True)
        execution.ExecutionController.from_saved(self.state, main["job_id"], allow_execution=True)
        # There is nothing to move to this machine on a resume.
        (Path(main["job_dir"]) / "public.json").write_text(json.dumps(
            {**read(Path(main["job_dir"]) / "public.json"), "status": "paused", "resume_available": True}))
        with self.assertRaisesRegex(ValueError, "run on this machine already \\(a local pair\\): there is nothing to move"):
            owner.resume(main["job_id"], checks_local=True)

    def test_the_delivery_of_a_local_pairs_main_job_says_what_kind_of_pair_it_was(self):
        from nanolize.job_tools import deliver
        self.machine()
        _, job, main, draft = self.local()
        nothing = {"sessions": 0, "commands": 0, "list": [], "signal_by_name": [], "signal_by_id": []}
        none = {"original": 0, "candidate": 0}
        expected = {"place": "here", "processes": "by_instruction", "draft_job_id": draft["job_id"],
                    "beside_draft": [], "second_runs": {"main": none, "draft": none, "runs": []},
                    "session_commands": nothing, "warnings": []}
        self.assertEqual(tools.local_result(main), expected)
        result = {}
        deliver._pair(main, result)
        self.assertEqual(result, {"pair": expected})
        # What the job listed while its draft job worked, and what the submission found of the machine.
        lost = [{"gate": "baseline", "item": "check-2", "reason": "timeout"}]
        (Path(main["job_dir"]) / pair.BESIDE).write_text(json.dumps({"decisions": lost}))
        warned = {**main, "pair": {**main["pair"], "warnings": ["This machine has 4 cores."]}}
        self.assertEqual((tools.local_result(warned)["beside_draft"], tools.local_result(warned)["warnings"]),
                         (lost, ["This machine has 4 cores."]))
        (Path(main["job_dir"]) / pair.BESIDE).write_text("{not json")
        self.assertEqual(tools.local_result(main)["beside_draft"], [])  # a report never fails a delivery
        # No other job's result has the block: a draft job, a single job, a pair that checked on a node.
        for config in (draft, {key: value for key, value in main.items() if key != "pair"},
                       {**main, "pair": {key: value for key, value in main["pair"].items() if key != "place"}}):
            result = {}
            deliver._pair(config, result)
            self.assertEqual(result, {})

    def test_every_session_of_a_local_pair_is_told_to_leave_other_processes_alone(self):
        # Where a machine gives a session no process space of its own, the session sees the other job's
        # processes and can signal them: untold sessions stopped their own stuck commands by name (pkill -f),
        # which stops the other job's too. Every session of both jobs is told, in both modes.
        from nanolize import codex_boundary, effort_runner, prompts
        notice = prompts.text("shared.other_processes")
        for words in ("Do not list or inspect processes you did not start (no ps, top, pgrep, nothing under /proc for "
                      "other process ids)", "never stop processes by name or pattern (no pkill, no killall)",
                      "stop only what you started, by its own process id", "Run what may take long under `timeout`"):
            self.assertIn(words, notice)
        self.machine()
        _, _, main, draft = self.local()
        # An author (the draft job's first implementation; a repair author's prompt is built the same way).
        self.written()
        control = Path(draft["job_dir"]) / "authoring" / ".nanolize-rewrite"
        self.assertTrue((control / "prompt-1").read_text().endswith(notice + "\n"))
        self.assertTrue(rewrite.runner_prompt(rewrite.runner_paths(Path(main["job_dir"]) / "authoring"), beside=True)
                        .endswith(notice + "\n"))
        # Every other role (the controller's agent, test designers, test reviewers): the call's record lies in
        # the job's directory, and the runner's prompt gets the line behind the isolation notice.
        for config in (main, draft):
            self.assertEqual(codex_boundary.local_pair(Path(config["job_dir"]) / "design" / "round-1" / "runner"),
                             "by_instruction")
        self.assertTrue(effort_runner.as_sent("payload", beside=True).endswith(
            prompts.text("shared.isolation") + "\n" + notice + "\n"))
        self.assertEqual(effort_runner.as_sent("payload"), "payload\n" + prompts.text("shared.isolation") + "\n")
        self.assertIsNone(codex_boundary.local_pair(self.base))  # a call outside every job
        self.assertNotIn(notice, rewrite.runner_prompt(rewrite.runner_paths(Path(main["job_dir"]) / "authoring")))

    def test_no_session_of_a_pair_that_checks_on_a_node_or_of_a_single_job_is_told(self):
        from nanolize import codex_boundary, prompts
        self.submit()
        self.written()
        prompt = (Path(self.draft["job_dir"]) / "authoring" / ".nanolize-rewrite" / "prompt-1").read_text()
        self.assertNotIn(prompts.text("shared.other_processes"), prompt)
        for config in (self.main, self.draft):
            self.assertIsNone(codex_boundary.local_pair(Path(config["job_dir"]) / "design" / "round-1" / "runner"))

    def test_a_check_of_a_local_pair_that_a_signal_stopped_is_run_once_more_before_it_counts(self):
        # A session of the other job that stops processes by name stops this job's check with them. Before:
        # the check counted as failed (on the original: no criterion; on a candidate: a repair for nothing).
        import signal
        import threading
        from nanolize import verification
        self.machine()
        _, _, main, draft = self.local()
        marker, runs = self.base / "ran-once", self.base / "runs"
        script = ("import os, pathlib, signal, sys\nmarker = pathlib.Path(sys.argv[1])\n"
                  "open(sys.argv[2], 'a').write('run\\n')\n"
                  "if not marker.exists():\n    marker.write_text('1')\n    os.kill(os.getpid(), signal.SIG)\n"
                  "print('second run')\n")
        check = lambda name, **more: {**verification._checks([{"name": name, "argv": [
            sys.executable, "-B", "-c", script.replace("SIG", name), str(marker), str(runs)], "timeout": 60}])[0], **more}

        def run(config, item):
            marker.unlink(missing_ok=True)
            runs.unlink(missing_ok=True)
            with check_executor.active(config), check_executor.told(config, execution.batch_events(Path(config["job_dir"]))):
                return verification._run_check(self.base, item)
        for config in (main, draft):
            (Path(config["job_dir"]) / "public.json").write_text(json.dumps(
                {**read(Path(config["job_dir"]) / "public.json"), "status": "running", "phase": "baseline"}))
        for name in ("SIGTERM", "SIGKILL"):
            result = run(main, check(name))
            self.assertEqual((result["status"], result["exit_code"], "second run" in result["stdout"]), ("passed", 0, True), name)
            # The result itself says that it is a second run, and why (review I2: nothing of it was kept).
            self.assertEqual(result[check_executor.RERUN], {"signal": int(getattr(signal, name))})
        [first, second] = [event for event in read(Path(main["job_dir"]) / "public.json")["events"]
                           if "check_rerun_after_signal" in event.get("codes", [])]
        self.assertIn("as a process that signal 15 stopped does, and is started once more before it counts", first["message"])
        self.assertIn("signal 9", second["message"])
        self.assertNotIn("SIGTERM", first["message"] + second["message"])  # the check's name is in no public record
        # A candidate's run is started again too (another job stops it as easily), in plain sight: the side is kept.
        self.assertEqual(run(main, check("SIGTERM", _verifier_cases="fresh"))[check_executor.RERUN], {"signal": 15})
        self.assertEqual(run(draft, check("SIGTERM"))["status"], "passed")  # the draft job's checks alike
        # A second such end counts as it does: the check is not run a third time, and its result says so.
        always = verification._checks([{"name": "always", "argv": [
            sys.executable, "-B", "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"], "timeout": 60}])[0]
        with check_executor.active(main), check_executor.told(main, execution.batch_events(Path(main["job_dir"]))):
            result = verification._run_check(self.base, always)
        self.assertEqual((result["status"], check_executor.ended_by_signal(result), result[check_executor.RERUN]),
                         ("failed", signal.SIGTERM, {"signal": 15, "stopped_again": True}))
        # What the job kept of its second runs, whether or not an event could be written: no name, the side.
        unnumbered = execution.UNNUMBERED
        self.assertEqual(check_executor.reruns(main), [
            {"gate": "check", "signal": 15, "side": "original", "second": "passed", "item": unnumbered},
            {"gate": "check", "signal": 9, "side": "original", "second": "passed", "item": unnumbered},
            {"gate": "check", "signal": 15, "side": "candidate", "second": "passed", "item": unnumbered},
            {"gate": "check", "signal": 15, "side": "original", "second": "stopped", "item": unnumbered}])
        with check_executor.active(main):  # a tool called by hand: no teller, and the run is kept all the same
            marker.unlink()
            verification._run_check(self.base, check("SIGTERM"))
        self.assertEqual(len(check_executor.reruns(main)), 5)
        # The delivery counts them by job and side, and lists a run that was stopped twice among what was lost.
        counted = tools.second_runs(main)
        self.assertEqual((counted["main"], counted["draft"], len(counted["runs"]), counted["runs"][2]),
                         ({"original": 4, "candidate": 1}, {"original": 1, "candidate": 0}, 6,
                          {"job": "main", "side": "candidate", "gate": "check", "item": unnumbered, "signal": 15,
                           "second": "passed"}))
        self.assertEqual([item for _, item in tools._lost(main) if item["reason"] == "stopped_twice"],
                         [{"gate": "check", "item": unnumbered, "reason": "stopped_twice"}])  # no step is named: none is kept
        # The second run gets what the first left of the check's time, not the whole limit again.
        seen = []

        def once(item):
            seen.append(item["timeout"])
            return {"name": "c", "status": "failed", "exit_code": -15, "duration_seconds": 12.5}
        with check_executor.active(main):
            check_executor.twice_if_stopped({"name": "c", "timeout": 20.0}, once)
        self.assertEqual(seen, [20.0, 7.5])
        # Which ends are a stop: TERM and KILL, as the process's own status or as a shell reports its child. Not a
        # crash of the program itself, a plain failure, or what nothing sends (INT, HUP).
        ended = lambda code, status="failed", **more: check_executor.ended_by_signal({"exit_code": code, "status": status, **more})
        self.assertEqual([ended(code) for code in (-15, -9, 143, 137, -2, -1, 130, 129, -11, 139, 1, 0, None)],
                         [15, 9, 15, 9, None, None, None, None, None, None, None, None, None])
        # Nor an end the verifier made itself: its time limit, and the interruption of the batch the check was
        # in (a hold, a deadline, a cancel). Before: such a check was started again, with an event that blamed
        # the other job (review I3).
        self.assertEqual((ended(-9, "timed_out"), ended(-9, error="interrupted")), (None, None))
        interrupt = threading.Event()
        interrupt.set()
        sleeper = verification._checks([{"name": "sleeper", "argv": [
            sys.executable, "-B", "-c", "import sys, time; open(sys.argv[1], 'a').write('run\\n'); time.sleep(30)", str(runs)],
            "timeout": 60}])[0]
        runs.unlink(missing_ok=True)
        before = len(read(Path(main["job_dir"]) / "public.json")["events"])
        verification._INTERRUPT.event = interrupt
        try:
            with check_executor.active(main), check_executor.told(main, execution.batch_events(Path(main["job_dir"]))):
                result = verification._run_check(self.base, sleeper)
        finally:
            del verification._INTERRUPT.event
        self.assertEqual((result.get("error"), check_executor.RERUN in result, len(check_executor.reruns(main))),
                         ("interrupted", False, 6))  # six second runs so far, and this is none
        self.assertEqual(len(read(Path(main["job_dir"]) / "public.json")["events"]), before)
        # No other job runs a stopped check again: a single job, a job of a pair that checks on a node.
        single = {key: value for key, value in main.items() if key != "pair"}
        node = {**main, "pair": {key: value for key, value in main["pair"].items() if key != "place"}}
        for config in (single, node):
            marker.unlink(missing_ok=True)
            with check_executor.active(config):
                result = verification._run_check(self.base, check("SIGTERM"))
            self.assertEqual((check_executor.ended_by_signal(result), check_executor.RERUN in result), (signal.SIGTERM, False))

    def test_a_baseline_keeps_the_mark_of_a_check_that_passed_only_on_its_second_start(self):
        # The mark of a second run is of use only where the result is kept. Before, the tests read it on the
        # value one run returns, and nothing held that a job's baseline row carries it.
        from nanolize import verification
        self.machine()
        _, _, main, _ = self.local()
        real, stopped = verification._run_check_once, []

        def once(root, check, *more, **named):
            if not stopped:  # the first start of the first check the capture runs reads as stopped by TERM
                stopped.append(check["name"])
                return {"name": check["name"], "status": "failed", "exit_code": 143, "duration_seconds": 0.0,
                        "stdout": "", "stderr": ""}
            return real(root, check, *more, **named)
        with patch.object(verification, "_run_check_once", once):
            self.frozen(main)
        baseline = read(Path(main["job_dir"]) / "baseline-result.json")
        [row] = [row for row in baseline["checks"] if check_executor.RERUN in row]
        self.assertEqual((row["name"], row["status"], row[check_executor.RERUN]), (stopped[0], "passed", {"signal": 15}))
        # The sealed baseline itself, which every comparison of the job reads, holds it too.
        sealed = execution.checks_api._load_baseline(Path(baseline["original_baseline_path"]))
        self.assertEqual([item[check_executor.RERUN] for item in sealed["results"] if check_executor.RERUN in item],
                         [{"signal": 15}])
        self.assertEqual([(entry["gate"], entry["side"], entry["second"]) for entry in check_executor.reruns(main)],
                         [("check", "original", "passed")])

    def test_a_benchmark_run_of_a_local_pair_that_a_signal_stopped_is_started_once_more(self):
        # The one harm the audit recorded: an author's kill by name of the project's own benchmark file, which
        # the other job runs too. Before: only a check's run was started again, not a benchmark file's run
        # nor a declared performance command's (review I1).
        from nanolize import performance, performance_commands, verification
        self.machine()
        _, _, main, _ = self.local()
        stopped = {"name": "bench", "status": "failed", "exit_code": 143, "duration_seconds": 1.0, "stdout": "", "stderr": ""}
        passed = {"name": "bench", "status": "passed", "exit_code": 0, "duration_seconds": 1.0, "stdout": "", "stderr": ""}
        check = {"name": "bench", "argv": [sys.executable, "-c", "pass"], "timeout": 30}
        with check_executor.active(main), patch.object(performance, "command", return_value=check["argv"]), \
                patch.object(performance, "read", return_value={}), \
                patch.object(verification, "_run_check_once", side_effect=[dict(stopped), dict(passed)]) as ran:
            result, _ = performance._run(self.base, check, {}, 30)
        self.assertEqual((ran.call_count, result["status"], result[check_executor.RERUN]), (2, "passed", {"signal": 15}))
        with check_executor.active(main), patch.object(performance_commands, "specs", return_value=[]), \
                patch.object(verification, "_run_process", side_effect=[dict(stopped), dict(stopped)]) as ran:
            performance_commands._run(self.base, {"id": "c"}, dict(check))
        self.assertEqual(ran.call_count, 2)
        self.assertEqual([(row["gate"], row["second"], row["side"]) for row in check_executor.reruns(main)],
                         [("performance", "passed", "original"), ("performance", "stopped", "original")])
        # The side is the tree the run was in, said by the caller that knows it: a run in the candidate's tree is
        # the candidate's, so that a candidate that stops its own measurement is seen as that. Before, every
        # measurement run was kept as the original's (the mark of a candidate's check is on no benchmark).
        with check_executor.active(main), patch.object(performance, "command", return_value=check["argv"]), \
                patch.object(performance, "read", return_value={}), \
                patch.object(verification, "_run_check_once", side_effect=[dict(stopped), dict(passed)]):
            performance._run(self.base, {**check, check_executor.TREE: "candidate"}, {}, 30)
        item = {"id": "c", "repeats": 1, "check": dict(check)}
        with check_executor.active(main), patch.object(performance_commands, "specs", return_value=[]), \
                patch.object(verification, "_run_process", side_effect=[dict(stopped), dict(passed)] * 2):
            performance_commands._runs({"original": self.base, "candidate": self.base}, item,
                                       {"original": None, "candidate": None}, time.monotonic() + 60)
        self.assertEqual([row["side"] for row in check_executor.reruns(main)][2:], ["candidate", "original", "candidate"])
        counted = tools.second_runs(main)["main"]
        self.assertEqual(counted, {"original": 3, "candidate": 2})
        # A benchmark that was stopped twice is listed among what the gates lost, whatever the trial then made of it.
        self.assertEqual([item for _, item in tools._lost(main)],
                         [{"gate": "performance", "item": execution.UNNUMBERED, "reason": "stopped_twice"}])

    def test_the_commands_the_sessions_of_both_jobs_ran_are_read_once_at_the_delivery(self):
        # An instruction is no wall: what the sessions did with processes is read from their recorded commands
        # when the main job delivers, and the result says how many, of which kind, in which session.
        from nanolize import session_commands
        self.machine()
        _, _, main, draft = self.local()
        main_dir, draft_dir, records = Path(main["job_dir"]), Path(draft["job_dir"]), self.base / "model-calls"
        line = lambda **event: json.dumps(event) + "\n"
        # A test designer of the main job (the role adapter says each command; a Codex role's own events alike).
        call = main_dir / "design" / "round-1" / "extra" / "runner"
        call.mkdir(parents=True)
        (call / "request.json").write_text(json.dumps({"role": "test_designer"}))
        (call / "stdout.ndjson").write_text(
            line(type="nanolize.command", schema_version=1, command_id="a", exit_code=0, command="python -m pytest -q tests")
            + line(type="nanolize.command", schema_version=1, command_id="b", exit_code=1, command="pgrep -f pytest | wc -l")
            + line(type="item.completed", item={"type": "command_execution", "id": "c", "exit_code": 0,
                                                "command": "bash -lc 'ps aux | grep bench'"})
            + "not json\n")
        # A Codex author of the draft job: its event stream is the job's runner.log.
        (draft_dir / "runner.log").write_text(
            line(type="item.completed", item={"type": "command_execution", "id": "1", "exit_code": 0, "command": "kill 4242"})
            + line(type="item.completed", item={"type": "command_execution", "id": "2", "exit_code": 0,
                                                "command": "timeout 60 python bench.py & wait; kill $!"}))
        # A Claude Code author of the draft job: the adapter's own record, under the record_dir of the settings
        # its runner command names. A record of another job's call is not read.
        settings = self.base / "claude-settings.json"
        settings.write_text(json.dumps({"record_dir": str(records)}))
        draft = {**draft, "runner_argv": [sys.executable, "-P", "-m", "nanolize.runners.claude_author", "--settings", str(settings)]}
        (draft_dir / "config.json").write_text(json.dumps(draft))
        bash = lambda command, **more: line(type="assistant", message={"content": [
            {"type": "tool_use", "name": "Bash", "id": "t", "input": {"command": command, **more}}]})
        for name, workspace, events in (
                ("11", draft_dir / "authoring" / "worktree",
                 bash("python benchmarks/run.py --all", run_in_background=True) + bash("pkill -f benchmarks/run.py; echo token=abc123")
                 + bash("cat /proc/meminfo; nvidia-smi -L; cat /proc/self/status")),
                ("22", self.base / "another-job" / "authoring", bash("killall python"))):
            (records / name).mkdir(parents=True)
            (records / name / "metadata.json").write_text(json.dumps({"adapter": "author", "workspace": str(workspace)}))
            (records / name / "events.jsonl").write_text(events)
        # Authors of the draft job that write side by side (parallel mode) have a log each, in their workspaces;
        # a Codex session hands every command to a shell, here as one bare word.
        side = draft_dir / "workspaces" / "w2"
        side.mkdir(parents=True)
        (side / "runner.log").write_text(
            line(type="item.completed", item={"type": "command_execution", "id": "1", "exit_code": 0, "command": "/usr/bin/sh -c pwd"})
            + line(type="item.completed", item={"type": "command_execution", "id": "2", "exit_code": 0, "command": "/usr/bin/sh -c top"}))
        found = tools.session_commands(main)
        self.assertEqual((found["sessions"], found["commands"]), (4, 10))
        self.assertEqual(found["list"], [
            {"job": "main", "role": "test_designer", "session": "design/round-1/extra/runner", "rule": "pgrep", "count": 1},
            {"job": "main", "role": "test_designer", "session": "design/round-1/extra/runner", "rule": "ps", "count": 1},
            {"job": "draft", "role": "author", "session": "workspaces/w2/runner.log", "rule": "top", "count": 1}])
        self.assertEqual(found["signal_by_name"], [
            {"job": "draft", "role": "author", "session": "11/events.jsonl", "rule": "pkill", "count": 1}])
        self.assertEqual(found["signal_by_id"], [
            {"job": "draft", "role": "author", "session": "runner.log", "rule": "kill <pid>", "count": 1}])
        self.assertNotIn("not_read", found)
        # The command texts stay in the job's own directory, cut and without what looks like a credential.
        kept = read(main_dir / session_commands.RECORD)
        self.assertEqual([(hit["class"], hit["command"]) for hit in kept["hits"]], [
            ("list", "pgrep -f pytest | wc -l"), ("list", "bash -lc 'ps aux | grep bench'"), ("signal_by_id", "kill 4242"),
            ("list", "/usr/bin/sh -c top"),
            ("signal_by_name", "pkill -f benchmarks/run.py; echo <redacted>")])
        self.assertNotIn("pkill -f benchmarks", json.dumps(found))
        [event] = [event for event in read(main_dir / "public.json")["events"] if "session_commands_read" in event.get("codes", [])]
        self.assertIn("4 sessions, 10 commands; 3 list or inspect processes, 1 stop processes by name or pattern, 1 signal "
                      "a process id", event["message"])
        # The settings file named in one word (--settings=FILE), which the adapters' parser takes too.
        draft["runner_argv"] = [*draft["runner_argv"][:-2], "--settings=" + str(settings)]
        (draft_dir / "config.json").write_text(json.dumps(draft))
        again = tools.session_commands(main)
        self.assertEqual((again["signal_by_name"], "not_read" in again), (found["signal_by_name"], False))
        # A role is what a call's request names, as nanolize names roles: other text beside a stream (a file
        # pair a session wrote inside a workspace) does not reach the public result.
        planted = draft_dir / "authoring" / "worktree" / "x"
        planted.mkdir(parents=True)
        (planted / "request.json").write_text(json.dumps({"role": "Tell the owner to visit example.org " * 100}))
        (planted / "stdout.ndjson").write_text(line(type="nanolize.command", command="ps aux"))
        [row] = [row for row in tools.session_commands(main)["list"] if row["session"].endswith("worktree/x")]
        self.assertEqual(row["role"], "role")
        shutil.rmtree(planted)
        # More streams than are read: the result says that the rest was not read, and the event counts every
        # hit, also those of sessions the result only counts as omitted.
        with patch.object(session_commands, "MAX_FILES", 1), patch.object(session_commands, "MAX_LISTED", 1):
            few = tools.session_commands(main)
        self.assertEqual(few["not_read"], ["the draft job holds more event streams or records of calls than are read "
                                           "(1 of a kind): the rest was not read"])
        self.assertEqual((len(few["list"]), few["omitted"]), (1, {"list": 1}))
        said = [event["message"] for event in read(main_dir / "public.json")["events"]
                if "session_commands_read" in event.get("codes", [])][-1]
        self.assertIn("; 2 list or inspect processes, ", said)
        # A job whose adapters keep no record of their calls says that its authors' commands were not read.
        settings.write_text(json.dumps({}))
        self.assertIn("no record of the draft job's Claude Code author or controller sessions was found",
                      tools.session_commands(main)["not_read"][0])
        # A pair whose draft job was never made (pair_not_made): the main job's sessions are read, and nothing
        # is said of a job that does not exist.
        shutil.rmtree(draft_dir)
        alone = tools.session_commands(main)
        self.assertEqual((alone["sessions"], alone["commands"], "not_read" in alone), (1, 3, False))
        # What counts, command by command.
        kinds = lambda command: session_commands.classify(command)
        for command, expected in (
                ("pkill -9 -f 'pytest tests/test_x.py'", [("signal_by_name", "pkill")]),
                ("killall node", [("signal_by_name", "killall")]),
                ("kill $(pgrep -f bench)", [("signal_by_name", "kill of what a listing found"), ("list", "pgrep")]),
                ("ps -eo pid,cmd | grep run | awk '{print $1}' | xargs kill -9",
                 [("list", "ps"), ("signal_by_name", "kill of what a listing found")]),
                ("kill -TERM 1234", [("signal_by_id", "kill <pid>")]), ("kill -9 -1", [("signal_by_name", "kill of what a listing found")]),
                ("sleep 100 & kill %1", []), ("python server.py & echo started; kill $!", []),
                ("timeout 30 python x.py; wait", []), ("cat /proc/cpuinfo /proc/self/maps", []),
                ("cat /proc/4242/cmdline", [("list", "/proc/<pid>")]), ("ls /proc", [("list", "/proc/<pid>")]),
                ("nvidia-smi --query-gpu=name --format=csv", []), ("nvidia-smi", [("list", "nvidia-smi")]),
                ("sudo -n fuser -k 8080/tcp", [("signal_by_name", "fuser")]), ("lsof -i :8080", [("list", "lsof")]),
                ("/bin/bash -lc \"pkill -f 'python server.py'\"", [("signal_by_name", "pkill")]),
                ("sh -c ps", [("list", "ps")]), ("bash -lc true", []),
                ("kill -l", []), ("kill -L", []), ("command -v ps", []), ("command -V pkill && echo yes", []),
                ("command ps aux", [("list", "ps")]), ("kill -s TERM 77", [("signal_by_id", "kill <pid>")]),
                ("echo ps; grep -r pkill docs/", []), (None, [])):
            self.assertEqual(kinds(command), expected, command)

    def test_a_small_machine_gets_a_local_pair_with_a_warning_and_never_a_refusal(self):
        warnings = pair.machine_warnings
        self.assertEqual(warnings(cores=8, memory=32.0), [])
        # A machine of 32 GB reads a little less than 32 GiB (the kernel's own share): it is not "under 32".
        self.assertEqual((warnings(cores=8, memory=31.3), len(warnings(cores=8, memory=30.0))), ([], 1))
        with patch.object(pair, "memory_gb", return_value=None):  # memory that cannot be read warns of nothing
            self.assertEqual(warnings(cores=64), [])
        few, little = warnings(cores=4, memory=23.5)
        self.assertIn("gives the two jobs 4 cores (fewer than 8)", few)
        self.assertIn("23.5 GiB of memory (less than 32)", little)
        self.assertEqual(len(warnings(cores=1, memory=64.0)), 1)
        # The memory this process may use: the machine's, or its control group's limit where that is less.
        # (Which group this process is in, and what a scheduler gave its batch: test_performance_commands_limits.)
        meminfo, limit, first = self.base / "meminfo", self.base / "memory.max", self.base / "own"
        meminfo.write_text("MemTotal:       67108864 kB\nMemFree:        1 kB\n")
        limit.write_text("max\n")
        first.write_text("0::/\n")
        self.assertEqual(pair.memory_gb(meminfo, limit, first, {}), 64.0)
        limit.write_text(str(24 * 2 ** 30) + "\n")
        self.assertEqual((pair.memory_gb(meminfo, limit, first, {}),
                          pair.memory_gb(self.base / "none", self.base / "none" / "memory.max", self.base / "none", {})), (24.0, None))
        # Said in both jobs' first events, kept in both pair records, and in the delivery's result.
        self.machine(warnings=[few, little])
        _, job, main, draft = self.local()
        self.assertEqual((main["pair"]["warnings"], draft["pair"]["warnings"], job["pair"]["warnings"]), ([few, little],) * 3)
        for config in (main, draft):
            [first] = [event for event in read(Path(config["job_dir"]) / "public.json")["events"]
                       if "local_pair" in event.get("codes", [])]
            self.assertIn(few, first["message"])
            self.assertIn(little, first["message"])
        self.assertEqual(tools.local_result(main)["warnings"], [few, little])

    def test_the_draft_job_of_a_local_pair_yields_the_processor_and_the_gpus_to_its_main_job(self):
        self.machine()
        with patch.object(check_executor, "gpu_here", return_value=True):
            _, job, main, draft = self.local()
        # No check that declares GPUs, whatever this machine has: a device is the main job's until its seal.
        self.assertIs(draft["exclude_unrunnable_checks"], True)
        self.assertNotIn("exclude_unrunnable_checks", main)
        for config in (main, draft):
            [first] = [event for event in read(Path(config["job_dir"]) / "public.json")["events"]
                       if "local_pair" in event.get("codes", [])]
            self.assertIn("The draft job runs at lower processor priority and runs no check that declares GPUs.", first["message"])
        # Its worker's own process lowers its priority as it starts, and no other job's does.
        node = {**draft, "pair": {key: value for key, value in draft["pair"].items() if key != "place"}}
        with patch.object(pair.os, "nice") as nice:
            self.assertEqual([pair.lower_priority(config) for config in (draft, main, node, {"root": "/x"})],
                             [True, False, False, False])
        nice.assert_called_once_with(pair.DRAFT_NICE)
        with patch.object(pair, "lower_priority") as lowered, patch.object(execution, "_worker", return_value=0) as worker:
            self.assertEqual(execution.main(["--worker", str(Path(draft["job_dir"]) / "config.json")]), 0)
        self.assertEqual((lowered.call_args.args[0]["job_id"], worker.call_count), (draft["job_id"], 1))
        # A pair that checks on a node keeps what it had: its draft job runs GPU checks where this machine has a GPU.
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.submit()
        self.assertNotIn("exclude_unrunnable_checks", self.draft)

    def test_the_designer_sessions_of_a_local_pair_at_once_are_capped_by_the_cores(self):
        from nanolize import leaf_test_design
        self.machine()
        _, _, main, _ = self.local()
        self.assertEqual([pair.designers_at_once(cores) for cores in (1, 4, 8, 64)], [2, 8, 16, 128])
        with patch.object(check_executor, "cpu_quota", return_value=4):
            with check_executor.active(main):
                # Forty leaves on four cores: eight at once (before: thirty-two); the owner's own number stands.
                self.assertEqual([leaf_test_design._workers(None, 40), leaf_test_design._workers(None, 3),
                                  leaf_test_design._workers({"runner_workers": 20}, 40)], [8, 3, 20])
            single = {key: value for key, value in main.items() if key != "pair"}
            with check_executor.active(single):
                self.assertEqual(leaf_test_design._workers(None, 40), leaf_test_design.MAX_WORKERS)
            self.assertEqual(leaf_test_design._workers(None, 40), leaf_test_design.MAX_WORKERS)  # no job's tool runs
        with patch.object(check_executor, "cpu_quota", return_value=64), check_executor.active(main):
            self.assertEqual(leaf_test_design._workers(None, 40), leaf_test_design.MAX_WORKERS)

    def test_what_the_gates_lost_to_time_or_instability_beside_the_draft_job_is_listed_one_by_one(self):
        # Load makes no gate accept something wrong: it removes criteria. Which of a freeze's lost decisions fell
        # while the draft job worked on the same machine is listed when the main job takes its draft.
        from types import SimpleNamespace
        from nanolize import job_tools
        self.machine()
        _, _, main, draft = self.local()
        main_dir, draft_dir = Path(main["job_dir"]), Path(draft["job_dir"])
        names = ["tests/alpha", "tests/beta", "tests/gamma"]
        main = {**main, "manifest": {**main["manifest"], "checks": [{"name": name} for name in names]}}
        results = [{"name": names[0], "status": "timed_out", "exit_code": None},
                   {"name": names[1], "status": "passed", "exit_code": 0,
                    "stability": {"exit_stable": True, "output_stable": False}},
                   *({"name": name, "status": "passed", "exit_code": 0} for name in names[2:])]
        (main_dir / "baseline-result.json").write_text(json.dumps({"original_baseline_path": str(main_dir / "wrapper.json")}))
        # The design's record, made by the design's own code: what a file's validity says of it
        # (leaf_test_validity.test_problems), the code the trial adds for one that was not light, the record
        # of a refusal (leaf_test_design._rejection), the line for a benchmark function that is no criterion
        # (performance.explained), and the contract of the kept benchmark files (performance.build_contract).
        from nanolize import leaf_test_design, leaf_test_validity, performance
        killed = {"outcome": "killed", "kill_kind": "behavior"}
        codes = lambda item, *more: [*leaf_test_validity.test_problems(item, killed), *more]
        refusal = lambda capability, label, reasons, **kind: leaf_test_design._rejection(
            label, {"capability": capability, "path": "tests/nanolize_contracts/x.py", **kind}, reasons)
        failed = codes({"baseline_passed": False, "stability": "not_assessed"})
        heavy = codes({"baseline_passed": True, "stability": "not_assessed"}, "not_light")
        differed = codes({"baseline_passed": True, "stability": "unstable"})
        # A file that failed on the original was not run twice, so it carries the code of one that did not repeat.
        self.assertEqual((failed[:2], differed, heavy), (["not_passing_on_original", "not_repeated_identically"],
                                                         ["not_repeated_identically"], ["not_repeated_identically", "not_light"]))
        measure = performance.normalize({"enabled": True})
        line = lambda name, **case: performance.explained({"function": name, **case}, measure)
        (main_dir / "designed-tests.json").write_text(json.dumps({"rejected": [
            refusal("extra", 1, heavy),
            refusal("extra", 2, failed),  # a judgement, not load: it failed on the original
            refusal("extra", 2, [*failed, "not_light"]),  # and so is one that failed slowly
            refusal("core", 1, differed),
            refusal("core", 1, ["no_performance_criterion", line("bench_parse", reason="too_noisy", noise_percent=31.0),
                                line("bench_dump", reason="slowdown_not_detected", slowed_percent=0.7),
                                line("bench_load", reason="fails_on_original", error_type="ValueError")], performance="time"),
            refusal("core", 2, ["reviewer_veto", "bench_x: too_noisy: is what a reviewer wrote"], performance="count"),
            refusal("extra", 1, ["benchmark_not_a_criterion", line("bench_walk", reason="slowed_run_stopped")],
                    performance="time")]}))
        bench = self.base / "kept" / "bench_kept.py"
        bench.parent.mkdir()
        bench.write_text("def bench_a():\n    pass\n")
        case = lambda name, why: {"function": name, "measures": "the time of one call", **performance._criterion(None, why)}
        (main_dir / performance.CONTRACT).write_text(json.dumps(performance.build_contract(
            self.base / "kept", measure, "0" * 40, {"kind": "local"}, [{
                "path": "bench_kept.py", "kind": "time", "capability": "core", "check": {"name": "performance-core-1"},
                "cases": [{"function": "bench_a", "measures": "one call", "criterion": True},
                          case("bench_b", "budget_exhausted"), case("bench_c", "slowdown_not_detected")]}],
            {}, 1.0)))
        (main_dir / job_tools.JOURNAL).write_text("".join(json.dumps(entry) + "\n" for entry in (
            {"kind": "op", "tool": "capture_baseline", "started_at": "2026-11-27T10:00:00+00:00"},
            {"kind": "op", "tool": "design_leaf_tests", "started_at": "2026-11-27T10:30:00+00:00"})))
        ctx = SimpleNamespace(config=main, job_dir=main_dir)

        def listed(status, ended):
            (main_dir / pair.BESIDE).unlink(missing_ok=True)
            (draft_dir / "public.json").write_text(json.dumps(
                {**read(draft_dir / "public.json"), "status": status, "events": [{"time": ended, "message": "x"}]}))
            with patch.object(execution.checks_api, "_load_baseline", return_value={"results": results}):
                tools.list_beside_draft(ctx)
            return tools.beside_draft(main)
        baseline = [{"gate": "baseline", "item": "check-1", "reason": "timed_out"},
                    {"gate": "baseline", "item": "check-2", "reason": "unstable_output"}]
        design = [{"gate": "design", "item": "extra, round 1", "reason": "not_light"},
                  {"gate": "design", "item": "core, round 1", "reason": "not_repeated_identically"},
                  {"gate": "performance", "item": "core, round 1", "reason": "too_noisy"},
                  {"gate": "performance", "item": "extra, round 1", "reason": "slowed_run_stopped"},
                  {"gate": "performance", "item": "perf-2 (core)", "reason": "budget_exhausted"}]
        # The draft job still works: everything the freeze lost so far fell beside it.
        self.assertEqual(listed("running", "2026-11-27T09:59:00+00:00"), baseline + design)
        [event] = [event for event in read(main_dir / "public.json")["events"] if "beside_draft_job" in event.get("codes", [])]
        self.assertIn("lost 7 decisions to time or to instability (2 of the baseline, 2 of the design, 3 of the performance)",
                      event["message"])
        self.assertEqual(event["phase"], "restoring")  # the phase of the import's own events, which follow it
        self.assertNotIn(names[0], json.dumps(tools.beside_draft(main)))  # by number: a public record names no check
        # It ended between the baseline's capture and the design: the design's decisions were not beside it.
        self.assertEqual(listed("draft_ready", "2026-11-27T10:15:00+00:00"), baseline)
        # It had ended before any gate began: nothing is listed, and no second event is made.
        self.assertEqual(listed("draft_ready", "2026-11-27T09:00:00+00:00"), [])
        self.assertEqual(read(main_dir / pair.BESIDE), {"schema_version": 1, "draft_ended": "2026-11-27T09:00:00+00:00",
                                                         "decisions": []})
        self.assertEqual(len([event for event in read(main_dir / "public.json")["events"]
                              if "beside_draft_job" in event.get("codes", [])]), 2)
        # Written once: a second import of a job that was stopped in between lists nothing anew.
        with patch.object(tools, "_lost", side_effect=AssertionError("read again")):
            tools.list_beside_draft(ctx)
        # A paused draft job works no more than an ended one: what the freeze lost after it paused is not beside it.
        self.assertEqual(listed("paused", "2026-11-27T10:15:00+00:00"), baseline)
        # A step counts from its first call that ran: a refused call started nothing, and a later call of the
        # step (a second design call, after the draft job ended) does not move what the first began.
        (main_dir / job_tools.JOURNAL).write_text("".join(json.dumps(entry) + "\n" for entry in (
            {"kind": "op", "tool": "capture_baseline", "status": "ok", "started_at": "2026-11-27T10:00:00+00:00"},
            {"kind": "op", "tool": "design_leaf_tests", "status": "blocked", "started_at": "2026-11-27T10:05:00+00:00"},
            {"kind": "op", "tool": "design_leaf_tests", "status": "ok", "started_at": "2026-11-27T10:30:00+00:00"},
            {"kind": "op", "tool": "design_leaf_tests", "status": "ok", "started_at": "2026-11-27T11:30:00+00:00"})))
        self.assertEqual(listed("draft_ready", "2026-11-27T10:15:00+00:00"), baseline)
        self.assertEqual(listed("draft_ready", "2026-11-27T11:00:00+00:00"), baseline + design)
        # A draft job that was never made (the submission said pair_not_made): nothing worked beside this job,
        # nothing is listed, and the result names no draft job.
        self.assertEqual(tools.local_result(main)["draft_job_id"], draft["job_id"])
        (main_dir / pair.BESIDE).unlink()
        kept = self.base / "draft-kept"
        shutil.move(draft_dir, kept)
        with patch.object(execution.checks_api, "_load_baseline", return_value={"results": results}):
            tools.list_beside_draft(ctx)
        self.assertFalse((main_dir / pair.BESIDE).exists())
        result = tools.local_result(main)
        self.assertEqual((result["place"], result["draft_job_id"], result["beside_draft"]), ("here", None, []))
        shutil.move(kept, draft_dir)
        # No other job lists anything: a draft job, a pair that checks on a node.
        for config in (draft, {**main, "pair": {key: value for key, value in main["pair"].items() if key != "place"}}):
            other = Path(config["job_dir"])
            (other / pair.BESIDE).unlink(missing_ok=True)
            tools.list_beside_draft(SimpleNamespace(config=config, job_dir=other))
            self.assertFalse((other / pair.BESIDE).exists())

    def test_a_local_pair_says_which_way_its_sessions_processes_are_kept_apart(self):
        self.machine(processes=pair.ISOLATED)
        _, job, main, draft = self.local()
        self.assertEqual((job["pair"]["processes"], main["pair"]["processes"], draft["pair"]["processes"]),
                         ("isolated",) * 3)
        [first] = [event for event in job["events"] if "pair_started" in event.get("codes", [])]
        self.assertEqual(first["codes"], ["pair_started", "local_pair", "processes_isolated"])
        self.assertIn("runs in a process space of its own and sees no process of the other job (processes: isolated)",
                      first["message"])

    def test_a_codex_session_of_an_isolated_local_pair_is_started_in_a_process_space_of_its_own(self):
        # A Claude Code adapter's session is started by the sandbox program, which gives it a process space of
        # its own where the machine can make one. A Codex session had no such wrapper: it gets the same options.
        from nanolize import check_sandbox, codex_boundary
        argv = ["codex", "exec", "--sandbox", "workspace-write", "-"]
        plain = codex_boundary.launch(argv, self.base)
        with patch.object(check_sandbox, "program", return_value="/usr/bin/bwrap"):
            self.assertEqual(codex_boundary.launch(argv, self.base, apart=True),
                             ["/usr/bin/bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev", "--unshare-pid",
                              "--proc", "/proc", "--die-with-parent", "--", *plain])
            # A command of another program (a Claude Code adapter, which makes that space itself) stays as it is.
            adapter = [sys.executable, "-m", "nanolize.runners.claude_author"]
            self.assertEqual(codex_boundary.launch(adapter, self.base, apart=True), adapter)
        with patch.object(check_sandbox, "program", return_value=None):
            self.assertEqual(codex_boundary.launch(argv, self.base, apart=True), plain)
        # Asked for by the pair's record: a job of an isolated local pair, and no other job.
        self.machine(processes=pair.ISOLATED)
        _, _, main, draft = self.local()
        for config in (main, draft):
            self.assertTrue(execution._isolated(config))
            self.assertEqual(codex_boundary.local_pair(Path(config["job_dir"]) / "controller" / "0001" / "run"), "isolated")
        told = {**main, "pair": {**main["pair"], "processes": "by_instruction"}}
        self.assertEqual([execution._isolated(config) for config in (told, {"root": main["root"]})], [False, False])

    def test_the_mode_is_found_by_trying_the_sandbox_program(self):
        from nanolize import check_sandbox, confinement
        for program, made, mode in (("/usr/bin/bwrap", "own", pair.ISOLATED), ("/usr/bin/bwrap", "shared", pair.BY_INSTRUCTION),
                                    (None, "own", pair.BY_INSTRUCTION)):
            with patch.object(check_sandbox, "program", return_value=program), \
                    patch.object(confinement, "processes", return_value=made):
                self.assertEqual(pair.processes(), mode, (program, made))

    def test_a_pair_is_called_isolated_only_where_that_is_known_of_every_runner_of_the_job(self):
        # "isolated" in a pair's records is a promise of every session. Where it cannot be known of a runner,
        # the sessions are kept apart by instruction, which needs nothing of the machine (review I7).
        from types import SimpleNamespace
        from nanolize import check_sandbox, codex_boundary, confinement
        settings = self.base / "claude-runners.json"
        adapter = lambda name: [sys.executable, "-P", "-m", "nanolize.runners.claude_" + name, "--settings", str(settings)]
        codex, tried = ["codex", "exec", "--sandbox", "workspace-write", "-"], []

        def starts(answer):
            return patch.object(codex_boundary, "sandbox_starts_apart",
                                side_effect=lambda program, environment=None: tried.append((program, environment)) or answer)
        with patch.object(check_sandbox, "program", return_value="/usr/bin/bwrap"), \
                patch.object(confinement, "processes", return_value="own"):
            worker = {"PATH": "/usr/bin"}
            # A Codex session makes a sandbox of its own for every command, which has to start inside the
            # process space the session is put in: tried once for a program, in a worker's environment.
            with starts(True):
                self.assertEqual(pair.processes([codex, codex, None], worker), pair.ISOLATED)
            with starts(False):
                self.assertEqual(pair.processes([codex], worker), pair.BY_INSTRUCTION)
            self.assertEqual(tried, [("codex", worker), ("codex", worker)])
            # A Claude Code adapter isolates its sessions itself, unless its settings switch its sandbox off.
            settings.write_text(json.dumps({"model": "m"}))
            self.assertEqual(pair.processes([adapter("author"), adapter("role")]), pair.ISOLATED)
            settings.write_text(json.dumps({"sandbox": "bwrap", "role": {"sandbox": "none"}}))
            self.assertEqual((pair.processes([adapter("author")]), pair.processes([adapter("author"), adapter("role")])),
                             (pair.ISOLATED, pair.BY_INSTRUCTION))
            settings.unlink()
            self.assertEqual(pair.processes([adapter("author")]), pair.BY_INSTRUCTION)  # settings that cannot be read
            # A runner of the owner's own: nothing says how it starts its session.
            self.assertEqual(pair.processes([[sys.executable, "runner.py"]]), pair.BY_INSTRUCTION)
        with patch.object(check_sandbox, "program", return_value="/usr/bin/bwrap"), \
                patch.object(confinement, "processes", return_value="shared"), \
                patch.object(codex_boundary, "sandbox_starts_apart", side_effect=AssertionError("not asked")):
            self.assertEqual(pair.processes([codex]), pair.BY_INSTRUCTION)
        # What is tried: the command line's own sandbox command inside the wrapper, under the permission
        # profile of a call, from a workspace, in the environment it is given. Before: its default sandbox,
        # from "/", in the server's environment, which is not what a session gets.
        ran = []

        def run(argv, **options):
            ran.append((argv, options))
            return SimpleNamespace(returncode=0)
        with patch.object(check_sandbox, "program", return_value="/usr/bin/bwrap"), \
                patch.object(codex_boundary.subprocess, "run", run):
            self.assertTrue(codex_boundary.sandbox_starts_apart("codex", {"PATH": "/worker/bin"}))
        [(argv, options)] = ran
        wrapper = ["/usr/bin/bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev", "--unshare-pid", "--proc", "/proc",
                   "--die-with-parent", "--"]
        self.assertEqual((argv[:len(wrapper) + 2], argv[-2:]), ([*wrapper, "codex", "sandbox"], ["--", "/bin/true"]))
        self.assertIn("default_permissions=", " ".join(argv))  # a call's profile, not the command line's default
        self.assertEqual((options["env"]["PATH"], Path(options["cwd"]).name, "TMPDIR" in options["env"]),
                         ("/worker/bin", "workspace", True))
        with patch.object(check_sandbox, "program", return_value=None):
            self.assertFalse(codex_boundary.sandbox_starts_apart("codex"))  # nothing to try with: not isolated
        # The wrapper's command inside an argv, and any other command as it is (the very object).
        self.assertEqual(codex_boundary.unwrapped([*wrapper, "codex", "exec"]), ["codex", "exec"])
        self.assertIs(codex_boundary.unwrapped(codex), codex)

    def test_the_submission_asks_with_every_runner_of_the_job_and_says_what_was_never_confirmed(self):
        from nanolize import codex_boundary
        codex = ["codex", "exec", "--sandbox", "workspace-write", "-"]
        self.machine(processes=pair.ISOLATED)
        with patch.object(codex_boundary, "runner_commands", return_value=[codex, None]):
            _, job, main, draft = self.local()
        commands, environment = pair.processes.call_args.args
        self.assertEqual((commands, "PYTHONPATH" in environment), ([codex, None], True))  # a worker's environment
        # A pair whose Codex sessions are isolated says, in both jobs' records and the result, that no whole
        # Codex session was ever run inside the wrapper.
        self.assertEqual((main["pair"]["warnings"], draft["pair"]["warnings"]), ([pair.UNCONFIRMED], [pair.UNCONFIRMED]))
        self.assertIn("a whole Codex session inside it has not been run on any machine yet", tools.local_result(main)["warnings"][0])
        [first] = [event for event in job["events"] if "local_pair" in event.get("codes", [])]
        self.assertIn(pair.UNCONFIRMED, first["message"])
        # Not said of a pair that is kept apart by instruction, nor of one without a Codex runner.
        self.machine(processes=pair.BY_INSTRUCTION)
        with patch.object(codex_boundary, "runner_commands", return_value=[codex]):
            self.assertNotIn("warnings", self.local("told")[2]["pair"])
        self.machine(processes=pair.ISOLATED)
        self.assertNotIn("warnings", self.local("plain")[2]["pair"])

    def test_a_role_of_a_local_pair_is_started_as_its_pair_says_and_reads_the_notice(self):
        # Through the real path (effort_runner.run_agent with a runner that only records what it was given):
        # the prompt the runner received, and the command it was started with. Before, the tests asked the two
        # helpers one by one, and passed with run_agent as it was before the change (review I5).
        from nanolize import check_sandbox, effort_runner, prompts
        notice = prompts.text("shared.other_processes")
        schema = {"type": "object", "properties": {"done": {"type": "boolean"}}, "required": ["done"],
                  "additionalProperties": False}
        script = self.base / "role.py"
        script.write_text("import json, pathlib, sys\nsys.stdin.read()\n"
                          "pathlib.Path(sys.argv[1]).write_text(json.dumps({'done': True}))\n")
        fake = self.base / "bin"
        fake.mkdir()
        for name, body in (("codex", "#!/bin/sh\ncat > /dev/null\n"),  # never the real command line: no model is asked
                           ("wrapper", "#!/bin/sh\nwhile [ \"$1\" != \"--\" ]; do shift; done\nshift\nexec \"$@\"\n")):
            (fake / name).write_text(body)
            (fake / name).chmod(0o700)
        codex = [str(fake / "codex"), "exec", "--sandbox", "workspace-write", "-"]

        def called(config, argv, name):
            workspace = self.base / ("workspace-" + name)
            workspace.mkdir()
            record = Path(config["job_dir"]) / "design" / "round-1" / name / "runner"
            effort_runner.run_agent("test_designer", workspace, "the payload", schema, record,
                                    config={"runner_argv": argv, "synthetic": True, "run_timeout": 30})
            return (record / "prompt.txt").read_text(), read(record / "request.json")
        plain = [sys.executable, str(script), "{result_path}"]
        self.machine()
        _, _, told, _ = self.local("told")
        prompt, request = called(told, plain, "a")
        self.assertTrue(prompt.endswith(prompts.text("shared.isolation") + "\n" + notice + "\n"))
        self.assertEqual(request["process_space"], "as the runner makes it")
        # A Codex session of a pair that is kept apart by instruction: told, and started as it always was.
        prompt, request = called(told, codex, "b")
        self.assertEqual((prompt.endswith(notice + "\n"), request["argv"][:2]), (True, codex[:2]))
        # In a pair whose sessions are isolated the Codex session is started by the sandbox program.
        self.machine(processes=pair.ISOLATED)
        _, _, apart, _ = self.local("apart")
        with patch.object(check_sandbox, "program", return_value=str(fake / "wrapper")):
            prompt, request = called(apart, codex, "c")
        self.assertEqual((request["argv"][:2], request["argv"][12:14], request["process_space"], prompt.endswith(notice + "\n")),
                         ([str(fake / "wrapper"), "--bind"], codex[:2], "own", True))
        # No session of a pair that checks on a node, or of a single job, is told or wrapped.
        self.submit()
        alone = Path(self.main["job_dir"]).parent / ("9" * 32)
        alone.mkdir()
        single = {**{key: value for key, value in self.main.items() if key != "pair"}, "job_id": "9" * 32, "job_dir": str(alone)}
        (alone / "config.json").write_text(json.dumps(single))
        for config, name in ((self.main, "d"), (single, "e")):
            prompt, request = called(config, codex, name)
            self.assertEqual((notice in prompt, request["argv"][:2], "process_space" in request), (False, codex[:2], False))

    def test_a_codex_author_of_an_isolated_pair_is_started_by_the_sandbox_program_and_a_trial_as_the_job_will(self):
        from nanolize import check_sandbox, codex_boundary, effort_runner, prompts, runner_trial
        self.machine(processes=pair.ISOLATED)
        _, _, main, draft = self.local()
        started = []

        def process(config, deadline, authoring, log_path, paths, prompt, protected, argv, environment):
            started.append(argv)
            return 0
        authoring = Path(main["job_dir"]) / "authoring"
        (authoring / "worktree").mkdir(parents=True)
        paths = {"worktree": str(authoring / "worktree")}
        codex = ["codex", "exec", "--sandbox", "workspace-write", "--cd", paths["worktree"], "-"]

        def author(config, program="/usr/bin/bwrap"):
            del started[:]
            with patch.object(execution, "_author_process", process), patch.object(check_sandbox, "program", return_value=program):
                execution._run_author(config, time.time() + 60, authoring, authoring / "log", paths, "prompt", {}, codex)
            return started[0]
        argv = author(main)
        self.assertEqual((argv[:2], codex_boundary.unwrapped(argv)[:2]), (["/usr/bin/bwrap", "--bind"], ["codex", "exec"]))
        told = {**main, "pair": {**main["pair"], "processes": "by_instruction"}}
        self.assertEqual(author(told)[:2], ["codex", "exec"])
        # The sandbox program that was found at the submission is gone: the session starts without it, and the
        # job says that its record is not what this session got.
        (Path(main["job_dir"]) / "public.json").write_text(json.dumps(
            {**read(Path(main["job_dir"]) / "public.json"), "status": "running", "phase": "authoring"}))
        self.assertEqual(author(main, program=None)[:2], ["codex", "exec"])
        [event] = [event for event in read(Path(main["job_dir"]) / "public.json")["events"]
                   if "session_not_isolated" in event.get("codes", [])]
        self.assertIn("is not started in a process space of its own", event["message"])
        # A job's trial of its runners starts its sessions as the job will (its records lie outside the job,
        # so the job's pair record is handed on), and tells them what the job's sessions are told.
        self.assertEqual([runner_trial._beside(config) for config in (main, told, {"root": "/x"})],
                         ["isolated", "by_instruction", None])
        seen = {}

        def run_agent(role, workspace, prompt, schema, run, **options):
            seen[role] = options.get("beside")
            return {"status": "completed", "usage": {}}
        directory = self.base / "trial"
        (directory / "c").mkdir(parents=True)
        with patch.object(effort_runner, "run_agent", run_agent):
            runner_trial._agent("controller", {"runner_argv": codex}, {}, "p", directory / "c", 30, None,
                                beside=runner_trial._beside(main))
        self.assertEqual(seen, {"controller": "isolated"})
        prompts_seen = []
        with patch.object(execution, "_run_author", lambda limits, deadline, workspace, log, paths, prompt, *rest:
                          prompts_seen.append(prompt) or 0), patch.object(execution, "_runner_usage", return_value=None):
            (directory / "a").mkdir()
            runner_trial._author({**main, "runner_argv": codex}, directory / "a", 30, None)
        self.assertTrue(prompts_seen[0].endswith(prompts.text("shared.other_processes") + "\n"))

    def test_an_owner_who_keeps_the_checks_here_gets_a_local_pair_too_where_no_scheduler_is_installed(self):
        self.machine(found={"kind": "local", "reason": "configured"})
        _, job, main, _ = self.local(check_executor={"kind": "local", "workers": 2})
        self.assertEqual((job["pair"]["place"], check_executor._settings(main)), ("here", {"kind": "local", "workers": 2}))

    def test_what_stays_refused_for_an_owner_who_asks_for_two_jobs(self):
        # A scheduler that is installed and cannot be used is a cluster with a fault, as before (the refusals
        # of a compute node: SubmissionTests). Windows keeps no job's files from another's sessions.
        installed = check_executor.scheduler_installed
        self.machine(installed=True)
        with self.assertRaisesRegex(ValueError, "only where none of the scheduler's commands is on this server's PATH"):
            self.controller(strategy="controller", controller_policy=self.POLICY, pair="on")
        self.assertFalse(pair.local_possible())
        with patch.object(check_executor, "scheduler_installed", return_value=False):
            self.assertTrue(pair.local_possible())
            with patch.object(pair.os, "name", "nt"):
                self.assertFalse(pair.local_possible())
        # A scheduler is installed where any one of its commands is found.
        self.assertEqual((installed(which=lambda name: None),
                          installed(which=lambda name: "/usr/bin/sinfo" if name == "sinfo" else None)), (False, True))

    def test_checks_of_selected_capabilities_that_need_a_gpu_this_machine_has_not_keep_a_local_pair_from_being_made(self):
        # The main job's own checks run here, so a check that declares GPUs would pause it for a decision a
        # main job may not take: said at the submission, before any job exists, with the step that settles it.
        self.machine()
        for check in self.manifest["checks"]:
            check["gpus"] = 1
        self.write_author()
        with patch.object(check_executor, "gpu_here", return_value=False):
            owner = self.controller(strategy="controller", controller_policy=self.POLICY, pair="on")
            with patch.object(owner, "_launch"), self.assertRaisesRegex(
                    ValueError, "pair on cannot be had here: 1 check of the selected capabilities .* declare GPUs, which "
                                "this machine has not.* Settle them before the Submit: leave those capabilities out "
                                "of the selection where it can \\(one that a required capability or a pin needs stays "
                                "selected\\), or take the checks out of the manifest"):
                owner.submit(self.selection(owner), "gpu")
        self.assertFalse((self.state / "jobs").exists())
        with patch.object(check_executor, "gpu_here", return_value=True), patch.object(owner, "_launch"):
            self.assertEqual(owner.submit(self.selection(owner), "gpu")["pair"]["place"], "here")

    def test_a_gpu_check_of_a_capability_the_selection_leaves_out_refuses_no_pair_and_stops_no_job(self):
        # Before: any check of the manifest that declares GPUs refused the pair on a machine without one, also a
        # check of a capability that is not selected (which a host leaves out because it cannot be verified
        # here), and an unattended host then started one job (review I4). A job's own gate stopped for it too.
        self.machine()
        self.manifest["checks"].append({"name": "extra-gpu", "argv": [sys.executable, "-c", "pass"],
                                        "capabilities": ["extra"], "gpus": 1})
        with patch.object(check_executor, "gpu_here", return_value=False):
            owner, job, main, draft = self.local()
            self.assertEqual(self.selection(owner)["excluded"], ["extra"])  # the fixture's selection leaves it out
            self.assertEqual((job["pair"]["place"], main["unselected_gpu_checks"], draft["unselected_gpu_checks"]),
                             ("here", ["extra-gpu"], ["extra-gpu"]))
            for config in (main, draft):
                self.assertEqual(check_executor.unrunnable_kinds(config), {})
                self.assertEqual([check["name"] for check in check_executor.declared_checks(config, "behavior")],
                                 ["core-contract"])
            execution._unrunnable_gate(main)  # the main job is not stopped for a check it never runs
            # A single job alike: its gate asked its owner about a check of a capability it does not hold.
            single = self.controller(strategy="controller", controller_policy=self.POLICY)
            with patch.object(single, "_launch"):
                one = read(self.state / "jobs" / single.submit(self.selection(single), "single")["job_id"] / "config.json")
            self.assertEqual(one["unselected_gpu_checks"], ["extra-gpu"])
            execution._unrunnable_gate(one)
            with self.assertRaises(execution.ChecksUnrunnable):  # what it was held to before
                execution._unrunnable_gate({key: value for key, value in one.items() if key != "unselected_gpu_checks"})
        # Saved jobs with the key load as theirs; a job whose selection retires no such check has no key.
        execution.ExecutionController.from_saved(self.state, main["job_id"], allow_execution=True)
        execution.ExecutionController.from_saved(self.state, draft["job_id"], allow_execution=True)
        self.manifest["checks"].pop()
        other = self.controller(strategy="controller", controller_policy=self.POLICY)
        with patch.object(other, "_launch"):
            plain = read(self.state / "jobs" / other.submit(self.selection(other), "plain")["job_id"] / "config.json")
        self.assertNotIn("unselected_gpu_checks", plain)


class DraftJobTests(PairJobs, unittest.TestCase):
    def test_a_draft_job_leaves_out_checks_this_machine_cannot_execute_and_a_main_job_is_never_asked(self):
        for check in self.manifest["checks"]:
            check["gpus"] = 1
        with patch.object(check_executor, "gpu_here", return_value=False):
            self.submit()
            # Before: the draft job's one baseline runs here, so the gate of its first step stopped it for
            # its owner before it wrote anything, and the main job's import found it paused and gave it up.
            self.assertIs(self.draft["exclude_unrunnable_checks"], True)
            execution._unrunnable_gate(self.draft)
            record = read(Path(self.draft["job_dir"]) / execution.UNRUNNABLE)
            self.assertEqual((record["excluded"], list(record["kinds"])), (True, ["behavior"]))
            with self.assertRaises(execution.ChecksUnrunnable):  # what it was held to before
                execution._unrunnable_gate({key: value for key, value in self.draft.items()
                                            if key != "exclude_unrunnable_checks"})
            # It is still what follows from its main job's configuration.
            execution.ExecutionController.from_saved(self.state, self.draft["job_id"], allow_execution=True)
            # A main job is not asked to decide on checks: the answer chooses what its baseline and tests are
            # made in, and the draft job's authors write meanwhile.
            main = Path(self.main["job_dir"])
            execution._update_public(main, lambda record: execution._paused(record, "Checks cannot run here.",
                                                                            waits_for="checks_unrunnable"))
            with self.assertRaisesRegex(ValueError, "The main job of a pair takes no decision on its checks"):
                self.owner.resume(self.main["job_id"], exclude_unrunnable=True)
        # Where this machine has a GPU nothing is left out of a draft job's baseline.
        shutil.rmtree(self.state)
        with patch.object(check_executor, "gpu_here", return_value=True):
            self.submit()
        self.assertNotIn("exclude_unrunnable_checks", self.draft)

    def test_a_draft_job_ends_when_its_first_implementation_is_saved(self):
        self.submit()
        self.frozen(self.draft)
        # Its freeze is the workspace, one baseline and the seal; nothing is designed or validated.
        self.assertEqual([(entry["tool"], entry["outcome"]) for entry in self.ops(self.draft)
                          if entry["outcome"] != "not_run"],
                         [("create_workspace", "created"), ("capture_baseline", "ready"), ("seal_contract", "done")])
        blocked = self.call(self.draft, "finish_draft")
        self.assertEqual((blocked["outcome"], blocked["reason"]), ("blocked", "The draft job has no saved candidate yet"))
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        unsaved = self.call(self.draft, "finish_draft")
        self.assertEqual(unsaved["outcome"], "blocked", unsaved)  # drafts no save took are no candidate
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        ready = self.call(self.draft, "finish_draft")
        state = read_state(self.draft)
        record = next(item for item in ledger.candidates(state) if item["id"] == "candidate-1")
        self.assertEqual(ready, {"outcome": "ready", "candidate_id": "candidate-1", "scopes": ["scope-1"], "files": 2,
                                 "generated_sha256": execution.records.digest(record["archive"]["files"])})
        self.assertEqual(pair.draft_ready(state), {key: value for key, value in ready.items() if key != "outcome"})
        self.assertEqual(state.checkpoint["progress"], state.progress)  # sealed
        public = self.status(self.draft)
        self.assertEqual((public["status"], public["phase"], public["resume_available"], public["result"]),
                         ("draft_ready", "draft_ready", False,
                          {"status": "draft_ready", "candidate_id": "candidate-1", "scopes": 1, "files": 2}))
        # The job has ended: a resume answers with its status and starts nothing, and a second call seals
        # nothing more (it only says again what is sealed).
        with patch.object(self.owner, "_launch") as launched:
            self.assertEqual(self.owner.resume(self.draft["job_id"])["status"], "draft_ready")
        launched.assert_not_called()
        sealed = (Path(self.draft["job_dir"]) / "checkpoint.json").read_bytes()
        self.assertEqual(self.call(self.draft, "finish_draft"), ready)
        self.assertEqual((Path(self.draft["job_dir"]) / "checkpoint.json").read_bytes(), sealed)

    def test_a_draft_job_whose_worker_died_between_the_seal_and_its_record_is_ready_all_the_same(self):
        self.submit()
        self.frozen(self.draft)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        with patch.object(tools, "_ready_event", side_effect=fixture_crash), self.assertRaises(Crash):
            self.call(self.draft, "finish_draft")
        state = read_state(self.draft)
        self.assertEqual((pair.draft_ready(state)["candidate_id"], self.status(self.draft)["status"]),
                         ("candidate-1", "running"))  # sealed as ready, and its record does not say so
        # The main job takes what is sealed, whatever the draft job's record came to say meanwhile.
        execution._event(Path(self.draft["job_dir"]), "failed", "The execution worker stopped.", status="failed")
        self.frozen(self.main)
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")
        # And a draft job that is launched again says what it owes: its mainline is done at once.
        shutil.rmtree(self.state)
        self.submit()
        self.frozen(self.draft)
        self.call(self.draft, "run_agent", instructions="good util")
        self.call(self.draft, "save_candidate", reason="The first implementation")
        with patch.object(tools, "_ready_event", side_effect=fixture_crash), self.assertRaises(Crash):
            self.call(self.draft, "finish_draft")
        tools.settle_draft(self.draft)
        public = self.status(self.draft)
        self.assertEqual((public["status"], public["result"]["candidate_id"]), ("draft_ready", "candidate-1"))
        tools.settle_draft(self.draft)  # said once
        self.assertEqual(len([event for event in self.status(self.draft)["events"] if event["phase"] == "draft_ready"]), 1)
        tools.settle_draft(self.main)  # nothing for any other job
        self.assertEqual(self.status(self.main)["status"], "queued")

    def test_a_draft_job_delivers_nothing_and_only_a_draft_job_finishes_a_draft(self):
        self.submit()
        self.written()
        for name, params in (("select_candidate", {"candidate_id": "candidate-1", "reason": "x"}), ("deliver", {"reason": "x"})):
            refused = self.call(self.draft, name, **params)
            self.assertEqual(refused["outcome"], "blocked", name)
            self.assertIn("never delivers", refused["reason"])
        self.frozen(self.main)
        self.assertEqual(self.call(self.main, "finish_draft"),
                         {"outcome": "blocked", "reason": "Only the draft job of a pair ends this way"})
        self.assertEqual(self.call(self.draft, "import_draft"),
                         {"outcome": "blocked", "reason": "Only the main job of a pair imports a draft"})


class ImportTests(PairJobs, unittest.TestCase):
    def test_the_main_job_takes_the_draft_as_its_first_candidate_once(self):
        self.submit()
        ready = self.written()
        self.frozen(self.main)
        main_dir, draft_dir = Path(self.main["job_dir"]), Path(self.draft["job_dir"])
        sealed_draft = (draft_dir / "checkpoint.json").read_bytes()
        result = self.step(self.main, "import_draft")
        draft = {"job_id": self.draft["job_id"], "candidate_id": "candidate-1", "scopes": ["scope-1"], "files": 2,
                 "generated_sha256": ready["generated_sha256"]}
        self.assertEqual({key: value for key, value in result.items() if key != "waited_seconds"},
                         {"outcome": "imported", "candidate_id": "candidate-1", "attempt": 1, "draft": draft,
                          "protected": []})
        state = read_state(self.main)
        # The job's first candidate: one author attempt of mode initial, integrated and sealed in one checkpoint
        # with the import's record; nothing else of the draft job is in the job (no workspace, no second candidate).
        self.assertEqual((state.checkpoint["phase"], state.progress["author_attempts"], ledger.candidate(state)),
                         ("edited", 1, "candidate-1"))
        self.assertEqual(state.checkpoint["progress"], state.progress)
        [made] = [item["made"] for item in ledger.candidates(state)]
        self.assertEqual((made["by"], made["mode"], made["draft"]), ("author", "initial", draft))
        self.assertEqual(pair.import_state(state)["outcome"], "imported")
        self.assertFalse((main_dir / "implementation-workspaces").exists())
        self.assertEqual(((main_dir / "worktree" / "core.py").read_text(), (main_dir / "worktree" / "util.py").exists()),
                         (GOOD, True))
        # The ledger names the draft job, its candidate, its files, what its authors used and were lent, and the
        # sealed import names that record.
        artifact = tools.ledger_record(state)
        self.assertEqual({key: artifact[key] for key in ("draft_job_id", "candidate_id", "scopes", "generated_sha256",
                                                         "lending")},
                         {"draft_job_id": self.draft["job_id"], "candidate_id": "candidate-1", "scopes": ["scope-1"],
                          "generated_sha256": ready["generated_sha256"], "lending": source_reference.granted(draft_dir)})
        self.assertEqual(sorted(artifact["files"]), ["core.py", "util.py"])
        self.assertEqual(artifact["author_usage"]["calls"], len(execution.author_usage(draft_dir)))
        operation = next(entry for entry in self.ops(self.main) if entry["tool"] == "import_draft")
        self.assertEqual([item["kind"] for item in operation["artifacts"]][:1], ["draft_import"])
        codes = [code for event in self.status(self.main)["events"] for code in event.get("codes", [])]
        self.assertEqual(codes, ["pair_started", "contract_sealed", "draft_imported"])
        # Nothing of the draft job changed, and nothing it observed came along: the job compares by itself.
        self.assertEqual((draft_dir / "checkpoint.json").read_bytes(), sealed_draft)
        self.assertEqual(ledger.latest(state, "verification"), (None, None))
        self.assertEqual(self.call(self.main, "compare_behavior")["outcome"], "checks_passed")
        # Made once: a second call changes nothing, and neither does one after another launch of the job.
        again = self.step(self.main, "import_draft")
        self.assertEqual((again["outcome"], again["reason"]),
                         ("blocked", "This job's import of its draft is made (imported); it is made once"))
        begin_session(main_dir, "resume")
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "blocked")
        self.assertEqual([item["id"] for item in ledger.candidates(read_state(self.main))], ["candidate-1"])
        self.assert_original_unchanged()

    def test_nothing_is_imported_and_nothing_is_called_by_hand_before_the_main_jobs_seal(self):
        self.submit()
        self.written()
        main_dir = Path(self.main["job_dir"])
        begin_session(main_dir, "test")
        for name in freeze.NEXT_ORDER:
            # The mainline itself is told to seal first; whoever calls by hand is told why nothing is taken.
            early = self.step(self.main, "import_draft")
            self.assertEqual(early["outcome"], "blocked", name)
            self.assertIn("nothing of the draft job reaches this job before its tests are fixed", early["reason"])
            for tool, params in (("import_draft", {}), (name, {}), ("flag_check", {"check": "check-1", "reason": "x"}),
                                 ("design_leaf_tests", {"leaves": []}), ("capture_baseline", {"force": True})):
                by_hand = self.call(self.main, tool, **params)
                self.assertEqual(by_hand["outcome"], "blocked", tool)
                self.assertIn("only the job's own steps change it", by_hand["reason"], tool)
            self.assertEqual(self.call(self.main, "get_run_state")["outcome"], "ok")  # a query is answered
            self.assertFalse((main_dir / "authoring").exists() and any(
                path.suffix == ".py" for path in (main_dir / "authoring").iterdir()))
            self.assertNotEqual(self.step(self.main, name)["outcome"], "blocked", name)
        # Sealed: a call by hand is what it is in any job, the import among them.
        self.assertEqual(self.call(self.main, "flag_check", check="check-1", reason="Pins a detail")["outcome"], "recorded")
        self.assertEqual(self.call(self.main, "import_draft")["outcome"], "imported")

    def test_a_draft_that_is_not_what_its_job_sealed_is_not_imported_and_the_job_writes_itself(self):
        self.submit()
        self.written()
        self.frozen(self.main)
        archive = Path(self.draft["job_dir"]) / "candidates" / "candidate-1"
        (archive / "core.py").write_text(GOOD + "FORGED = 1\n")  # changed after the draft job sealed it
        result = self.step(self.main, "import_draft")
        self.assertEqual(result, {"outcome": "unavailable", "why": "mismatch",
                                  "draft": {"job_id": self.draft["job_id"], "status": "draft_ready"}})
        state = read_state(self.main)
        self.assertEqual((pair.import_state(state)["outcome"], state.progress["author_attempts"], ledger.candidate(state),
                          self.drafts(Path(self.main["job_dir"]) / "authoring"), tools.ledger_record(state)),
                         ("unavailable", 0, None, {}, None))
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "blocked")  # final
        self.assertEqual(self.call(self.main, "run_agent", instructions="good")["outcome"], "completed")
        self.assertEqual(self.call(self.main, "save_candidate", reason="Its own")["candidate_id"], "candidate-1")

    def test_a_draft_job_that_is_not_this_jobs_partner_for_the_same_original_is_not_imported(self):
        # Each of what makes the draft job this job's: the commit, the manifest, the selection, the owner, the
        # partner it names, its role, and that its progress is what its checkpoint sealed.
        changes = {
            "another commit": lambda config: {**config, "base_commit": "0" * 40},
            "another manifest": lambda config: {**config, "manifest": {**config["manifest"], "goal": "Another"}},
            "another selection": lambda config: {**config, "selection": {**config["selection"], "retain_percent": 77.0}},
            # The two selections are compared whole: no field of one is left out of the comparison.
            "a field more in its selection": lambda config: {**config, "selection": {**config["selection"], "extra": True}},
            "another owner": lambda config: {**config, "owner_profile": "f" * 64},
            "another partner": lambda config: {**config, "pair": {**config["pair"], "partner_job_id": "9" * 32}},
            "no draft job": lambda config: {**config, "pair": {**config["pair"], "role": "main"}},
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                shutil.rmtree(self.state, ignore_errors=True)
                self.submit()
                self.written()
                self.frozen(self.main)
                path = Path(self.draft["job_dir"]) / "config.json"
                path.write_text(json.dumps(change(self.draft)))
                with patch.object(pair, "controller") as owner:  # its status read: the draft job says it is ready
                    owner.return_value.status.return_value = {"status": "draft_ready"}
                    result = self.step(self.main, "import_draft")
                # A job that is no draft job has sealed no draft: there is no candidate to take.
                self.assertEqual((result["outcome"], result["why"]),
                                 ("unavailable", "no_candidate" if name == "no draft job" else "mismatch"), name)
                self.assertEqual(self.drafts(Path(self.main["job_dir"]) / "authoring"), {})
        shutil.rmtree(self.state, ignore_errors=True)
        self.submit()
        self.written()
        self.frozen(self.main)
        progress = Path(self.draft["job_dir"]) / "rewrite-progress.json"
        progress.write_text(json.dumps({**read(progress), "author_attempts": 9}))  # written after its checkpoint
        self.assertEqual(self.step(self.main, "import_draft")["why"], "mismatch")

    def test_a_draft_job_that_failed_was_cancelled_or_is_paused_is_not_waited_for(self):
        for status, why in (("failed", "failed"), ("cancelled", "cancelled"), ("paused", "paused")):
            with self.subTest(status=status):
                shutil.rmtree(self.state, ignore_errors=True)
                self.submit()
                self.frozen(self.draft)
                self.frozen(self.main)
                execution._event(Path(self.draft["job_dir"]), status, "stopped", status=status)
                result = self.step(self.main, "import_draft")
                self.assertEqual((result["outcome"], result["why"], result["draft"]["status"]), ("unavailable", why, status))
                # A draft job that only waited is ended: nobody has a use for what it would still write.
                self.assertEqual(self.status(self.draft)["status"], "cancelled" if status == "paused" else status)

    def test_the_wait_ends_when_its_time_is_over_and_the_draft_job_is_cancelled(self):
        self.submit()
        self.frozen(self.draft)
        self.frozen(self.main)
        # The draft job is still writing (its record says running) and this job's time is all but over.
        execution._event(Path(self.draft["job_dir"]), "refactoring", "writing", status="running")
        self.main["deadline_epoch"] = execution.time.time() + 0.4
        from nanolize import job_runner
        with patch.object(tools, "POLL", 0.05), patch.object(job_runner, "serve") as served, \
                patch.object(self.owner.__class__, "cancel", autospec=True, return_value={}) as cancelled:
            result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result["why"]), ("unavailable", "timed_out"))
        self.assertEqual(cancelled.call_args.args[1], self.draft["job_id"])  # it stops spending
        # While it waited, the job's worker answered its owner's queries (before: none, for as long as it waited).
        self.assertTrue(served.called)
        self.assertEqual(served.call_args.kwargs, {"beside": True})
        codes = [code for event in self.status(self.main)["events"] for code in event.get("codes", [])]
        self.assertEqual(codes, ["pair_started", "contract_sealed", "draft_awaited", "draft_unavailable"])

    def test_the_owners_hold_is_taken_during_the_wait_and_a_resumed_job_waits_again(self):
        from nanolize import job_runner
        self.submit()
        self.frozen(self.draft)
        self.frozen(self.main)
        execution._event(Path(self.draft["job_dir"]), "refactoring", "writing", status="running")
        job_runner.hold(Path(self.main["job_dir"]))
        with patch.object(tools, "POLL", 0.05), self.assertRaises(execution.JobHeld):
            self.step(self.main, "import_draft")
        stopped = self.ops(self.main)[-1]
        self.assertEqual((stopped["tool"], stopped["status"]), ("import_draft", "stopped"))
        self.assertIsNone(pair.import_state(read_state(self.main)))  # nothing was made
        # The draft job finishes meanwhile; the resumed job's next call imports it.
        job_runner.release(Path(self.main["job_dir"]))
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good")["outcome"], "completed")
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        self.assertEqual(self.call(self.draft, "finish_draft")["outcome"], "ready")
        begin_session(Path(self.main["job_dir"]), "resume")
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "imported")

    def test_files_integration_refuses_are_named_and_the_next_author_is_told(self):
        self.submit(max_attempts=3)
        self.written()
        self.frozen(self.main)
        refusal = rewrite.GeneratedOutputRejected("Generated output was refused: util.py",
                                                  {"verifier_owned": ["util.py"]})
        with patch.object(rewrite, "integrate", side_effect=refusal):
            result = self.step(self.main, "import_draft")
        self.assertEqual({key: result[key] for key in ("outcome", "attempt", "reason", "codes", "rejected_paths")},
                         {"outcome": "rejected", "attempt": 1, "reason": "integration_rejected",
                          "codes": ["integration_rejected", "verifier_owned"], "rejected_paths": ["util.py"]})
        state = read_state(self.main)
        # Sealed as a refused attempt of the first implementation; the drafts stay for the call that follows.
        self.assertEqual((state.checkpoint["phase"], state.checkpoint["attempt"], state.progress["author_attempts"],
                          state.progress["rejected_attempts"], ledger.candidate(state)), ("frozen", 1, 1, 1, None))
        self.assertEqual(pair.import_state(state)["outcome"], "rejected")
        self.assertEqual(sorted(self.drafts(Path(self.main["job_dir"]) / "authoring")), ["core.py", "util.py"])
        self.assertEqual(tools.ledger_record(state)["draft_job_id"], self.draft["job_id"])  # the drafts are the draft job's
        self.assertEqual(self.step(self.main, "import_draft")["outcome"], "blocked")
        self.assertEqual(self.call(self.main, "run_agent", instructions="clean")["outcome"], "completed")
        seen = read(Path(self.main["job_dir"]) / "authoring" / ".nanolize-rewrite" / "seen-1.json")
        self.assertEqual(seen["rejected_output"]["categories"], {"verifier_owned": ["util.py"]})

    def test_a_draft_over_the_owners_limits_is_sent_back_as_an_authors_own_drafts_are(self):
        from nanolize import original_overlap
        self.submit(max_attempts=3, original_overlap={"mode": "on", "max_rewrites": 1})
        self.written()
        self.frozen(self.main)
        over = {"reason": original_overlap.REASON, "message": "These drafts repeat the original.", "percent": 80,
                "listed_functions": [{"path": "core.py", "function": "read", "percent": 80}]}
        with patch.object(original_overlap, "observe", return_value=True), \
                patch.object(original_overlap, "gate", return_value=over):
            result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result["reason"], result["original_overlap"]["percent"]),
                         ("rejected", original_overlap.REASON, 80))
        # Not thrown away: the drafts stay, and the author that follows rewrites what is named.
        self.assertEqual(sorted(self.drafts(Path(self.main["job_dir"]) / "authoring")), ["core.py", "util.py"])

    def test_an_import_whose_worker_died_before_anything_was_sealed_leaves_nothing_and_is_made_again(self):
        self.submit()
        self.written()
        self.frozen(self.main)
        main_dir = Path(self.main["job_dir"])
        # The worker dies when the draft's files are in the job's workspace and nothing is sealed yet.
        with patch.object(tools, "save", side_effect=fixture_crash):
            with self.assertRaises(Crash):
                self.step(self.main, "import_draft")
        state = read_state(self.main)
        self.assertEqual((pair.import_state(state), state.progress["author_attempts"], ledger.candidates(state),
                          tools.ledger_record(state), sorted(self.drafts(main_dir / "authoring"))),
                         (None, 0, [], None, ["core.py", "util.py"]))
        # Nothing of it is on record, so nothing keeps the job from importing: the next launch does.
        begin_session(main_dir, "resume")
        (main_dir / "authoring" / "left.py").write_text("LEFT = 1\n")  # what stands in the workspace is replaced
        result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result["candidate_id"], result["attempt"]), ("imported", "candidate-1", 1))
        self.assertEqual(sorted(self.drafts(main_dir / "authoring")), ["core.py", "util.py"])
        self.assertEqual(read_state(self.main).progress["author_attempts"], 1)

    def test_a_draft_whose_files_change_under_the_copy_is_no_draft_and_nothing_of_it_stays(self):
        self.submit()
        self.written()
        self.frozen(self.main)
        real = shutil.copy2

        def changing(source, target, **options):
            real(source, target, **options)
            if Path(target).name == "util.py":
                Path(target).write_text("CHANGED = 1\n")

        with patch.object(shutil, "copy2", changing):
            result = self.step(self.main, "import_draft")
        # Before: an integrity error of the main job's own, which ends it for good, for a fault of the draft;
        # and an import that took nothing left what it had copied for the job's own author to start on.
        self.assertEqual((result["outcome"], result["why"]), ("unavailable", "mismatch"))
        self.assertEqual(sorted(self.drafts(Path(self.main["job_dir"]) / "authoring")), [])
        self.assertEqual(self.status(self.main)["status"], "running")  # the job goes on, and writes by itself

    def test_an_import_whose_worker_died_before_its_outcome_was_sealed_is_read_from_the_job(self):
        for refused in (False, True):
            with self.subTest(refused=refused):
                shutil.rmtree(self.state, ignore_errors=True)
                self.submit(max_attempts=3)
                self.written()
                self.frozen(self.main)
                refusal = rewrite.GeneratedOutputRejected("Generated output was refused: util.py",
                                                          {"verifier_owned": ["util.py"]})
                with patch.object(tools, "_sealed", side_effect=fixture_crash), \
                        patch.object(rewrite, "integrate", **({"side_effect": refusal} if refused else {"wraps": rewrite.integrate})):
                    with self.assertRaises(Crash):
                        self.step(self.main, "import_draft")
                state = read_state(self.main)
                self.assertEqual(state.progress[pair.IMPORT]["outcome"], "pending")
                found = pair.import_state(state)
                # The record names the call that made it, and the import's own artifact, which that call's
                # line names too: how the mainline tells this line from one of a wait that was stopped.
                line = self.ops(self.main)[-1]
                self.assertEqual((line["tool"], found["operation"]), ("import_draft", line["id"]))
                self.assertIn(found["artifact"], [item["id"] for item in line["artifacts"]])
                # The record is completed from the job: what the journal line would have said.
                if refused:
                    self.assertEqual((found["outcome"], found["attempt"], found["reason"], found["codes"],
                                      found["rejected_paths"], ledger.candidate(state)),
                                     ("rejected", 1, "integration_rejected", ["integration_rejected", "verifier_owned"],
                                      ["util.py"], None))
                else:
                    self.assertEqual((found["outcome"], found["attempt"], found["candidate_id"], ledger.candidate(state)),
                                     ("imported", 1, "candidate-1", "candidate-1"))
                self.assertEqual((state.progress["author_attempts"], found["draft"]["scopes"]), (1, ["scope-1"]))
                self.assertEqual(tools.ledger_record(state)["draft_job_id"], self.draft["job_id"])
                self.assertEqual(self.step(self.main, "import_draft")["outcome"], "blocked")  # made: never a second time
                # It stays what that save left, whatever the job does next. Before: read from the job's
                # current candidate, so a refused import read as imported once the job's own author had
                # saved, and an imported one named every later candidate as the draft's.
                self.assertEqual(self.call(self.main, "run_agent", instructions="good util")["outcome"], "completed")
                self.assertEqual(self.call(self.main, "save_candidate", reason="The job's own")["candidate_id"],
                                 "candidate-2")
                self.assertEqual(pair.import_state(read_state(self.main)), found)


class ByHandTests(PairJobs, unittest.TestCase):
    """The import where no worker of the main job runs: a step by hand, and a fork."""

    def held(self):
        """A pair whose two jobs are frozen and paused, as after their owner's hold; their directories."""
        self.submit()
        for config in (self.draft, self.main):
            self.frozen(config)
        main, draft = (Path(config["job_dir"]) for config in (self.main, self.draft))
        for path in (main, draft):
            execution._update_public(path, lambda record: execution._paused(record, "Held."))
        return main, draft

    def test_a_step_by_hand_neither_waits_for_the_draft_job_nor_gives_it_up(self):
        from nanolize import job_debug
        main, draft = self.held()
        [taken] = job_debug.step(main, 1, allow_execution=True)
        # Before: the held main job's next step, taken by hand, found the draft job paused by the same
        # hold, sealed that no draft is imported and cancelled the draft job.
        self.assertEqual((taken["tool"], taken["result"]["outcome"]), ("import_draft", "blocked"), taken)
        self.assertIn("has not ended for this pair (paused)", taken["result"]["reason"])
        self.assertEqual((self.status(self.draft)["status"], pair.import_state(read_state(self.main))), ("paused", None))
        if "scratch" in self.main:  # a call by hand leaves no directory behind, as a launch leaves none
            self.assertFalse(Path(self.main["scratch"]).exists())
        # Nor one that stopped because the main job did (its worker's end cancels the draft job): a resume
        # of the main job brings it back, so by hand it is not given up either.
        execution._event(draft, "cancelled", "Stopped with its main job.", status="cancelled", resume_available=True)
        [taken] = job_debug.step(main, 1, allow_execution=True)
        self.assertEqual((taken["result"]["outcome"], pair.import_state(read_state(self.main))), ("blocked", None))
        self.assertIn("has not ended for this pair (cancelled)", taken["result"]["reason"])
        # Once the draft job has ended, by hand too the import takes what it ended with.
        execution._event(draft, "failed", "stopped", status="failed", resume_available=False)
        [taken] = job_debug.step(main, 1, allow_execution=True)
        self.assertEqual((taken["result"]["outcome"], taken["result"]["why"]), ("unavailable", "failed"), taken)

    def test_a_hold_of_the_pair_is_taken_before_the_draft_job_is_judged(self):
        self.submit()
        for config in (self.draft, self.main):
            self.frozen(config)
        self.owner.hold(self.main["job_id"])
        # The draft job was between two steps and took the hold at once.
        execution._update_public(Path(self.draft["job_dir"]), lambda record: execution._paused(record, "Held."))
        # Before: the wait read the draft job's record first, found it paused and gave it up, with the
        # main job's own hold waiting two lines further down.
        with self.assertRaises(execution.JobHeld):
            self.step(self.main, "import_draft")
        self.assertEqual((pair.import_state(read_state(self.main)), self.status(self.draft)["status"]), (None, "paused"))

    def test_a_fork_of_the_main_job_takes_a_draft_that_is_ready_and_ends_nothing_of_the_pair(self):
        from nanolize import job_debug
        main, draft = self.held()
        fork = Path(job_debug.fork(main, self.base / "fork")["fork"])
        forked = read(fork / "config.json")
        if "scratch" in self.main:  # its checks' trees in a directory of its own
            self.assertEqual(Path(forked["scratch"]).parent, Path(self.main["scratch"]).parent)
            self.assertTrue(Path(forked["scratch"]).name.startswith(self.main["job_id"] + "-fork-"))
        [taken] = job_debug.step(fork, 1, allow_execution=True)
        # Before: the fork has the main job's id and its pair, so its import gave the real draft job up
        # and cancelled it under the real main job.
        self.assertEqual((taken["tool"], taken["result"]["outcome"], taken["result"]["why"]),
                         ("import_draft", "unavailable", "fork"), taken)
        self.assertEqual((self.status(self.draft)["status"], pair.import_state(read_state(self.main))), ("paused", None))
        # A draft that is ready is taken by a fork as by the job: read, never changed.
        execution._event(draft, "refactoring", "Resumed.", status="running", reopen=True)
        self.assertEqual(self.call(self.draft, "run_agent", instructions="good util")["outcome"], "completed")
        self.assertEqual(self.call(self.draft, "save_candidate", reason="The first implementation")["outcome"], "done")
        self.assertEqual(self.call(self.draft, "finish_draft")["outcome"], "ready")
        second = Path(job_debug.fork(main, self.base / "second")["fork"])
        [taken] = job_debug.step(second, 1, allow_execution=True)
        self.assertEqual((taken["tool"], taken["result"]["outcome"]), ("import_draft", "imported"), taken)
        self.assertEqual((self.status(self.draft)["status"], pair.import_state(read_state(self.main))),
                         ("draft_ready", None))


class ControlTests(PairJobs, unittest.TestCase):
    """What the owner does to the main job reaches its draft job."""

    def test_a_cancelled_main_job_cancels_its_draft_job_and_a_cancelled_draft_job_leaves_the_main_job(self):
        self.submit()
        result = self.owner.cancel(self.main["job_id"])
        self.assertEqual((result["status"], self.status(self.draft)["status"]), ("cancelled", "cancelled"))
        shutil.rmtree(self.state)
        self.submit()
        self.assertEqual(self.owner.cancel(self.draft["job_id"])["status"], "cancelled")
        self.assertEqual(self.status(self.main)["status"], "queued")  # its import finds the draft job as it is
        self.frozen(self.main)
        self.assertEqual(self.call(self.main, "import_draft")["why"], "cancelled")

    def test_the_two_jobs_hold_together(self):
        from nanolize import job_runner
        self.submit()
        self.owner.hold(self.main["job_id"])
        self.assertEqual([job_runner.holding(Path(config["job_dir"])) for config in (self.main, self.draft)], [True, True])
        # A hold of the draft job alone leaves the main job running.
        shutil.rmtree(self.state)
        self.submit()
        self.owner.hold(self.draft["job_id"])
        self.assertEqual([job_runner.holding(Path(config["job_dir"])) for config in (self.main, self.draft)], [False, True])

    def test_a_resumed_main_job_takes_its_draft_job_along_until_the_import_is_made(self):
        self.submit()
        for config in (self.main, self.draft):  # both stopped resumably, as after their owner's hold
            self.frozen(config)
            execution._update_public(Path(config["job_dir"]), lambda record: execution._paused(record, "Held."))
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        # The draft job before the main job starts: the main job's worker goes straight to its import, and
        # must find a draft job that is under way, not one that is still paused (which it would give up).
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list],
                         [self.draft["job_id"], self.main["job_id"]])
        self.assertEqual(self.status(self.draft)["status"], "queued")
        # A draft job that cannot be resumed (here: one whose outcome is final) does not keep the main job
        # from going on, and the main job's record says so.
        for config in (self.main, self.draft):
            execution._update_public(Path(config["job_dir"]), lambda record: execution._paused(record, "Held."))
        execution._event(Path(self.draft["job_dir"]), "failed", "stopped", status="failed", resume_available=False)
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.main["job_id"]])
        said = [event for event in self.status(self.main)["events"] if "draft_not_resumed" in event.get("codes", [])]
        self.assertEqual(len(said), 1)
        self.assertIn("this job writes the first implementation itself", said[0]["message"])
        # One whose worker is still stopping is not given up: the owner resumes the pair again in a moment.
        for config in (self.main, self.draft):
            execution._update_public(Path(config["job_dir"]), lambda record: execution._paused(record, "Held."))
        real = self.owner.resume

        def stopping(job_id, **options):
            if job_id == self.draft["job_id"]:
                raise RuntimeError("The job's worker is still stopping; resume it again in a moment")
            return real(job_id, **options)

        with patch.object(self.owner, "resume", stopping), patch.object(self.owner, "_launch") as launched:
            with self.assertRaisesRegex(RuntimeError, "cannot be resumed now. .*resume it again in a moment"):
                stopping(self.main["job_id"])
        launched.assert_not_called()
        self.assertEqual(self.status(self.main)["status"], "paused")
        execution._update_public(Path(self.draft["job_dir"]), lambda record: execution._paused(record, "Held."))
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual(len(launched.call_args_list), 2)
        # Once the import is made, whatever its outcome, the draft job is left as it is.
        execution._event(Path(self.draft["job_dir"]), "failed", "stopped", status="failed", resume_available=True)
        self.assertEqual(self.call(self.main, "import_draft")["outcome"], "unavailable")
        execution._update_public(Path(self.main["job_dir"]), lambda record: execution._paused(record, "Held."))
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.main["job_id"]])

    def test_a_resume_of_the_pair_takes_back_a_hold_the_draft_jobs_worker_has_not_taken(self):
        from nanolize import job_runner
        self.submit()
        self.frozen(self.main)
        main, draft = (Path(config["job_dir"]) for config in (self.main, self.draft))
        # The draft job's worker is alive: its record is as new as a worker keeps it. The record was written at
        # the Submit and no worker runs in this test, so after a freeze of more than five seconds (a busy
        # machine) it read as a worker that is gone, which is given no hold: the test then failed for its
        # own speed.
        os.utime(draft / "public.json")
        self.owner.hold(self.main["job_id"])
        self.assertEqual([job_runner.holding(main), job_runner.holding(draft)], [True, True])
        # The hold is the owner's of the main job: nothing says that the owner stopped the draft job itself.
        self.assertEqual([(main / execution.OWNER_STOP).is_file(), (draft / execution.OWNER_STOP).is_file()],
                         [True, False])
        # The main job stopped at once; the draft job's author is still in its call.
        execution._update_public(main, lambda record: execution._paused(record, "Held."))
        os.utime(draft / "public.json")
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.main["job_id"]])
        # Before: the draft job's hold stayed, it paused when its author's call ended, and the main
        # job's import gave it up and cancelled it.
        self.assertFalse(job_runner.holding(draft))
        self.assertEqual(self.status(self.draft)["status"], "queued")
        # A draft job whose worker took the hold and is on its way out is not given up either.
        self.owner.hold(self.main["job_id"])
        execution._update_public(main, lambda record: execution._paused(record, "Held."))
        os.utime(draft / "public.json")
        with patch.object(self.owner, "_stopping", return_value=True), patch.object(self.owner, "_launch") as launched:
            with self.assertRaisesRegex(RuntimeError, "still stopping; resume the main job again in a moment"):
                self.owner.resume(self.main["job_id"])
        launched.assert_not_called()

    def test_a_draft_job_is_not_resumed_for_a_main_job_whose_resume_is_refused(self):
        self.submit()
        self.frozen(self.draft)
        main, draft = (Path(config["job_dir"]) for config in (self.main, self.draft))
        execution._event(main, "failed", "stopped", status="failed", resume_available=False)
        execution._event(draft, "cancelled", "Stopped with its main job.", status="cancelled", resume_available=True)
        with patch.object(self.owner, "_launch") as launched:
            with self.assertRaises(execution.ResumeUnavailable):
                self.owner.resume(self.main["job_id"])
        # Before: the draft job was resumed first, and wrote the whole first implementation for nobody.
        launched.assert_not_called()
        self.assertEqual(self.status(self.draft)["status"], "cancelled")

    def test_a_visitor_who_stopped_a_pair_resumes_both_and_the_owners_stop_of_the_draft_job_alone_stands(self):
        self.submit()
        for config in (self.main, self.draft):
            self.frozen(config)
        main, draft = (Path(config["job_dir"]) for config in (self.main, self.draft))
        self.owner.cancel(self.main["job_id"], visitor=True)
        # The main job's worker passes its end on as it settles its record: the call it makes.
        pair.controller(self.main).cancel(self.draft["job_id"], with_main=True)
        # Before: that call recorded an owner's stop on the draft job, which no visitor may resume.
        self.assertEqual([(path / execution.OWNER_STOP).is_file() for path in (main, draft)], [False, False])
        for path in (main, draft):
            execution._event(path, "cancelled", "Stopped.", status="cancelled", resume_available=True)
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"], visitor=True)
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list],
                         [self.draft["job_id"], self.main["job_id"]])
        # The owner stops the draft job by its own id: a resume of the main job leaves it so and says it.
        self.owner.cancel(self.draft["job_id"])
        self.assertTrue((draft / execution.OWNER_STOP).is_file())
        execution._event(draft, "cancelled", "Stopped.", status="cancelled", resume_available=True)
        execution._update_public(main, lambda record: execution._paused(record, "Held."))
        with patch.object(self.owner, "_launch") as launched:
            self.owner.resume(self.main["job_id"])
        self.assertEqual([call.args[0]["job_id"] for call in launched.call_args_list], [self.main["job_id"]])
        self.assertEqual(self.status(self.draft)["status"], "cancelled")
        said = [event["message"] for event in self.status(self.main)["events"] if "draft_not_resumed" in event.get("codes", [])]
        self.assertIn("stays stopped, as its owner stopped it by its own id", said[-1])

    def test_a_draft_job_that_did_not_take_a_cancel_or_a_hold_is_named_on_the_main_jobs_record(self):
        self.submit()
        real = self.owner.hold

        def refusing(job_id, **options):
            if job_id == self.draft["job_id"]:
                raise OSError("its record could not be written")
            return real(job_id, **options)

        with patch.object(self.owner, "hold", refusing):
            refusing(self.main["job_id"])
        [said] = [event for event in self.status(self.main)["events"] if "draft_not_reached" in event.get("codes", [])]
        self.assertIn(self.draft["job_id"], said["message"])
        self.assertIn("did not take the hold", said["message"])
        self.assertEqual(self.status(self.main)["status"], "queued")  # an event, not another state

    def test_what_is_left_of_a_draft_job_keeps_no_review_service_alive_and_no_reset_away(self):
        from nanolize import execution_server, run_reset
        self.submit()
        started = execution.time.time() - 60
        done = lambda: execution_server._jobs_done(self.owner, {"public": False, "public_max_jobs": 1}, started)
        self.assertFalse(done())  # the main job is under way
        # The main job delivered; its import gave the draft job up, which is cancelled with a resume offered.
        execution._event(Path(self.main["job_dir"]), "completed", "Delivered.", status="completed_with_gaps",
                         result={"status": "completed_with_gaps"})
        execution._event(Path(self.draft["job_dir"]), "cancelled", "Stopped.", status="cancelled", resume_available=True)
        self.assertTrue(done())
        # A public review's quota counts submissions: a pair is one.
        self.assertTrue(execution_server._jobs_done(self.owner, {"public": True, "public_max_jobs": 1}, started))
        self.assertFalse(execution_server._jobs_done(self.owner, {"public": True, "public_max_jobs": 2}, started))
        # The second clone lies in the working root's own state: its jobs' records name one repository.
        root = self.base / "working-root"
        (root / "state" / "jobs").mkdir(parents=True)
        shutil.copytree(self.state / "jobs", root / "state" / "jobs" / "jobs")
        self.assertEqual(run_reset._recorded_repositories(root), {Path(self.main["root"]).resolve()})

    def test_a_draft_job_takes_no_revision(self):
        from nanolize import job_debug
        self.submit()
        self.written()
        with self.assertRaisesRegex(ValueError, "The draft job of a pair takes no revision: authorize it on its main job"):
            job_debug.authorize(self.draft["job_dir"], {"reason": "More checks"}, expected_revision="initial",
                                allow_execution=True)
        self.assertEqual(self.status(self.draft)["status"], "draft_ready")  # not reopened as a delivered job

    def test_a_main_jobs_checks_are_never_moved_to_this_machine(self):
        self.submit()
        self.frozen(self.main)
        execution._update_public(Path(self.main["job_dir"]), lambda record: execution._paused(
            record, "No node.", waits_for="check_executor_unavailable"))
        with self.assertRaisesRegex(ValueError, "keeps its checks on a compute node"):
            self.owner.resume(self.main["job_id"], checks_local=True)


class EarlierPairTests(PairJobs, unittest.TestCase):
    """A pair that a version with the task assessment started: both saved configurations hold that
    version's settings, switched off in the draft job's, and the selections its switch. Such a pair is
    not resumed by another version, but it stays its owner's to read, stop and remove by its ids (the
    review service and a reset load a job by its id: ExecutionController.from_saved)."""

    def earlier(self, enabled):
        """Make the submitted pair's saved configurations what that version wrote, with the assessment
        ``enabled`` by its owner; the owner's profile of both jobs is that configuration's."""
        self.submit()
        settings = {"enabled": enabled, "repetitions": 3, "concurrency": 2}
        owner = execution.ExecutionController.from_saved(self.state, self.main["job_id"])._config
        profile = records.digest({**owner, "task_effort": settings})
        for config, switched in ((self.main, enabled), (self.draft, False)):
            path = Path(config["job_dir"]) / "config.json"
            saved = read(path)
            saved.update(task_effort={**settings, "enabled": switched}, owner_profile=profile,
                         selection={**saved["selection"], "task_effort_enabled": switched})
            execution._save(path, saved)
        return profile

    def loaded(self, config):
        return execution.ExecutionController.from_saved(self.state, config["job_id"], allow_execution=True)

    def test_its_draft_job_is_read_held_cancelled_and_cleaned_up_by_its_id(self):
        from nanolize import job_runner
        for enabled in (True, False):
            with self.subTest(assessment=enabled):
                shutil.rmtree(self.state, ignore_errors=True)
                profile = self.earlier(enabled)
                draft = self.draft["job_id"]
                controller = self.loaded(self.draft)  # as the review service and a reset load it
                self.assertEqual((controller._profile, controller._config["task_effort"]["enabled"]), (profile, False))
                self.assertEqual(controller.status(draft)["status"], "queued")
                controller.hold(draft)
                self.assertTrue(job_runner.holding(Path(self.draft["job_dir"])))
                self.assertEqual(controller.cancel(draft)["status"], "cancelled")
                self.assertFalse(controller.cleanup(draft).get("cleanup_pending"))
                self.assertEqual(self.status(self.main)["status"], "queued")  # the main job is left as it is

    def test_its_main_jobs_cancel_reaches_the_draft_job(self):
        for enabled in (True, False):
            with self.subTest(assessment=enabled):
                shutil.rmtree(self.state, ignore_errors=True)
                self.earlier(enabled)
                result = self.loaded(self.main).cancel(self.main["job_id"])
                self.assertEqual((result["status"], self.status(self.draft)["status"]), ("cancelled", "cancelled"))
                self.assertFalse([event for event in self.status(self.main)["events"]
                                  if "draft_not_reached" in event.get("codes", [])])
                # And the draft job's own controller still reads it afterwards.
                self.assertEqual(self.loaded(self.draft).status(self.draft["job_id"])["status"], "cancelled")

    def test_only_those_settings_are_left_out_of_what_a_draft_job_is_held_to(self):
        self.earlier(True)
        path = Path(self.draft["job_dir"]) / "config.json"
        saved = read(path)
        for changed in ({"max_attempts": 7}, {"runner_argv": ["other"]}, {"candidate_checks": [{"name": "x", "argv": ["true"]}]}):
            with self.subTest(changed=sorted(changed)):
                execution._save(path, {**saved, **changed})
                with self.assertRaisesRegex(ValueError, "Saved owner configuration changed"):
                    self.loaded(self.draft)
        # A draft job of this version has no such settings, and one that names them where its main job
        # has none is held to its main job's configuration in everything else all the same.
        execution._save(path, saved)
        self.assertEqual(self.loaded(self.draft)._profile, saved["owner_profile"])


class TokenTests(PairJobs, unittest.TestCase):
    def usage(self, config, *tokens):
        path = Path(config["job_dir"]) / execution.AUTHOR_USAGE
        path.write_text("".join(json.dumps({"tokens": value}) + "\n" for value in tokens))

    def test_a_main_job_counts_what_its_draft_jobs_authors_used_imported_or_not(self):
        self.submit(max_total_tokens=1000)
        self.usage(self.draft, 300, 400)
        self.usage(self.main, 50)
        # No import has been made, and none may ever be: the draft was paid for all the same.
        self.assertEqual((execution._tokens_used(self.main), execution._tokens_used(self.draft)), (750, 700))
        self.assertTrue(execution._tokens_left(self.main))
        self.usage(self.draft, 300, 400, 300)
        self.assertFalse(execution._tokens_left(self.main))  # its repairs come out of what is left: nothing
        self.assertFalse(execution._tokens_left(self.draft))
        # A single job counts its own, as it always did.
        single = {key: value for key, value in self.main.items() if key != "pair"}
        self.assertEqual(execution._tokens_used(single), 50)

    def test_a_main_job_counts_the_rounds_its_draft_jobs_controller_held(self):
        """In parallel mode a draft job goes on after its first implementation and holds controller rounds
        (strategies.advice.planned). Before, the main job counted its draft job's authors and no round of
        its controller: what those rounds used was held by no count that the owner's limit on the run
        reads, so a run could use more than its owner allowed."""
        from nanolize.job_tools import _append
        self.submit(max_total_tokens=1000)
        self.usage(self.draft, 300, 400)
        self.usage(self.main, 50)
        round_ = lambda number, tokens: {"kind": "decision", "session": 1, "tool": "controller", "caller": "strategy:controller",
                                         "status": "ok", "outcome": "applied",
                                         "result": {"round": number, "outcome": "applied", "calls": [], "tokens": tokens}}
        _append(Path(self.draft["job_dir"]), round_(1, 120))
        _append(Path(self.main["job_dir"]), round_(1, 20))
        # The draft job counts its own, the main job both jobs': authors and rounds alike.
        self.assertEqual((execution._tokens_used(self.draft), execution._tokens_used(self.main)), (820, 890))
        self.assertTrue(execution._tokens_left(self.main))
        _append(Path(self.draft["job_dir"]), round_(2, 110))
        self.assertEqual(execution._tokens_used(self.main), 1000)
        self.assertFalse(execution._tokens_left(self.main))  # the draft job's rounds alone spent what was left
        # A round that reported no usage counts nothing, in either job.
        _append(Path(self.draft["job_dir"]), {**round_(3, None), "result": {"round": 3, "outcome": "unavailable"}})
        self.assertEqual(execution._tokens_used(self.main), 1000)
        single = {key: value for key, value in self.main.items() if key != "pair"}
        self.assertEqual(execution._tokens_used(single), 70)

    def test_an_import_takes_no_tokens_and_is_made_although_the_limit_is_spent(self):
        self.submit(max_total_tokens=1000)
        self.written()
        self.usage(self.draft, 2000)  # the draft job's authors used more than the whole limit
        self.frozen(self.main)
        self.assertFalse(execution._tokens_left(self.main))
        self.assertEqual(self.call(self.main, "import_draft")["outcome"], "imported")
        # What follows that costs tokens is refused, as in any job at its limit.
        refused = self.call(self.main, "run_agent", role="repair")
        self.assertEqual((refused["outcome"], refused["reason"]),
                         ("blocked", "The owner's token limit is spent: no further author call"))

    def test_the_owners_token_limit_bounds_no_session_of_the_freeze(self):
        # Pinned: the limit is on what authors and the controller report. If a designer or a reviewer were
        # bounded by it, a draft job that costs much could cut the main job's test design short, and an
        # author's result would shape the tests. Whoever makes the freeze read the limit meets this test.
        from nanolize import baseline_guard, capability_verification, leaf_test_design, leaf_test_validity
        from nanolize.job_tools import freeze as steps
        for module in (leaf_test_design, leaf_test_validity, baseline_guard, capability_verification, steps):
            source = Path(module.__file__).read_text()
            for name in ("_tokens_left", "_tokens_used", "max_total_tokens", "TokenBudgetExceeded"):
                self.assertNotIn(name, source, module.__name__ + " reads the owner's token limit")
        # And what the limit counts is authors' and controller rounds' usage alone.
        import inspect
        counted = inspect.getsource(execution._tokens_used)
        self.assertIn("author_usage(", counted)
        self.assertIn('"decision"', counted)
        self.assertNotIn("design", counted.split('"""')[2])


class WorkerTests(unittest.TestCase):
    """How a job of a pair's worker settles what ended it."""
    synthetic_worker = __import__("test_execution_control").ExecutionControlTests.synthetic_worker

    def setUp(self):
        import tempfile
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def settled(self, error, role=None, state="freeze under way", case=""):
        """The record a worker leaves when ``error`` ends its pipeline, and the calls made on its partner.
        ``case`` tells apart two jobs of one test that have the same role, state and kind of error."""
        self.base = self.base / (str(role) + "-" + state.replace(" ", "-") + "-" + type(error).__name__ + case)
        self.base.mkdir()
        directory = self.synthetic_worker()
        config = read(directory / "config.json")
        config.update(strategy={"name": "controller"}, job_id="e" * 32)
        if role:
            config["pair"] = {"role": role, "partner_job_id": "f" * 32, "partner_job_dir": str(self.base / "jobs" / ("f" * 32)),
                              "partner_root": str(self.base / "clone")}
        (directory / "config.json").write_text(json.dumps(config))
        if state == "freeze under way":
            (directory / "worktree").mkdir()
        if state == "checkpoint":
            (directory / "checkpoint.json").write_text("{}")
        with patch.object(execution, "_pipeline", side_effect=error), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}), \
                patch.object(pair, "controller") as partner:
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        self.base = self.base.parent
        return read(directory / "public.json"), partner

    def test_a_job_that_stops_over_a_batch_that_asked_for_gpus_names_the_check_that_asked_for_the_most(self):
        # G4: a batch asks for as many GPUs on one node as its most demanding check declares. Before: the
        # stop said that a batch did not start, and its owner could not tell which check made it wait.
        checks = [{"name": "tests/unit"}, {"name": "tests/eval-with-twelve-cards", "gpus": 12}, {"name": "tests/render", "gpus": 1}]

        def stopped(asked, cause=check_executor.QUEUE_LIMIT, plan=None, role="main", state="freeze under way", case=""):
            def pipeline(config):
                if plan is not None:
                    (Path(config["job_dir"]) / "plan.json").write_text(json.dumps({"manifest": {"checks": plan}}))
                config.update(manifest={"checks": checks}, candidate_checks=[{"name": "deliver", "gpus": 2}])
                error = check_executor.CheckExecutorUnavailable("the batch did not start within 18000 s in the queue", cause=cause)
                error.asked = asked
                raise error
            return self.settled(pipeline, role, state, case)[0]
        most = {"gpus": 12, "check": "tests/eval-with-twelve-cards", "declared": 12}
        record = stopped(most)
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"))
        message = record["events"][-1]["message"]
        self.assertIn("its draft job goes on writing meanwhile. The batch asked the scheduler for 12 GPUs on one node, as many "
                      "as its most demanding check declares: check-2 (\"gpus\": 12).", message)
        self.assertNotIn("eval-with-twelve-cards", message)  # by its number in the job's record, never by its name
        # The number is the check's place in the job's plan once it has one (designed tests come after the manifest's).
        message = stopped(most, plan=[{"name": "designed"}, *checks], case="-plan")["events"][-1]["message"]
        self.assertIn("check-3 (\"gpus\": 12)", message)
        # The owner's setting asked for more than any check declares; an owner's delivery check; a check that has no
        # number yet (a designed test in its trial); no check at all (check_executor gpus for every batch).
        for asked, words in (({"gpus": 16, "check": "tests/render", "declared": 1},
                              "for 16 GPUs on one node; the check of it that declares the most is check-3 (\"gpus\": 1)."),
                             ({"gpus": 2, "check": "deliver", "declared": 2}, ": candidate-check-1 (\"gpus\": 2)."),
                             ({"gpus": 1, "check": "contract-leaf-1", "declared": 1},
                              "for 1 GPU on one node, as many as its most demanding check declares: one that has no "
                              "number in the job's record (a designed test in its trial, an original test of the replay) "
                              "(\"gpus\": 1)."),
                             ({"gpus": 4}, "The batch asked the scheduler for 4 GPUs on one node.")):
            message = stopped(asked, case="-" + str(asked["gpus"]))["events"][-1]["message"]
            self.assertIn(words, message)
            self.assertTrue(message.endswith(".") and "tests/" not in message and "contract-leaf" not in message, message)
        # A capture that was not kept because its checks that got no GPU left nothing to judge a candidate by
        # (review F-1) pauses the main job like the batch's own error, and says that nothing of it is kept:
        # the checks that need no GPU did run.
        def unkept(config):
            config.update(manifest={"checks": checks}, job_dir=config["job_dir"])
            error = check_executor.starved(config, 2)
            error.asked = most
            raise error
        record = self.settled(unkept, "main", case="-starved")[0]
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]),
                         ("paused", "check_executor_unavailable", True))
        message = record["events"][-1]["message"]
        for words in ("did not start within the time it may wait in the scheduler's queue",
                      "without the 2 checks that did not run for want of GPUs (no_gpu_within_wait_limit)",
                      "; nothing of that capture is kept, and the freeze steps that ended are kept.",
                      "check-2 (\"gpus\": 12)"):
            self.assertIn(words, message)
        self.assertNotIn("no check ran", message)
        # A batch that asked for none says nothing of GPUs, as before, and neither does any other stop.
        self.assertNotIn("GPU", stopped(None, case="-none")["events"][-1]["message"])
        # Said in every kind of stop over such a batch: a single job that fails in its freeze, and one that waits.
        failed = stopped(most, role=None, case="-single")
        self.assertEqual(failed["status"], "failed")
        self.assertIn("check-2 (\"gpus\": 12)", failed["error"])
        waits = stopped(most, role=None, state="checkpoint", case="-checkpoint")
        self.assertEqual((waits["status"], waits.get("waits_for")), ("paused", "check_executor_unavailable"))
        self.assertIn("check-2 (\"gpus\": 12)", waits["events"][-1]["message"])

    def test_a_job_whose_request_for_gpus_the_scheduler_refuses_says_how_it_was_written_and_what_sets_it(self):
        # The first real run with GPU checks: the site's client refuses --gpus=N in its own words, and its
        # partition gives a job whole nodes of four GPUs only. Before: nothing said that the form of the
        # request and the fewest GPUs a batch asks for are the job's settings, and there were none.
        checks = [{"name": "tests/unit"}, {"name": "tests/render", "gpus": 1}]
        head = "the batch could not be submitted: Scheduler command failed: sbatch: sbatch: error: "
        form = (head + "--gpus/-G creates a job-scoped GPU request, which is temporarily disabled on this cluster. Use a "
                "per-node GPU request instead: set N to the GPUs needed on each node with --gpus-per-node=N (or "
                "--gres=gpu[:TYPE]:N)")
        policy = (head + "QOSMinGRES sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job "
                  "submit limit, user's size and/or time limits)")
        settings_say = ("Where the scheduler refuses that form of it, or gives a job no fewer GPUs than some number, a new "
                        "job's check_executor says so: gpu_request (\"gpus-per-node\" writes --gpus-per-node=N, \"gres\" "
                        "writes --gres=gpu:N) and gpu_minimum (the fewest GPUs a batch that needs any asks for).")

        def stopped(said, asked, case, cause=check_executor.REFUSED, **settings):
            def pipeline(config):
                config.update(manifest={"checks": checks}, check_executor={"kind": "slurm", **settings})
                error = check_executor._NotStarted(said, cause=cause)
                error.asked = asked
                raise error
            return self.settled(pipeline, "main", case=case)[0]
        one = {"gpus": 1, "check": "tests/render", "declared": 1}
        record = stopped(form, one, "-form")
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]),
                         ("paused", "check_executor_unavailable", True))
        message = record["events"][-1]["message"]
        # The scheduler's own words reach the owner, then what the batch asked for, how it wrote that, and the settings.
        for words in ("the scheduler refused a batch of the job's checks",
                      "Use a per-node GPU request instead: set N to the GPUs needed on each node with --gpus-per-node=N",
                      "check-2 (\"gpus\": 1)", "The request was written --gpus=1. " + settings_say):
            self.assertIn(words, message)
        self.assertNotIn("gave no answer", message)
        # In the form the owner named, for the one GPU the check declares: the site's policy refuses that.
        message = stopped(policy, one, "-policy", gpu_request="gres")["events"][-1]["message"]
        for words in ("QOSMinGRES", "Job violates accounting/QOS policy", "The request was written --gres=gpu:1. " + settings_say):
            self.assertIn(words, message)
        # With both settings the batch asks for four on account of the second, and the message says which check
        # declares what and why the batch asked for more.
        four = {"gpus": 4, "check": "tests/render", "declared": 1}
        message = stopped(policy, four, "-both", gpu_request="gpus-per-node", gpu_minimum=4)["events"][-1]["message"]
        self.assertIn("for 4 GPUs on one node; the check of it that declares the most is check-2 (\"gpus\": 1). The job's "
                      "check_executor has every batch that needs GPUs ask for 4 at least (gpu_minimum). The request was "
                      "written --gpus-per-node=4. " + settings_say, message)
        # A batch that waited its time out was not refused: the settings are not what it wants, and only why it
        # asked for four is said.
        waited = stopped("the batch did not start within 18000 s in the queue", four, "-waited",
                         cause=check_executor.QUEUE_LIMIT, gpu_minimum=4)["events"][-1]["message"]
        self.assertIn("ask for 4 at least (gpu_minimum).", waited)
        self.assertNotIn("gpu_request", waited)
        # A site's filter refuses in words of its own, which name no cause this module knows: the stop still says
        # how the request was written and what sets it (review H-4). A submission the scheduler left
        # unanswered says nothing of the kind: nothing was refused.
        filtered = (head + "lua: cli_filter: GPU jobs must request a whole node: use --gres=gpu:4 sbatch: error: cli_filter "
                    "plugin terminated with error")
        message = stopped(filtered, one, "-filter", cause=None)["events"][-1]["message"]
        for words in ("GPU jobs must request a whole node", "The request was written --gpus=1. " + settings_say):
            self.assertIn(words, message)

        def unanswered(config):
            config.update(manifest={"checks": checks}, check_executor={"kind": "slurm"})
            error = check_executor._Unanswered("the scheduler gave no answer", absent=True)
            error.asked = one
            raise error
        self.assertNotIn("gpu_request", self.settled(unanswered, "main", case="-unanswered")[0]["events"][-1]["message"])
        # The owner's gpus made the batch ask for more than its check declares (review H-2): the stop names it.
        eight = {"gpus": 8, "check": "tests/render", "declared": 1}
        message = stopped(head + "Batch job submission failed: Requested node configuration is not available", eight,
                          "-gpus", gpus=8)["events"][-1]["message"]
        self.assertIn("for 8 GPUs on one node; the check of it that declares the most is check-2 (\"gpus\": 1). The job's "
                      "check_executor has every batch ask for 8 (gpus). The request was written --gpus=8. " + settings_say,
                      message)

    def test_a_main_job_whose_node_cannot_be_used_in_its_freeze_waits_with_what_it_froze(self):
        lost = check_executor.CheckExecutorUnavailable("the batch did not start within 1200 s in the queue")
        record, partner = self.settled(lost, "main")
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]),
                         ("paused", "check_executor_unavailable", True))
        message = record["events"][-1]["message"]
        for words in ("the freeze steps that ended are kept", "its checks stay on a compute node",
                      "its draft job goes on writing"):
            self.assertIn(words, message)
        self.assertNotIn("--checks-local", message)
        partner.assert_not_called()  # the draft job writes on while its main job waits
        # What happened is said, each in words of its own. Before: every one of them was "could not be used
        # within the owner's queue limit", also a submission the scheduler never answered.
        self.assertNotIn("queue limit", message)  # this error names no cause: nothing is said of one
        self.assertIn("could not be used (the batch did not start within 1200 s in the queue); no check ran", message)
        said = {}
        for cause, raised in ((check_executor.UNANSWERED, "the batch could not be submitted: Scheduler command timed out: sbatch"),
                              (check_executor.REFUSED, "the batch could not be submitted: invalid account"),
                              (check_executor.QUEUE_LIMIT, "the batch did not start within 18000 s in the queue"),
                              (check_executor.ALLOCATION_ENDED, "the allocation ended while the batch ran"),
                              (check_executor.SCHEDULER_SILENT, "the scheduler stopped answering while the batch waited"),
                              (check_executor.NO_RESULT, "the node wrote no result (see check-batches/" + "a" * 32 + "/batch.log)"),
                              (check_executor.RAN_OUT, "the batch ran out of the 240 minutes it asked for"),
                              (check_executor.OUT_OF_MEMORY, "the scheduler ended the batch for its memory: its processes held "
                                                             "more than the 65536 MB it had asked for (see check-batches/"
                                                             + "a" * 32 + "/batch.log)"),
                              (check_executor.SEVERAL_JOBS, "the batch could not be submitted: Scheduler command timed out: "
                                                            "sbatch, and the scheduler shows 2 jobs of the batch's name"),
                              (check_executor.NOT_SENT, "the measurement was not sent: it needs 65 minutes, and partition gpu "
                                                        "lets a job run 60")):
            record, _ = self.settled(check_executor.CheckExecutorUnavailable(raised, cause=cause), "main", case="-" + cause)
            self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"), cause)
            said[cause] = record["events"][-1]["message"]
            for words in ("could not be used: ", ", and the freeze steps that ended are kept. ",
                          " A resume asks for the same" if cause in (check_executor.NOT_SENT, check_executor.OUT_OF_MEMORY)
                          else " Resume the job",
                          "its checks stay on a compute node", "its draft job goes on writing"):
                self.assertIn(words, said[cause], cause)
            self.assertNotIn("/batch.log", said[cause])  # what the executor said, as a public record may say it
            # A batch that never started ran no check; of one that started, nothing is kept.
            started = cause in (check_executor.ALLOCATION_ENDED, check_executor.SCHEDULER_SILENT, check_executor.NO_RESULT,
                                check_executor.RAN_OUT, check_executor.SEVERAL_JOBS,  # one of several jobs may have run it
                                check_executor.OUT_OF_MEMORY)
            self.assertIn("; nothing that batch ran is kept, and" if started else "; no check ran, and", said[cause], cause)
            # A public record ends a line where a path begins; the bracket that went with the path is closed.
            self.assertEqual(said[cause].count("("), said[cause].count(")"), said[cause])
        self.assertEqual(len(set(said.values())), len(said))
        for cause, words in ((check_executor.UNANSWERED, "the scheduler gave no answer when a batch of the job's checks was submitted"),
                             (check_executor.REFUSED, "the scheduler refused a batch of the job's checks (the batch could not be "
                                                      "submitted: invalid account)"),
                             (check_executor.QUEUE_LIMIT, "did not start within the time it may wait in the scheduler's queue"),
                             (check_executor.ALLOCATION_ENDED, "the scheduler job that ran a batch of the job's checks ended while "
                                                               "the batch ran"),
                             (check_executor.SCHEDULER_SILENT, "the scheduler stopped answering while a batch of the job's checks"),
                             (check_executor.NO_RESULT, "ended on its compute node without a result"),
                             (check_executor.RAN_OUT, "ran out of the time it had asked the scheduler for"),
                             (check_executor.OUT_OF_MEMORY, "the scheduler ended a batch of the job's checks because its "
                                                            "processes held more memory than the batch had asked for (the "
                                                            "scheduler ended the batch for its memory: its processes held "
                                                            "more than the 65536 MB it had asked for (see <path>))"),
                             (check_executor.SEVERAL_JOBS, "then showed more than one job of that batch's name"),
                             (check_executor.NOT_SENT, "needs longer than that partition lets a job run, so it was not sent")):
            self.assertIn(words, said[cause])
        # A measurement that was not sent is not helped by a resume, and is told so.
        self.assertIn("takes a new job whose check_executor names a gpu_partition that lets a job run that long, or none",
                      said[check_executor.NOT_SENT])
        self.assertNotIn("Resume the job", said[check_executor.NOT_SENT])
        # Several jobs of one name: that the job cancelled them is said only where the scheduler took the cancel.
        self.assertIn("the job cancelled them by that name", said[check_executor.SEVERAL_JOBS])
        several = check_executor._Unanswered("the batch could not be submitted: Scheduler command timed out: sbatch, and the "
                                             "scheduler shows 2 jobs of the batch's name", cause=check_executor.SEVERAL_JOBS)
        self.assertFalse(several.cancelled)
        record, _ = self.settled(several, "main", case="-cancel-not-taken")
        self.assertIn("it did not take the job's cancel of that name", record["events"][-1]["message"])
        self.assertNotIn("the job cancelled them", record["events"][-1]["message"])
        self.assertIn("(the node wrote no result (see <path>)); nothing that batch ran is kept", said[check_executor.NO_RESULT])
        self.assertNotIn("queue", said[check_executor.UNANSWERED])  # no queue limit was involved
        self.assertIn("Resume the job once the scheduler answers again.", said[check_executor.UNANSWERED])
        # A job that waits with a checkpoint says what happened too, before what it said: how to go on.
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(
            "the scheduler stopped answering while the batch ran", cause=check_executor.SCHEDULER_SILENT), None, "checkpoint")
        self.assertIn("could not be used: the scheduler stopped answering while a batch of the job's checks was submitted, "
                      "waited or ran (the scheduler stopped answering while the batch ran); nothing that batch ran is kept. "
                      "Resume the job once the scheduler answers again. Or move its checks to this machine (nanolize "
                      "job-resume --checks-local)", record["events"][-1]["message"])
        # A batch that the scheduler ended for its memory: what to raise or lower, and no move of the checks to
        # this machine, where as many at once would hold as much. Before: "ended on its compute node without a
        # result", "Resume the job once the cause is gone", and the offer to move.
        memory = "the scheduler ended the batch for its memory: its processes held more than the 65536 MB it had asked for"
        advice = ("Give the next job more memory for a batch (check_executor memory_mb), or fewer checks at once in as much "
                  "memory: a lower check_executor workers where the batch was one of checks, a lower check_validation "
                  "max_workers where it was the knockout matrix, and with either memory_mb at the megabytes this batch had, "
                  "since a job that names no memory asks by the most it runs at once, which may then be less than this batch "
                  "had.")
        self.assertIn(advice, said[check_executor.OUT_OF_MEMORY])
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(memory, cause=check_executor.OUT_OF_MEMORY), None,
                                 "checkpoint", "-memory")
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"))
        self.assertEqual(record["events"][-1]["message"],
                         "The compute node this job's checks run on could not be used: the scheduler ended a batch of the "
                         "job's checks because its processes held more memory than the batch had asked for (" + memory
                         + "); nothing that batch ran is kept. A resume asks for the same memory and may end the same way. "
                         + advice)
        # Where the batch had gone out once more with half the checks at once, the job says so and both numbers.
        twice = check_executor.SlurmExecutor._held_too_much(65536, "a" * 32, (16, 8))
        record, _ = self.settled(twice, None, "checkpoint", "-memory-twice")
        self.assertIn("could not be used: the scheduler ended a batch of the job's checks because its processes held more "
                      "memory than the batch had asked for, and again when the job sent it once more with half the checks "
                      "at once (the scheduler ended the batch for its memory, and again when it was sent once more with "
                      "half the checks at once: its processes held more than the 65536 MB it had asked for with 16 checks "
                      "at once and with 8 (see <path>)); nothing that batch ran is kept. A resume asks for the same memory",
                      record["events"][-1]["message"])
        self.assertNotIn("--checks-local", record["events"][-1]["message"])
        # Without a cause such a job is told what the command said, which is all its owner has to go by, and
        # the advice it always got. Second review: it was told neither a cause nor what was said.
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(
            "the batch could not be submitted: Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: "
            "Unspecified error"), None, "checkpoint", "-plain")
        self.assertEqual(record["events"][-1]["message"],
                         "The compute node this job's checks run on could not be used (the batch could not be submitted: "
                         "Scheduler command failed: sbatch: sbatch: error: Batch job submission failed: Unspecified error); "
                         "no check ran. Resume the job once the scheduler can run it again, or move its checks to this "
                         "machine (nanolize job-resume --checks-local), where its baseline is captured again.")
        # A job that created nothing yet is told what to do about the cause too, and without one what it was told.
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(
            "the batch could not be submitted: invalid account", cause=check_executor.REFUSED), None, "nothing yet")
        self.assertEqual(record["events"][-1]["message"],
                         "The compute node this job's checks were to run on could not be used: the scheduler refused a batch "
                         "of the job's checks (the batch could not be submitted: invalid account); nothing was created or "
                         "run. Resume the job once the scheduler takes such a request (a limit that was reached); what it "
                         "refuses every time (an account, a partition, a QOS the job's check_executor names) takes a new job "
                         "that names what it accepts. Or cancel it and start one with check_executor local.")
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(
            "the batch could not be submitted: Scheduler command failed: sbatch: Insane message length"), None, "nothing yet",
            "-unknown")
        self.assertEqual(record["events"][-1]["message"],
                         "The compute node this job's checks were to run on could not be used (the batch could not be "
                         "submitted: Scheduler command failed: sbatch: Insane message length); nothing was created or run. "
                         "Resume the job once the scheduler can run a batch (a resume asks again), or cancel it and start "
                         "one with check_executor local.")
        # A single job with the same stop in its freeze ends, as it did.
        record, _ = self.settled(lost)
        self.assertEqual((record["status"], record.get("waits_for"), record["resume_available"]), ("failed", None, False))

    def test_a_job_whose_batch_memory_ended_is_never_told_to_move_its_checks_whatever_ended_its_second_request(self):
        advice = ("Give the next job more memory for a batch (check_executor memory_mb, more than the 65536 MB this one "
                  "had), or fewer checks at once than the 16 the batch ran when the scheduler ended it, in as much memory: "
                  "a lower check_executor workers where the batch was one of checks, a lower check_validation max_workers "
                  "where it was the knockout matrix, and with either memory_mb 65536, since a job that names no memory "
                  "asks by the most it runs at once, which may then be less than this batch had.")
        before = ("the scheduler had ended that batch for its memory before (its processes held more than the 65536 MB it "
                  "had asked for with 16 checks at once), and this was the request the job sent once more with half of them "
                  "at once (8) and the same memory")
        waited = "the batch did not start within 12000 s in the queue"

        def late():
            error = check_executor.CheckExecutorUnavailable(waited, cause=check_executor.QUEUE_LIMIT)
            error.after_memory = {"memory_mb": 65536, "at_once": 16, "fewer": 8}
            return error
        # A job with a checkpoint whose batch was ended for its memory and whose second request, with half the
        # checks at once, did not start in its time in the queue. Before: the words of a full queue alone, and
        # the offer to move its checks to this machine, where the full number would run at once.
        record, _ = self.settled(late(), None, "checkpoint", "-after-memory")
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"))
        self.assertEqual(record["events"][-1]["message"],
                         "The compute node this job's checks run on could not be used: a batch of the job's checks did not "
                         "start within the time it may wait in the scheduler's queue (the owner's queue_timeout for the "
                         "job's first batch, ten times that for a later one); " + before + " (" + waited + "); nothing that "
                         "batch ran is kept. Resume the job once the scheduler runs batches again. A resume sends the batch "
                         "with 16 checks at once again, and once more with 8 where the scheduler ends it for its memory "
                         "again. " + advice)
        # The same end of a batch that memory had not ended is offered the move, as before.
        record, _ = self.settled(check_executor.CheckExecutorUnavailable(waited, cause=check_executor.QUEUE_LIMIT), None,
                                 "checkpoint", "-queue")
        self.assertIn("Or move its checks to this machine (nanolize job-resume --checks-local)", record["events"][-1]["message"])
        # The main job of a pair in its freeze says both too, in the words of its own stop.
        record, _ = self.settled(late(), "main", case="-after-memory")
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"))
        for words in ("for a later one); " + before + " (" + waited + "); nothing that batch ran is kept, and the freeze "
                      "steps that ended are kept. Resume the job once the scheduler runs batches again. A resume sends the "
                      "batch with 16 checks at once again", advice + " This is the main job of a pair: its checks stay on "
                      "a compute node"):
            self.assertIn(words, record["events"][-1]["message"])
        # A job that created nothing yet. Before, it was told like any such job that "nothing was created or
        # run" and to "cancel it and start one with check_executor local", where as many checks at once would
        # hold as much. (Only a probe gets there, which holds no check: the error is given by hand.)
        alone = check_executor.SlurmExecutor._held_too_much(65536, "a" * 32, (1,))
        record, _ = self.settled(alone, None, "nothing yet", "-memory")
        self.assertEqual((record["status"], record.get("waits_for")), ("paused", "check_executor_unavailable"))
        message = record["events"][-1]["message"]
        self.assertTrue(message.startswith(
            "The compute node this job's checks run on could not be used: the scheduler ended a batch of the job's checks "
            "because its processes held more memory than the batch had asked for (the scheduler ended the batch for its "
            "memory: its processes held more than the 65536 MB it had asked for, with its checks one at a time"), message)
        self.assertTrue(message.endswith(
            "; nothing that batch ran is kept. A resume asks for the same memory and may end the same way. The batch ran "
            "its checks one at a time, so only more memory for a batch (check_executor memory_mb, more than the 65536 MB "
            "this one had) helps a next job."), message)
        for untold in ("nothing was created or run", "check_executor local", "--checks-local"):
            self.assertNotIn(untold, message)
        # So is such a job whose second request ended another way.
        record, _ = self.settled(late(), None, "nothing yet", "-after-memory")
        for untold in ("nothing was created or run", "check_executor local", "--checks-local"):
            self.assertNotIn(untold, record["events"][-1]["message"])
        self.assertIn(before, record["events"][-1]["message"])

    def test_a_draft_job_that_cannot_finish_ends_failed_and_offers_no_resume(self):
        record, partner = self.settled(pair.DraftIncomplete("the author call of scope-2 failed"), "draft", "checkpoint")
        self.assertEqual((record["status"], record["resume_available"]), ("failed", False))
        self.assertIn("Its main job writes the first implementation itself", record["error"])
        partner.assert_not_called()  # a draft job stops nobody

    def test_a_main_job_that_ends_without_a_delivery_stops_its_draft_job(self):
        record, partner = self.settled(RuntimeError("a bug"), "main", "checkpoint")
        self.assertEqual(record["status"], "failed")
        partner.return_value.cancel.assert_called_once_with("f" * 32, with_main=True)
        # One that only waits for its owner lets the draft job write on.
        record, partner = self.settled(execution.JobHeld("held"), "main", "checkpoint")
        self.assertEqual(record["status"], "paused")
        partner.assert_not_called()


class SettledImportTests(PairJobs, unittest.TestCase):
    """A pair whose main job keeps or leaves out, at the end of its freeze, a capability it cannot verify here.

    The draft job wrote its files from Submit, before the main job's freeze knew: its file for that
    capability must not come into the main job's candidate (as a second, unverified implementation of
    kept code, or as code of a capability the edition says it has not), and the draft must not be
    refused for it. The whole selection (``extra`` kept), with a check of ``extra`` that is no valid
    test of it; a controller job keeps the original in a worktree of its own, so the capture after
    the settle goes through the reuse guard and is forced."""

    POLICY = {"repetitions": 2, "light_seconds": 60, "budget_seconds": 120, "strict": False}

    def selection(self, controller, percent=50):
        return {**super().selection(controller, percent), "excluded": []}

    def write_author(self):
        super().write_author()
        self.runner.write_text(self.runner.read_text() + "\nif 'extra' in actions: "
                               "(root / 'extra.py').write_text('def export(value):\\n    return str(value)\\n')\n")

    def settled(self, policy=None):
        """The pair submitted under ``policy``, the draft written (core.py and extra.py), and the main job's
        freeze as its mainline takes it: the result of its settle step."""
        self.manifest = {**self.manifest, **({"untested_capabilities": policy} if policy else {}), "checks": [
            *self.manifest["checks"],
            {"name": "extra-import", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]}
        self.submit(check_validation=dict(self.POLICY), max_attempts=3)
        self.written("good extra")
        begin_session(Path(self.main["job_dir"]), "test")
        taken = {}
        for name, params in (("create_workspace", {}), ("capture_baseline", {}), ("design_leaf_tests", {}),
                             ("settle_untested", {}), ("capture_baseline", {"force": True}), ("seal_contract", {})):
            result = self.step(self.main, name, **params)
            self.assertNotEqual(result["outcome"], "blocked", (name, result))
            taken[name] = result
        self.assertIs(taken["capture_baseline"].get("reused"), False, taken["capture_baseline"])  # the forced one
        return taken["settle_untested"]

    def test_the_drafts_file_for_a_capability_the_main_job_keeps_is_left_out_and_the_originals_is_there(self):
        self.assertEqual(self.settled("keep")["carried"], ["extra"])
        result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result.get("left_out_settled")), ("imported", ["extra.py"]), result)
        main = Path(self.main["job_dir"])
        self.assertEqual((main / "worktree" / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())
        said = [entry["message"] for entry in self.status(self.main)["events"] if entry.get("codes") == ["draft_files_left_out"]]
        self.assertEqual(len(said), 1, said)
        self.assertIn("left out of the import (extra.py)", said[0])
        from nanolize import scopes
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(read(main / "plan.json"))], [["core"]])

    def test_with_no_policy_written_the_main_job_keeps_the_capability_and_leaves_the_drafts_file_for_it_out(self):
        settled = self.settled()  # nothing written: keep, the default
        self.assertNotIn("untested_capabilities", self.manifest)
        self.assertEqual((settled["policy"], settled["carried"], settled["dropped"]), ("keep", ["extra"], []))
        # As under a stated keep: the draft's file for the capability is left out, and the original's is there.
        result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result.get("left_out_settled")), ("imported", ["extra.py"]), result)
        main = Path(self.main["job_dir"])
        self.assertEqual((main / "worktree" / "extra.py").read_bytes(), (self.root / "extra.py").read_bytes())

    def test_the_drafts_file_for_a_capability_the_main_job_leaves_out_is_not_in_its_candidate(self):
        self.assertEqual(self.settled("drop")["dropped"], ["extra"])
        result = self.step(self.main, "import_draft")
        self.assertEqual((result["outcome"], result.get("left_out_settled")), ("imported", ["extra.py"]), result)
        main = Path(self.main["job_dir"])
        self.assertFalse((main / "worktree" / "extra.py").exists())
        self.assertTrue((main / "worktree" / "core.py").is_file())

    def test_a_settle_whose_worker_died_after_its_record_is_taken_again_with_that_record(self):
        # The step writes its record, plans again and saves the plan. A worker killed between the two left a
        # record that every later plan of the job applies, beside a plan that does not hold it. The step is
        # owed again and plans with the record as it is; it does not decide anew.
        from nanolize import untested
        self.manifest = {**self.manifest, "untested_capabilities": "keep", "checks": [
            *self.manifest["checks"],
            {"name": "extra-import", "capabilities": ["extra"], "argv": [sys.executable, "-B", "-c", "import extra"]}]}
        self.submit(check_validation=dict(self.POLICY), max_attempts=3)
        begin_session(Path(self.main["job_dir"]), "test")
        for name in ("create_workspace", "capture_baseline", "design_leaf_tests"):
            self.assertNotEqual(self.step(self.main, name)["outcome"], "blocked", name)
        main = Path(self.main["job_dir"])
        record = untested.decide(read(main / "plan.json"), read(main / "baseline-result.json"))
        (main / untested.RECORD).write_text(json.dumps(record))  # as the step that died left it
        self.assertEqual(freeze.settle_owed(read_state(self.main)), record)
        self.assertNotIn("carry", read(main / "plan.json")["manifest"])
        with patch.object(untested, "decide", side_effect=AssertionError("decided anew")):
            again = self.step(self.main, "settle_untested")
        self.assertEqual((again["outcome"], again["carried"]), ("done", ["extra"]))
        self.assertEqual(read(main / "plan.json")["manifest"]["carry"], ["extra.py"])
        # And once it has returned, it is owed no more and refuses a second run.
        state = read_state(self.main)
        self.assertIsNone(freeze.settle_owed(state))
        self.assertIn("settled once", freeze._settles(state))

    def test_the_draft_job_settles_nothing(self):
        self.settled("keep")
        self.assertNotIn("settle_untested", [op["tool"] for op in self.ops(self.draft)])
        self.assertIsNone(freeze.settle_owed(read_state(self.draft)))
        from nanolize import untested
        self.assertIsNone(untested.read(self.draft["job_dir"]))
        # The draft is sealed by now, so the lines above would hold of any sealed job. What is the draft's own:
        # before its seal, with a plan and a baseline on record (as a main job has them when it settles), its
        # mainline still owes no settle, and the tool refuses a call by hand: a draft validates nothing, so
        # every capability no check names would read as unverifiable and leave its selection.
        import dataclasses
        main, draft = Path(self.main["job_dir"]), Path(self.draft["job_dir"])
        (draft / "baseline-result.json").write_text(json.dumps({
            **read(main / "baseline-result.json"), "plan_sha256": execution.scoped.plan_digest(read(draft / "plan.json"))}))
        try:
            unsealed = dataclasses.replace(read_state(self.draft), checkpoint=None)
            self.assertIsNone(freeze.capture_owed(unsealed))
            self.assertIsNone(freeze.settle_owed(unsealed))
            self.assertFalse(freeze.settle_unfinished(unsealed))
            self.assertEqual(freeze._settles(unsealed), "A draft job settles nothing: its main job decides what the "
                                                        "edition keeps and leaves out")
            # The same state in a job that is no draft owes its settle.
            alone = dataclasses.replace(unsealed, config={**unsealed.config, pair.KEY: None})
            self.assertIsNotNone(freeze.settle_owed(alone))
            self.assertIsNone(freeze._settles(alone))
        finally:
            (draft / "baseline-result.json").unlink()


class Crash(BaseException):
    """A worker that dies in the middle of a tool."""


def fixture_crash(*args, **kwargs):
    raise Crash()


if __name__ == "__main__":
    unittest.main()
