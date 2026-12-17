# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel mode's switch and its wider defaults (implementation plan, section 5, P1 and P2;
controller-tools-design 16.3 and 16.4.1).

- controller_policy parallel: enabled (false), max_agents (2 to 8, 4), speculation (1 to 4, 2) and widen
  (true), validated like the strategy's other settings, also while it is off; only a mode switched on is
  kept with the job, whole.
- Its entries: the Python API's controller_policy (the review service rebuilds the same job
  configuration from what the review sends it), nanolize review --parallel, the MCP tool's
  controller_policy and the skills' parallel=on.
- While it is on, every round's context has parallel (the settings, the run_parallel_agents groups that
  started and how many of them were speculate groups), and max_agents is run_workspace_agents' limit
  in place of max_parallel_agents.
- A job without the setting, or with enabled false, has exactly the configuration and the context it
  had before the setting existed.
- While it is on with widen, the concurrency settings the owner left unset are configured wider
  (check_validation max_workers 16, check_executor workers the CPU quota up to 16), and the review
  service keeps what the review configured. The option, the tool and the document say those numbers
  as the code has them, with the memory a batch of sixteen checks at once asks for.
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import test_execution as fixture
import test_execution_server as served
import test_job_tools as tools
import test_next_candidates as candidates
from nanolize import cli, execution, execution_server, mcp_server
from nanolize.job_tools import parallel_mode, workspaces
from nanolize.strategies import advice, controller, normalize

ROOT = Path(__file__).resolve().parents[1]
RUNNER = {"runner_argv": [sys.executable, "-c", "pass"]}  # the controller's runner for a job whose author is not codex
# The mode switched on with its defaults.
ON = {"enabled": True, "max_agents": 8, "speculation": 2, "widen": True, "layers": False}
# The settings a controller job keeps, as they were before parallel mode existed.
KEPT = {"name", "max_rounds", "max_failures", "run_timeout", "total_seconds", "total_tokens", "max_parallel_agents",
        "owner_attends", "evidence_reuse", "runner_argv"}


def group(status, kind="split", **op):
    """A journal operation of run_parallel_agents (the tool of plan P5) that ended with ``status``."""
    return {"kind": "op", "tool": "run_parallel_agents", "caller": controller.CALLER, "status": status,
            "outcome": status, "params": {"group": kind, "requests": [], "reason": "Both at once"}, "result": {}, **op}


class PolicyTests(unittest.TestCase):
    def test_the_mode_is_off_by_default_and_kept_only_when_switched_on(self):
        self.assertEqual(controller.DEFAULTS["parallel"], {**ON, "enabled": False})
        today = controller.normalize_policy(RUNNER)
        self.assertNotIn("parallel", today)
        self.assertEqual(set(today), KEPT - {"name"})
        # Off, with or without its other settings: the configuration a job without the setting has.
        for off in ({}, {"enabled": False}, {"enabled": False, "max_agents": 8, "speculation": 1, "widen": False}):
            self.assertEqual(controller.normalize_policy({**RUNNER, "parallel": off}), today, off)
        self.assertEqual(controller.normalize_policy({**RUNNER, "parallel": {"enabled": True}}),
                         {**today, "parallel": ON})
        self.assertEqual(controller.normalize_policy({**RUNNER, "parallel": {
            "enabled": True, "max_agents": 8, "speculation": 1, "widen": False}})["parallel"],
            {"enabled": True, "max_agents": 8, "speculation": 1, "widen": False, "layers": False})
        for low, high in ((2, 4), (8, 4), (4, 1), (4, 4)):
            mode = controller.normalize_policy({**RUNNER, "parallel": {"enabled": True, "max_agents": low,
                                                                        "speculation": high}})["parallel"]
            self.assertEqual((mode["max_agents"], mode["speculation"]), (low, high))
        # The owner's own value is not changed in place.
        value = {"enabled": True}
        controller.normalize_policy({**RUNNER, "parallel": value})
        self.assertEqual((value, controller.PARALLEL["enabled"]), ({"enabled": True}, False))

    def test_unknown_settings_values_out_of_range_and_other_types_are_refused_also_while_it_is_off(self):
        for mode, problem in (
                (None, "parallel must be an object"), (True, "parallel must be an object"),
                ([], "parallel must be an object"), ("on", "parallel must be an object"),
                ({"overlap": False}, "Unknown controller_policy parallel settings: overlap"),
                ({"enabled": True, "speculation_rounds": 2}, "Unknown controller_policy parallel settings: "
                                                             "speculation_rounds"),
                ({"enabled": 1}, "parallel.enabled must be true or false"),
                ({"enabled": "true"}, "parallel.enabled must be true or false"),
                ({"widen": None}, "parallel.widen must be true or false"),
                # ``layers`` is a switch as the two above are. No row held it: a text such as "false" would have
                # been kept, and read as true by the mainline, which then writes by layer for an owner who said no.
                ({"layers": 1}, "parallel.layers must be true or false"),
                ({"layers": None}, "parallel.layers must be true or false"),
                ({"enabled": True, "layers": "false"}, "parallel.layers must be true or false"),
                ({"max_agents": 1}, "parallel.max_agents must be an integer from 2 to 8"),
                ({"enabled": True, "max_agents": 9}, "parallel.max_agents must be an integer from 2 to 8"),
                ({"max_agents": 4.0}, "parallel.max_agents must be an integer from 2 to 8"),
                ({"max_agents": True}, "parallel.max_agents must be an integer from 2 to 8"),
                ({"speculation": 0}, "parallel.speculation must be an integer from 1 to 4"),
                ({"enabled": True, "speculation": 5}, "parallel.speculation must be an integer from 1 to 4"),
                ({"speculation": "2"}, "parallel.speculation must be an integer from 1 to 4")):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "controller_policy " + problem
                                                                 if problem.startswith("parallel") else problem):
                controller.normalize_policy({**RUNNER, "parallel": mode})

    def test_a_fixed_job_takes_no_parallel_mode(self):
        self.assertEqual(normalize("fixed"), {"name": "fixed"})
        with self.assertRaisesRegex(ValueError, "controller_policy applies only to strategy controller"):
            normalize("fixed", {"parallel": {"enabled": True}})
        self.assertIsNone(parallel_mode({}))  # a job saved without a strategy
        self.assertIsNone(parallel_mode({"strategy": {"name": "fixed"}}))

    def test_the_settings_are_read_by_one_helper_and_max_agents_replaces_max_parallel_agents(self):
        on = normalize("controller", {**RUNNER, "max_parallel_agents": 8, "parallel": {"enabled": True,
                                                                                         "max_agents": 2}})
        self.assertEqual(parallel_mode({"strategy": on}), {**ON, "max_agents": 2})
        self.assertEqual(workspaces.authors_at_once({"strategy": on}), 2)  # in place of 8, not the larger
        off = normalize("controller", {**RUNNER, "max_parallel_agents": 3})
        self.assertIsNone(parallel_mode({"strategy": off}))
        self.assertEqual(workspaces.authors_at_once({"strategy": off}), 3)
        self.assertEqual(workspaces.authors_at_once({}), 1)  # a job saved without a strategy, as before
        # A hand-written mode that says it is off is off.
        self.assertIsNone(parallel_mode({"strategy": {"name": "controller", "parallel": {**ON, "enabled": False}}}))

    def test_what_bounds_the_authors_of_a_first_implementation_is_said_as_the_code_has_it(self):
        # max_parallel_agents bounds a batch the controller's agent starts (run_workspace_agents) and nothing
        # else. The layers of a first implementation are every controller job's, with the mode or without
        # (job_tools.layering, which run_parallel_agents takes its width from): max_agents at a time with the
        # mode, and without it a constant that no setting of the policy reaches, since a max_agents named beside
        # enabled false is dropped with the mode. Before, the tool's description gave max_parallel_agents "for
        # implementation workspaces" and the skills gave four authors at once to the mode alone: a host asked to
        # hold the author sessions of a default run to two passed max_parallel_agents and said that it held.
        from nanolize import job_tools, scopes
        off = {"strategy": normalize("controller", {**RUNNER, "max_parallel_agents": 1,
                                                    "parallel": {"enabled": False, "max_agents": 2}})}
        self.assertEqual((workspaces.authors_at_once(off), job_tools.layering(off)["max_agents"]), (1, 4))
        on = {"strategy": normalize("controller", {**RUNNER, "max_parallel_agents": 1,
                                                   "parallel": {"enabled": True, "max_agents": 2}})}
        self.assertEqual((workspaces.authors_at_once(on), job_tools.layering(on)["max_agents"]), (2, 2))
        self.assertIsNone(job_tools.layering({"strategy": normalize("fixed")}))
        self.assertEqual((job_tools.LAYERS["max_agents"], scopes.MAX_TOKENS, controller.DEFAULTS["max_parallel_agents"]),
                         (4, 72_000, 2))
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        # The description says the rule where both settings are defined, with its one exception, and the two skills
        # say it where they speak of the mode. The three texts are as their author wrote them: shortenings of this
        # passage moved real sessions that had to keep a user's limit from the mode's max_agents to the fixed strategy.
        for said in ("max_parallel_agents (2, from 1 to 8: how many author calls run at once in a batch that the "
                     "controller's agent starts in implementation workspaces. It does not bound the first "
                     "implementation.",
                     # (Both kinds of job in one sentence each: before, "layer by layer in every controller job" stood
                     # before the sentence on the mode, which writes in one group or two unless its layers is true.)
                     "A selection of more than one scope (a scope holds at most 72,000 tokens of original source) is "
                     "written scope by scope in every controller job, each scope in an author session of its own: layer "
                     "by layer, the scopes of one dependency layer at once, at most 4 sessions at a time while parallel "
                     "mode is off, which no setting of controller_policy lowers. While it is on the scopes are written "
                     "in one group, or in two where that takes little longer, max_agents sessions at a time (by layer "
                     "too where its layers is true).",
                     # "every controller job" has one exception in the code (strategies.advice._layer), and it stays.
                     "Only where max_attempts leaves fewer author calls than those layers or groups take does one call "
                     "write the whole selection; a fixed job writes its scopes one after another, but is a job without a "
                     "controller and never one of a pair: a controller job's authors are held to a number from 2 up by "
                     "parallel mode with that max_agents, and to one at a time by no setting)",
                     # The setting that holds the layers to a number is tied to them where it is defined: without
                     # this clause the fixed job, named last, read as an equal way, and real sessions asked to keep
                     # a user's limit reached for it (another kind of job: no controller, never one of a pair). The
                     # width the mode gives a layer is asserted above (layering(on)).
                     "author sessions run at once in one parallel group, which a group of the first implementation is,"):
            self.assertIn(said, described)
        from nanolize.strategies import advice
        self.assertIn("while nothing is written when the owner's attempt limit leaves fewer author calls than the "
                      "layers take: the whole selection is then one call", " ".join(advice._layer.__doc__.split()))
        self.assertNotIn("max_parallel_agents (2, for implementation workspaces)", described)
        self.assertEqual(described.count("at a time while parallel mode is off"), 1)
        # Each half as the code has it. A number from 2 up: the mode's max_agents is what the layers of a controller
        # job run at (asserted above), and it starts at 2. One at a time by no setting of a controller job: the mode
        # takes no 1, and without the mode the layers run 4 at a time whatever max_parallel_agents says (above).
        self.assertEqual(controller.PARALLEL_RANGES["max_agents"], (2, 8))
        with self.assertRaisesRegex(ValueError, "parallel.max_agents must be an integer from 2 to 8"):
            controller.normalize_policy({**RUNNER, "parallel": {"enabled": True, "max_agents": 1}})
        # The fixed job is the one that writes one after another, and it is another kind of job: it takes no
        # controller_policy at all, and two jobs are made for a controller job alone.
        self.assertEqual(normalize("fixed"), {"name": "fixed"})
        with self.assertRaisesRegex(ValueError, "controller_policy applies only to strategy controller"):
            normalize("fixed", {"max_parallel_agents": 2})
        self.assertIn("They need a controller job", " ".join(execution.ExecutionController._second.__doc__.split()))
        entry = " ".join((ROOT / "skills" / "nanolize" / "SKILL.md").read_text().split())
        self.assertIn("Several authors also write at once without the mode: a first implementation of more than one "
                      "scope (a scope holds at most 72,000 tokens of original source) is written layer by layer, the "
                      "scopes of one dependency layer at once, at most four author sessions at a time with `off`. That "
                      "number is not `max_parallel_agents` of `controller_policy`, which bounds only a batch of author "
                      "calls that the controller starts itself, and no setting of that policy lowers it. With `on` "
                      "those scopes are written in one group, or in two where that takes little longer, whatever they "
                      "build on; the controller is asked before each of those calls, and it may repair in groups of "
                      "authors and try versions side by side.", entry)
        # No other text a host reads says that: with the mode on the mainline's groups (advice._waves: one, or
        # two) are what happens where the controller's agent does not answer; before, its layers were.
        self.assertIn("Its agent is then asked before every author call of the first implementation",
                      " ".join(advice.planned.__doc__.split()))
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        self.assertIn("Without it a controller job still writes the scopes of one dependency layer of its first "
                      "implementation at once, at most four author sessions at a time, which "
                      "`controller_policy.max_parallel_agents` does not bound: that setting is for a batch of author "
                      "calls the controller starts itself.", simplify)


class GroupCountTests(unittest.TestCase):
    def test_the_context_counts_the_groups_that_started_and_of_them_the_speculate_ones(self):
        ops = [group("ok"), group("ok", "speculate"), group("error", "speculate"), group("stopped"),
               group("cancelled", "speculate"), group("interrupted"), group("running", "speculate"),
               group("ok", "speculate", caller="owner"),
               # Never started: refused by the tool or its requirement, invalid, skipped or not triggered.
               group("blocked", "speculate"), group("invalid", "speculate"), group("skipped"),
               group("not_triggered", "speculate"),
               {"kind": "op", "tool": "run_workspace_agents", "status": "ok", "params": {"requests": []}},
               {"kind": "op", "tool": "run_agent", "status": "ok", "params": {"group": "speculate"}}]
        config = {"job_dir": "/nonexistent", "strategy": {"name": "controller", "parallel": {**ON, "speculation": 3}}}
        self.assertEqual(controller._parallel(tools.state("edited", 1, ops, config=config)),
                         {**ON, "speculation": 3, "groups": 8, "speculate_groups": 5})
        self.assertEqual(controller._parallel(tools.state(config=config)), {**ON, "speculation": 3, "groups": 0,
                                                                            "speculate_groups": 0})


class EntryTests(unittest.TestCase):
    """nanolize review --parallel, the MCP tool and the skills; the Python API is ConfigurationTests'."""

    def review(self, *flags):
        """The controller_policy the review command gives start_execution_review."""
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state",
                                       "--allow-execution", *flags, "--json"]), 0)
        return start.call_args.kwargs["controller_policy"]

    def test_review_parallel_switches_the_mode_on_beside_the_policy_files_settings(self):
        self.assertIsNone(self.review())
        self.assertEqual(self.review("--parallel"), {"parallel": {"enabled": True}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "policy.json")
            path.write_text(json.dumps({**RUNNER, "max_rounds": 7, "parallel": {"enabled": False, "max_agents": 6}}))
            self.assertEqual(self.review("--controller-policy", str(path)),
                             {**RUNNER, "max_rounds": 7, "parallel": {"enabled": False, "max_agents": 6}})
            self.assertEqual(self.review("--controller-policy", str(path), "--parallel"),
                             {**RUNNER, "max_rounds": 7, "parallel": {"enabled": True, "max_agents": 6}})
            path.write_text(json.dumps({"parallel": None}))  # no object: the controller's policy refuses it
            self.assertEqual(self.review("--controller-policy", str(path), "--parallel"), {"parallel": None})
            path.write_text(json.dumps([1]))
            for flags, problem in ((["--controller-policy", str(path)], "must contain a JSON object"),
                                   (["--strategy", "fixed"], "--parallel applies only to strategy controller")):
                printed = io.StringIO()
                with patch("nanolize.execution_server.start_execution_review") as start, redirect_stdout(printed):
                    self.assertEqual(cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root",
                                               "state", "--allow-execution", "--parallel", *flags, "--json"]), 2)
                start.assert_not_called()
                self.assertIn(problem, json.loads(printed.getvalue())["message"])

    def test_the_mcp_tool_takes_the_mode_in_controller_policy_and_says_so(self):
        policy = {**RUNNER, "parallel": {"enabled": True, "speculation": 3}}
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True,
                                              controller_policy=policy)
        self.assertEqual(start.call_args.kwargs["controller_policy"], policy)
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        self.assertIn('parallel (parallel mode, off unless {"enabled": true}', described)

    def test_the_skills_offer_parallel_on_and_say_what_it_passes(self):
        entry = (ROOT / "skills" / "nanolize" / "SKILL.md").read_text()
        front = entry.split("---")[1]
        self.assertIn("[parallel=on|off]", front)
        self.assertIn("- `parallel=on|off` (default `off`)", entry)
        self.assertIn('`controller_policy={"parallel": {"enabled": true}}` only with `parallel=on`', entry)
        run = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        self.assertIn('only when the user turned it on (`parallel=on` of `$nanolize`, or in their own words) put '
                      '`"parallel": {"enabled": true}` into `controller_policy`', run)
        simplify = " ".join((ROOT / "skills" / "simplify-code" / "SKILL.md").read_text().split())
        self.assertIn("`nanolize review --parallel`", simplify)


class ConfigurationTests(unittest.TestCase):
    """The job configuration the Python API makes (ExecutionController, which start_execution_review builds)."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def owner(self, policy=None, **options):
        return fixture.ExecutionTests.controller(self, strategy="controller",
                                                 controller_policy={**RUNNER, **(policy or {})}, **options)

    def test_a_job_without_the_mode_or_with_it_off_has_the_configuration_it_always_had(self):
        options = {"check_validation": {}}  # the default policy, as the review command and the MCP tool give it
        today = self.owner(**options)
        self.assertEqual(set(today._config["strategy"]), KEPT)
        for off in ({"enabled": False}, {"enabled": False, "max_agents": 8, "speculation": 4, "widen": True}):
            owner = self.owner({"parallel": off}, **options)
            self.assertEqual((owner._config, owner._profile), (today._config, today._profile), off)
        # The concurrency settings stay those an owner who names none has always had.
        config = today._config
        self.assertEqual(config["check_validation"]["max_workers"], 4)
        self.assertNotIn("runner_workers", config["check_validation"])
        self.assertNotIn("task_effort", config)  # a job's configuration has no setting of a task assessment
        self.assertEqual(config["check_executor"], {"kind": "auto"})

    def test_the_python_api_keeps_a_mode_switched_on_with_the_job(self):
        owner = self.owner({"max_parallel_agents": 3, "parallel": {"enabled": True, "max_agents": 6}})
        self.assertEqual(owner._config["strategy"]["parallel"], {**ON, "max_agents": 6})
        self.assertEqual(owner._config["strategy"]["max_parallel_agents"], 3)  # kept, and replaced while it is on
        _, saved = self.direct_job(owner)
        self.assertEqual(saved["strategy"]["parallel"], {**ON, "max_agents": 6})
        self.assertEqual(parallel_mode(saved), {**ON, "max_agents": 6})
        self.assertEqual(workspaces.authors_at_once(saved), 6)
        with self.assertRaisesRegex(ValueError, "parallel.max_agents must be an integer from 2 to 8"):
            self.owner({"parallel": {"enabled": True, "max_agents": 12}})


class ReviewServiceTests(unittest.TestCase):
    """start_execution_review sends its service the options it rebuilds the review's controller from: the
    service's job configuration, and so its owner profile, is the review's own."""
    setUp = served.ReviewHTTPTests.setUp

    def started(self, **options):
        """The review's owner.json and the options its service was sent, with the service never started."""
        spawn, before = Mock(), set(self.state.glob("reviews/*/owner.json"))
        spawn.Popen.return_value.configure_mock(pid=1, **{"poll.return_value": 1})  # it "exits" at once
        with patch.object(execution_server, "subprocess", spawn), self.assertRaisesRegex(OSError, "failed to start"):
            execution_server.start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                                    allow_execution=True, api_only=True, auth_token=self.secret, **options)
        [owner] = set(self.state.glob("reviews/*/owner.json")) - before
        return json.loads(owner.read_text()), json.loads(spawn.Popen.return_value.stdin.write.call_args.args[0])

    def rebuilt(self, payload):
        return execution.ExecutionController(payload["path"], payload["manifest"], Path(payload["state_root"]) / "jobs",
                                             allow_execution=True, **payload["controller"])

    def test_the_service_rebuilds_the_mode_and_the_owner_profile_of_the_review(self):
        owner, payload = self.started(controller_policy={**RUNNER, "parallel": {"enabled": True, "speculation": 4}},
                                      check_validation={})
        service = self.rebuilt(payload)
        self.assertEqual(service._config["strategy"]["parallel"], {**ON, "speculation": 4})
        self.assertEqual(service._profile, owner["owner_profile"])

    def test_the_service_keeps_the_widened_settings_of_the_review_whatever_its_own_cpu_quota(self):
        # Before: the service was sent the owner's check_executor and would read the CPU quota again, so a
        # service that saw another quota would make jobs of another owner profile than the review's.
        with patch("nanolize.check_executor.cpu_quota", return_value=6):
            owner, payload = self.started(controller_policy={**RUNNER, "parallel": {"enabled": True}},
                                          check_validation={})
        self.assertEqual(payload["controller"]["check_executor"], {"kind": "auto", "workers": 6})
        self.assertNotIn("task_effort", payload["controller"])
        with patch("nanolize.check_executor.cpu_quota", return_value=2):
            service = self.rebuilt(payload)
        config = service._config
        self.assertEqual((config["check_executor"], config["check_validation"].get("runner_workers"),
                          config["check_validation"]["max_workers"]), ({"kind": "auto", "workers": 6}, None, 16))
        self.assertEqual(service._profile, owner["owner_profile"])
        # Without the mode the service is sent what it always rebuilt the same configuration from.
        owner, payload = self.started(controller_policy=RUNNER, check_validation={})
        self.assertEqual(payload["controller"]["check_executor"], {"kind": "auto"})
        self.assertEqual(self.rebuilt(payload)._profile, owner["owner_profile"])


class WideningTests(unittest.TestCase):
    """Plan P2 (controller-tools-design 16.4.1): while the mode is on and widen is true, the concurrency
    settings the owner left unset are configured wider, within the ranges each allows; a value the owner
    set stays, and so does everything of a job with widen false or the mode off."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def owner(self, mode=None, quota=6, **options):
        """A review's controller whose policy has the parallel ``mode`` (None: no parallel setting), on a
        machine whose CPU quota is ``quota``; check validation on with the default policy unless given."""
        options.setdefault("check_validation", {})
        policy = {**RUNNER, **({"parallel": mode} if mode is not None else {})}
        with patch("nanolize.check_executor.cpu_quota", return_value=quota):
            return fixture.ExecutionTests.controller(self, strategy="controller", controller_policy=policy, **options)

    def settings(self, config):
        """The three concurrency settings of a job configuration (None: unset)."""
        return (config["check_validation"].get("runner_workers") if "check_validation" in config else "off",
                config["check_validation"]["max_workers"] if "check_validation" in config else "off",
                config["check_executor"].get("workers"))

    def test_while_on_with_widen_the_settings_left_unset_are_configured_wider(self):
        owner = self.owner({"enabled": True})
        config = owner._config
        # The leaf runner's sessions are not among them: left unset, a test design runs one for each of its
        # targets in every job, and the 16 this mode set would hold a design of more targets back.
        self.assertEqual(self.settings(config), (None, 16, 6))
        self.assertEqual(config["check_executor"], {"kind": "auto", "workers": 6})
        # These are all: the knockout exports checked at once are the one setting widened to a fixed number,
        # and the job's configuration has no setting of a task assessment to widen.
        self.assertEqual(execution.WIDENED, {"max_workers": 16})
        self.assertNotIn("task_effort", config)
        for quota, workers in ((1, 1), (8, 8), (64, 16)):  # the CPU quota here, at most sixteen
            self.assertEqual(self.owner({"enabled": True}, quota)._config["check_executor"]["workers"], workers)
        # Within the ranges each setting allows.
        from nanolize import check_executor, leaf_test_validity
        self.assertEqual(leaf_test_validity.validate_policy(config["check_validation"]), config["check_validation"])
        self.assertEqual(check_executor.normalize(config["check_executor"]), config["check_executor"])
        # The job's saved configuration says what it uses.
        _, saved = self.direct_job(owner)
        self.assertEqual(self.settings(saved), (None, 16, 6))

    def test_the_option_the_tool_and_the_document_say_the_wider_settings_as_the_code_has_them(self):
        # Before: the option's help and the tool's description said 8 and 8 after the settings had become 16
        # and 16, and nothing held either text to the numbers.
        from nanolize import check_executor
        pool, most = execution.WIDENED["max_workers"], execution.WIDE_CHECK_WORKERS
        each, least = check_executor.MEMORY_PER_CHECK_MB, check_executor.DEFAULT_MEMORY_MB
        memory = max(least, each * min(check_executor.MEMORY_CHECKS, max(pool, most)))
        self.assertEqual((pool, most, each, least, memory, least // each, check_executor.MEMORY_CHECKS),
                         (16, 16, 4096, 32768, 65536, 8, 16))  # "eight" and "sixteen" in the texts below
        review = next(action for action in cli._parser()._actions if getattr(action, "choices", None)
                      and "review" in action.choices).choices["review"]
        helped = " ".join(review._option_string_actions["--parallel"].help.split())
        self.assertIn("the concurrency settings left unset are configured wider: check_validation max_workers %d, "
                      "check executor workers this machine's CPU quota up to %d (unless it names cpus), and every batch "
                      "of the job asks for %d MB of memory for each check the job runs at once, %d MB for sixteen "
                      "(unless the check executor names memory_mb)." % (pool, most, each, memory), helped)
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        self.assertIn("widen, true: the concurrency settings left unset are configured wider, check_validation "
                      "max_workers %d and check_executor workers this machine's CPU quota, at most %d, unless "
                      "check_executor names cpus; every batch of the job then asks for %d MB of memory for each check "
                      "the job runs at once, %d MB for sixteen, unless check_executor names memory_mb;"
                      % (pool, most, each, memory), described)
        # What else the switch decides, and the mode's setting that keeps the layers: named in no text before.
        self.assertIn("with widen the freeze of the job also runs the wider way: the files of a test design are tried as "
                      "their designers end and not once more together, and the capture after the job settled what it "
                      "cannot verify takes the baseline the job has where it left nothing out and a capture would read "
                      "the same of the settled plan; widen false takes all of that away, not the concurrency settings "
                      "alone)", described)
        self.assertIn("layers, false: true has the first implementation written by dependency layer, as without the "
                      "mode, and not in one group or two;", described)
        self.assertIs(controller.PARALLEL["layers"], False)
        for helped_by in (review._option_string_actions["--parallel"].help, review._option_string_actions["--controller-policy"].help):
            self.assertIn("layers", " ".join(helped_by.split()))
        self.assertIn("Its other settings (max_agents, speculation, widen, layers) come from --controller-policy", helped)
        self.assertEqual(sorted(controller.PARALLEL), ["enabled", "layers", "max_agents", "speculation", "widen"])
        tools = " ".join((ROOT / "docs" / "job-tools.md").read_text().split())
        self.assertIn("`check_validation` `max_workers` %d (4 otherwise) and `check_executor` `workers` the CPU quota "
                      "of the machine that configures the job, at most %d (1 here otherwise; left unset beside the "
                      "owner's `cpus`, by which a node's batch already runs as many as it was allocated; every batch of "
                      "the job asks for %d MB of memory for each check the job runs at once where the owner set no "
                      "`memory_mb`, %d MB for sixteen and never more, %d MB at least; what it runs at once is the more "
                      "of its check workers and of the leaves its knockouts take at once, `max_workers` as far as the "
                      "owner's `cpus` let them, so it is %d MB also where the owner named fewer `workers` alone)"
                      % (pool, most, each, memory, least, memory),
                      tools)
        page = " ".join((ROOT / "docs" / "run-page.md").read_text().split())
        self.assertIn("as many at once as the job has check workers, one by default and up to sixteen in parallel "
                      "mode", page)
        # What a job of the mode asks for is what the texts say, for each of its batches: a baseline's, a
        # comparison's, and the same beside the owner's cpus, where its workers stay unset (review W2: a
        # comparison there asked for half of it).
        wide = {"name": "controller", "parallel": {"enabled": True, "widen": True}}
        for settings in ({"workers": most}, {"cpus": 16}, {"workers": 4}):
            asked = check_executor.SlurmExecutor({"job_dir": str(ROOT), "check_executor": {"kind": "auto", **settings},
                                                  "check_validation": {"max_workers": pool}, "strategy": wide})
            for request in ({"function": "_run_checks", "arguments": {"repeat_light": [3, 60]}},
                            {"function": "_run_checks", "arguments": {}}, {"function": "probe"}):
                self.assertEqual(asked._memory(request), memory, (settings, request))

    def test_the_texts_on_a_batchs_memory_say_the_numbers_the_code_has(self):
        # Review W3: the option, the tool, the document and the skill said the new numbers, and with every one
        # of them changed no test failed. Each sentence is held here to the executor's own constants.
        from nanolize import check_executor
        each, least, most = (check_executor.MEMORY_PER_CHECK_MB, check_executor.DEFAULT_MEMORY_MB,
                             check_executor.MEMORY_PER_CHECK_MB * check_executor.MEMORY_CHECKS)
        self.assertEqual((least // each, check_executor.MEMORY_CHECKS, execution.WIDENED["max_workers"]), (8, 16, 16))
        review = next(action for action in cli._parser()._actions if getattr(action, "choices", None)
                      and "review" in action.choices).choices["review"]
        option = " ".join(review._option_string_actions["--check-executor"].help.split())
        self.assertIn("memory_mb (megabytes a batch asks for, default %d, and %d for each check where the job runs more "
                      "than eight at once, at most %d)" % (least, each, most), option)
        described = " ".join(mcp_server.start_execution_review.__doc__.split())
        self.assertIn("memory_mb (megabytes of memory a batch asks for, default %d, and %d for each check where the job "
                      "runs more than eight at once, at most %d, which is what a job in parallel mode asks for its "
                      "sixteen; an owner who sets more than sixteen at once names the memory too:" % (least, each, most),
                      described)
        graph = " ".join((ROOT / "docs" / "graph-rewrite.md").read_text().split())
        self.assertIn("without it one number for every batch of the job, its probe's too: %d, that is 32 GB, and %d for "
                      "each check where the job runs more than eight at once, at most %d, which is what a job in "
                      "parallel mode asks for its sixteen." % (least, each, most), graph)
        skill = " ".join((ROOT / "skills" / "nanolize-run" / "SKILL.md").read_text().split())
        self.assertIn("Every batch asks the scheduler for %d MB of memory, whatever the partition would give a request "
                      "that names none, and for %d MB for each check where the job runs more than eight at once, %d MB "
                      "at most. A run in parallel mode knocks out sixteen leaves at once, so every batch of it asks for "
                      "%d MB; where its `check_executor` names `\"cpus\": N` with N under sixteen, for %d MB times N "
                      "and %d MB at least." % (least, each, most, most, each, least), skill)
        # What the trial measured is held against what the run's batches ask for by themselves (review M2:
        # "above 65536 for a run in parallel mode" left a run whose batches ask for 32768 without the memory its
        # trial had measured).
        self.assertIn("or when the trial of step 11 measured more (`summary.batch_memory_mb` above %d, and for a run in "
                      "parallel mode above what its batches ask for by themselves, as just said;" % least, skill)
        self.assertIn("- `batch_memory_mb` above what a batch of the run asks for by itself (%d; for a run in parallel "
                      "mode what step 9 says, %d unless its `check_executor` names `cpus` under sixteen): set "
                      "`memory_mb` (step 9)." % (least, most), skill)
        self.assertNotIn("above %d for a run in parallel mode" % most, skill)
        scheduler = " ".join((ROOT / "skills" / "nanolize-run" / "references" / "scheduler.md").read_text().split())
        self.assertIn("(`--mem=NM` where the `check_executor` will say `memory_mb`; without it, what a batch of the run "
                      "asks for by itself, which for a run in parallel mode is `--mem=%dM`, or %d MB for each of its "
                      "`cpus` where the `check_executor` names fewer than sixteen, %d MB at least)." % (most, each, least),
                      scheduler)
        # And the skill's sentences are what the code does for a run in parallel mode as the skill configures it
        # (a leaf test policy, so sixteen knockouts at once), with the `cpus` it may add and without.
        wide = {"name": "controller", "parallel": {"enabled": True, "widen": True}}
        for settings, memory in (({"workers": 4}, most), ({"workers": 16}, most), ({"cpus": 16}, most), ({"cpus": 32}, most),
                                 ({"cpus": 12}, each * 12), ({"cpus": 8}, least), ({"cpus": 2}, least)):
            asked = check_executor.SlurmExecutor({"job_dir": str(ROOT), "check_executor": {"kind": "auto", **settings},
                                                  "check_validation": {"max_workers": 16}, "strategy": wide})
            self.assertEqual({asked._memory(request) for request in ({"function": "probe"}, {"function": "_run_checks", "arguments": {}},
                                                                     {"function": "knockouts", "arguments": {"policy": {"max_workers": 16}}})},
                             {memory}, settings)

    def test_a_value_the_owner_set_stays(self):
        owner = self.owner({"enabled": True}, check_validation={"runner_workers": 2, "max_workers": 1},
                           check_executor={"kind": "local", "workers": 3})
        self.assertEqual(self.settings(owner._config), (2, 1, 3))
        for validation, executor, expected in (
                ({"runner_workers": None}, {"kind": "auto", "cpus": 4}, (None, 16, None)),  # None is unset
                ({"max_workers": 4}, {"kind": "local", "workers": 1}, (None, 4, 1)),
                ({"runner_workers": 32}, None, (32, 16, 6))):
            with self.subTest(validation=validation, executor=executor):
                config = self.owner({"enabled": True}, check_validation=validation, check_executor=executor)._config
                self.assertEqual(self.settings(config), expected)
        # Beside the owner's cpus a node's batch runs as many checks as it was allocated, as before.
        config = self.owner({"enabled": True}, check_executor={"kind": "auto", "cpus": 4})._config
        self.assertEqual(config["check_executor"], {"kind": "auto", "cpus": 4})

    def test_widen_false_or_the_mode_off_keeps_the_settings_an_owner_who_names_none_had(self):
        today = self.owner()._config
        self.assertEqual(self.settings(today), (None, 4, None))
        for mode in ({"enabled": True, "widen": False}, {"enabled": False}, {"enabled": False, "widen": True}):
            with self.subTest(mode=mode):
                config = self.owner(mode, quota=32)._config
                self.assertEqual(self.settings(config), (None, 4, None))
                if not mode["enabled"]:
                    self.assertEqual(config, today)
        self.assertEqual(self.owner({"enabled": True, "widen": False})._config["strategy"]["parallel"],
                         {**ON, "widen": False})

    def test_without_check_validation_the_other_setting_is_widened(self):
        config = self.owner({"enabled": True}, check_validation=None)._config
        self.assertNotIn("check_validation", config)
        self.assertEqual(self.settings(config), ("off", "off", 6))
        config = self.owner({"enabled": True}, check_validation=False)._config
        self.assertNotIn("check_validation", config)


class ContextTests(candidates.NextJob, unittest.TestCase):
    """Every round's context of a controller job, and run_workspace_agents' limit."""

    def context(self):
        state = self.job_state()
        with patch.object(controller, "_seconds_left", return_value=3600):
            return controller._context(state, advice.step(state), 1, 600, None)

    def test_while_the_mode_is_on_the_context_says_it_and_workspaces_take_max_agents(self):
        self.start(max_attempts=5, policy={"max_parallel_agents": 2,
                                           "parallel": {"enabled": True, "max_agents": 3, "speculation": 1}})
        context = self.context()
        self.assertEqual(context["parallel"], {**ON, "max_agents": 3, "speculation": 1, "groups": 0,
                                               "speculate_groups": 0})
        self.assertEqual(context["workspaces"]["max_parallel_agents"], 3)
        ids = [self.call("create_implementation_workspace", reason="An independent implementation")["workspace_id"]
               for _ in range(3)]
        requests = [{"workspace_id": identity} for identity in ids]
        refused = self.call("run_workspace_agents", requests=requests, max_parallel=4)
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("The owner allows 3 author calls at a time", refused["reason"])
        widths, batch = [], workspaces._batch

        def width(ctx, calls, parallel):
            widths.append(parallel)
            return batch(ctx, calls, parallel)
        with patch.object(workspaces, "_batch", side_effect=width), patch.object(execution, "_run_runner",
                                                                                 return_value=0):
            self.assertEqual(self.call("run_workspace_agents", requests=requests)["outcome"], "done")
            self.assertEqual(self.call("run_workspace_agents", requests=requests[:1], max_parallel=3)["outcome"],
                             "done")
        self.assertEqual(widths, [3, 1])  # max_agents at once, never more than the batch's calls
        self.assertEqual(self.context()["parallel"]["groups"], 0)  # workspace batches are no parallel groups

    def test_a_job_with_the_mode_off_has_no_parallel_in_its_context(self):
        self.start(max_attempts=3, policy={"max_parallel_agents": 2, "parallel": {"enabled": False, "max_agents": 5}})
        self.assertNotIn("parallel", self.config["strategy"])
        context = self.context()
        self.assertNotIn("parallel", context)
        self.assertEqual(context["workspaces"]["max_parallel_agents"], 2)  # the owner's, as always


if __name__ == "__main__":
    unittest.main()
