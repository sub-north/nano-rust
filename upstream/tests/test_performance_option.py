# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owner's switch for performance acceptance, from the entry points into a job's configuration.

``performance`` is validated in one place (performance.normalize) and kept in a job's
configuration only when it is on: a review started without it, or with an off form, has the
configuration and the profile it always had. Two things are refused instead of being skipped in
silence: a review that turns it on without the leaf test design, whose designers write the
benchmarks, and a job whose designers have no runner, whose command for one designed file starts
no Python interpreter, so that no benchmark file could be started, or whose manifest has no
knowledge library, without which nothing is designed. Nothing here calls a runner: jobs are
submitted and never launched.
"""
import inspect
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_execution as fixture
from nanolize import capabilities, cli, execution, execution_server, mcp_server, performance
from nanolize.knowledge_operations import build_agent_knowledge
from nanolize.leaf_test_validity import validate_policy

DEFAULTS = {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2,
            "scope": "declared", "max_benchmarks": 20, "max_claims": 10, "claims": []}
CLAIM = {"id": "claim-1", "source": {"file": "README.md", "line": 3, "quote": "It is three times faster"},
         "kind": "statement", "measures": "Reading a key of a configuration.", "capability": "core", "device": "cpu"}
RANGES = (("tolerance_percent", 1, 500), ("repetitions", 3, 15), ("max_repairs", 0, 10))
NEEDS_DESIGN = ("performance needs the leaf test design (check_validation design true): its benchmarks are written "
                "by the test designers")
SESSION = [sys.executable, "-c", "pass"]  # stands where the designers' runner is named; nothing here calls it


def template(*program):
    """An owner's command for one designed test file that starts pytest with ``program``."""
    return {"argv": [*program, "{test_file}", "--junitxml={junit_path}"]}


STARTS_PYTHON = template(sys.executable, "-m", "pytest")
# pytest as an interpreter's script: a command for a test file, with nothing before "-m pytest" that
# would start a benchmark file.
STARTS_PYTEST = template(sys.executable, "-B", "bin/pytest")


class NormalizeTests(unittest.TestCase):
    def test_every_off_form_gives_none(self):
        for value in (None, False, "off", {"enabled": False}, {"enabled": False, "tolerance_percent": 50}):
            with self.subTest(value=value):
                self.assertIsNone(performance.normalize(value))

    def test_on_without_a_field_gives_the_defaults_and_no_enabled_key(self):
        for value in (True, "on", {}, {"enabled": True}):
            with self.subTest(value=value):
                self.assertEqual(performance.normalize(value), DEFAULTS)
        performance.normalize(True)["repetitions"] = 9  # each caller gets its own object
        self.assertEqual(performance.normalize(True), DEFAULTS)

    def test_a_named_field_is_kept_as_given_and_the_others_take_their_defaults(self):
        self.assertEqual(performance.normalize({"tolerance_percent": 35}), {**DEFAULTS, "tolerance_percent": 35})
        self.assertEqual(performance.normalize({"repetitions": 7, "max_repairs": 0}),
                         {**DEFAULTS, "tolerance_percent": 20, "repetitions": 7, "max_repairs": 0})
        self.assertEqual(performance.normalize({"enabled": True, "tolerance_percent": 7.5, "repetitions": 3,
                                                "max_repairs": 4}),
                         {**DEFAULTS, "tolerance_percent": 7.5, "repetitions": 3, "max_repairs": 4})
        self.assertIs(type(performance.normalize({"tolerance_percent": 30})["tolerance_percent"]), int)

    def test_each_range_takes_its_two_ends_and_refuses_what_lies_outside(self):
        for name, least, most in RANGES:
            for end in (least, most):
                with self.subTest(name=name, end=end):
                    self.assertEqual(performance.normalize({name: end}), {**DEFAULTS, name: end})
            for outside in (least - 1, most + 1):
                with self.subTest(name=name, outside=outside), self.assertRaisesRegex(
                        ValueError, f"^performance {name} must be an? (integer|number) from {least} to {most}$"):
                    performance.normalize({name: outside})

    def test_a_tolerance_that_is_no_finite_number_in_the_range_is_refused(self):
        for value in (0.99, 500.5, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "^performance tolerance_percent must be a number from 1 to 500$"):
                performance.normalize({"tolerance_percent": value})

    def test_a_boolean_is_no_number(self):
        for name, _, _ in RANGES:
            for value in (True, False):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                        ValueError, f"^performance {name} must be "):
                    performance.normalize({name: value})

    def test_a_fraction_is_a_tolerance_and_no_count(self):
        self.assertEqual(performance.normalize({"tolerance_percent": 12.5})["tolerance_percent"], 12.5)
        for name in ("repetitions", "max_repairs"):
            with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, f"^performance {name} must be an integer from "):
                performance.normalize({name: 5.0})

    def test_a_number_written_as_text_or_left_null_is_refused(self):
        for name, _, _ in RANGES:
            for value in ("5", None):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(
                        ValueError, f"^performance {name} must be "):
                    performance.normalize({name: value})

    def test_unknown_keys_are_refused_also_in_an_object_that_says_off(self):
        for value in ({"tolerance": 20}, {"enabled": True, "mode": "on"}, {"enabled": False, "seconds": 5},
                      {**DEFAULTS, "slowdown_factor": 1.0}):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "^performance is true, false, \"on\", \"off\" or "
                                r"\{enabled, tolerance_percent, repetitions, max_repairs, scope, max_benchmarks, "
                                r"max_claims, claims\}$"):
                performance.normalize(value)

    def test_enabled_is_true_or_false(self):
        for value in ("yes", "on", 1, 0, None):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "^performance enabled must be true or false$"):
                performance.normalize({"enabled": value})

    def test_what_is_neither_a_switch_nor_an_object_is_refused(self):
        for value in ([], ["on"], ("on",), "", "sometimes", "ON", "true", 1, 0, 20, 20.0):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^performance is true, false, "):
                performance.normalize(value)

    def test_a_job_has_it_on_exactly_when_its_configuration_keeps_the_settings(self):
        for config in (None, {}, {"performance": None}, {"original_replay": True}):
            with self.subTest(config=config):
                self.assertFalse(performance.enabled(config))
                self.assertIsNone(performance.settings(config))
        config = {"performance": performance.normalize({"max_repairs": 1})}
        self.assertTrue(performance.enabled(config))
        read = performance.settings(config)
        self.assertEqual(read, {**DEFAULTS, "max_repairs": 1})
        read["max_repairs"] = 9  # a copy: the job's configuration is not what a reader changes
        self.assertEqual(config["performance"]["max_repairs"], 1)

    def test_the_complete_settings_in_their_order(self):
        self.assertEqual(list(performance.normalize(True)),
                         ["tolerance_percent", "repetitions", "max_repairs", "scope", "max_benchmarks", "max_claims",
                          "claims"])

    def test_the_scope_is_what_the_project_declares_unless_the_owner_asks_for_the_leaves(self):
        self.assertEqual(performance.normalize({})["scope"], "declared")
        for value in ("declared", "leaves"):
            self.assertEqual(performance.normalize({"scope": value}), {**DEFAULTS, "scope": value})
        for value in ("leaf", "Declared", "all", "", None, True, 1, ["declared"], {"declared": True}):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, '^performance scope must be "declared" or "leaves"$'):
                performance.normalize({"scope": value})

    def test_the_most_benchmarks_take_their_two_ends_and_nothing_outside(self):
        for value in (1, 20, 200):
            self.assertEqual(performance.normalize({"max_benchmarks": value}),
                             {**DEFAULTS, "max_benchmarks": value, "max_claims": min(10, value)})
        for value in (0, -1, 201, 20.0, "20", True, None, [20]):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "^performance max_benchmarks must be an integer from 1 to 200$"):
                performance.normalize({"max_benchmarks": value})

    def test_the_claims_are_kept_checked_and_as_a_list_of_the_settings_own(self):
        given = {"claims": [CLAIM, {**CLAIM, "id": "two", "device": "gpu", "claimed_gpus": 8, "run": " python  bench.py "}]}
        kept = performance.normalize(given)
        self.assertEqual(kept, {**DEFAULTS, "claims": [CLAIM, {**CLAIM, "id": "two", "run": "python bench.py",
                                                               "device": "gpu", "claimed_gpus": 8}]})
        kept["claims"][0]["source"]["line"] = 99  # what a caller gave is not what the settings hold
        self.assertEqual(given["claims"][0]["source"]["line"], 3)
        self.assertEqual(performance.normalize({"claims": []}), DEFAULTS)

    def test_a_claim_that_is_not_one_is_refused_in_the_words_of_the_claims(self):
        for value, words in ((CLAIM, "performance claims must be a list of at most 200 claims"),
                             ([{**CLAIM, "device": "cuda"}], 'performance claim claim-1: device must be "cpu" or "gpu"'),
                             ([CLAIM, CLAIM], "performance claim claim-1: the id is used twice in the list"),
                             ([{**CLAIM, "source": {"file": "../README.md", "line": 1, "quote": "x"}}],
                              "performance claim claim-1: source.file must be the path of a file inside the repository, "
                              "relative to its root")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, "^" + re.escape(words) + "$"):
                performance.normalize({"claims": value})

    def test_more_claims_than_the_list_may_hold_are_refused_with_what_to_do(self):
        def many(count):
            return [{**CLAIM, "id": "claim-" + str(number)} for number in range(count)]

        def refused(count, held, most=20):
            return ("^" + re.escape(
                f"performance claims: {count} claims are more than max_claims ({held}). A claim is one workload of the "
                "project, not one place that times it: put the places that time one operation into one claim, a statement "
                "into the claim of the benchmark task that measures it and, where the project's benchmark code has more "
                "than five tasks, write one claim for each capability it measures; leave out what is no benchmark of the "
                f"project's own. A higher max_claims (at most max_benchmarks, {most}) is for a user who asked for more "
                "claims than that") + "$")

        # Ten unless the owner names another number: the lists of twenty and of twelve that hosts wrote are refused.
        self.assertEqual(len(performance.normalize({"claims": many(10)})["claims"]), 10)
        for count in (11, 12, 15, 20):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, refused(count, 10)):
                performance.normalize({"claims": many(count)})
        # The owner's own number, up to the cap on benchmarks.
        self.assertEqual(performance.normalize({"claims": many(15), "max_claims": 15})["max_claims"], 15)
        self.assertEqual(len(performance.normalize({"claims": many(20), "max_claims": 20})["claims"]), 20)
        with self.assertRaisesRegex(ValueError, refused(4, 3)):
            performance.normalize({"claims": many(4), "max_claims": 3})
        # Never more than the benchmarks a job accepts, and the smaller of ten and that where it is not named.
        self.assertEqual(performance.normalize({"max_benchmarks": 3})["max_claims"], 3)
        self.assertEqual(performance.normalize({"max_benchmarks": 50})["max_claims"], 10)
        with self.assertRaisesRegex(ValueError, refused(4, 3, most=3)):
            performance.normalize({"claims": many(4), "max_benchmarks": 3})
        for value, most in ((21, 20), (0, 20), (4, 3), (True, 20), (10.0, 20), ("10", 20), (None, 20)):
            with self.subTest(max_claims=value), self.assertRaisesRegex(
                    ValueError, rf"^performance max_claims must be an integer from 1 to max_benchmarks \({most}\)$"):
                performance.normalize({"max_claims": value, "max_benchmarks": most})
        # A setting that is off is not told to merge claims: nothing of it is measured. Its shape is checked all the same.
        self.assertIsNone(performance.normalize({"enabled": False, "claims": many(25)}))
        with self.assertRaisesRegex(ValueError, "^performance max_claims must be an integer"):
            performance.normalize({"enabled": False, "max_claims": 0})
        # Under the scope of the leaves no claim is measured, and none is counted.
        self.assertEqual(performance.normalize({"scope": "leaves", "claims": many(21)})["claims"], [])

    def test_under_the_scope_of_the_leaves_the_claims_are_checked_and_not_kept(self):
        self.assertEqual(performance.normalize({"scope": "leaves", "claims": [CLAIM], "max_benchmarks": 7}),
                         {**DEFAULTS, "scope": "leaves", "max_benchmarks": 7, "max_claims": 7})
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: it has no device$"):
            performance.normalize({"scope": "leaves", "claims": [{key: value for key, value in CLAIM.items()
                                                                   if key != "device"}]})

    def test_an_object_that_says_off_is_checked_whole_and_is_off(self):
        self.assertIsNone(performance.normalize({"enabled": False, "scope": "leaves", "max_benchmarks": 3, "claims": [CLAIM]}))
        for value in ({"scope": "none"}, {"max_benchmarks": 0}, {"claims": [{}]}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^performance "):
                performance.normalize({"enabled": False, **value})

    def test_the_scope_and_the_claims_of_a_job(self):
        for config in (None, {}, {"performance": None}, {"original_replay": True}):
            with self.subTest(config=config):
                self.assertIsNone(performance.scope(config))
                self.assertEqual(performance.claims(config), [])
        declared = {"performance": performance.normalize({"claims": [CLAIM]})}
        self.assertEqual((performance.scope(declared), performance.claims(declared)), ("declared", [CLAIM]))
        performance.claims(declared)[0]["source"]["quote"] = "other words"  # a copy
        performance.settings(declared)["claims"].clear()
        self.assertEqual(declared["performance"]["claims"], [CLAIM])
        none = {"performance": performance.normalize(True)}
        self.assertEqual((performance.scope(none), performance.claims(none)), ("declared", []))
        leaves = {"performance": performance.normalize({"scope": "leaves", "claims": [CLAIM]})}
        self.assertEqual((performance.scope(leaves), performance.claims(leaves)), ("leaves", []))
        # A job that was submitted before a setting had a scope measured its leaves, and goes on doing so.
        earlier = {"performance": {"tolerance_percent": 20, "repetitions": 5, "max_repairs": 2}}
        self.assertEqual((performance.scope(earlier), performance.claims(earlier)), ("leaves", []))
        self.assertEqual(performance.settings(earlier), earlier["performance"])


class ControllerTests(unittest.TestCase):
    """The setting in a review's controller and in the jobs submitted to it."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def submitted(self, key, policy, **options):
        """A job of the fixture's selection, submitted and not launched: the receipt and its saved configuration."""
        return self.direct_job(self.controller(check_validation=policy, **options), key)

    def refused(self, key, policy, sentence):
        """Submitting with performance on is refused with ``sentence`` before anything of a job exists. The
        job measures its leaves (scope "leaves"), so its designers are asked for benchmarks: one that asks
        them for none is not refused for what they lack (tests/test_performance_declared_design.py)."""
        with self.assertRaisesRegex(ValueError, "^Performance acceptance is on, and " + sentence
                                    + ".*, or turn performance off$"):
            self.submitted(key, policy, performance={"scope": "leaves"})
        self.assertEqual(list(self.state.glob("jobs/*")), [])

    def with_knowledge(self):
        """The fixture's manifest with a knowledge library: what the leaf test design runs for."""
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]

    def graph_contract(self):
        for node in self.manifest["capabilities"]:
            if node["id"] in ("core", "extra"):
                node["interface"] = ["Public callable " + node["id"] + (".read(config, key, default)"
                                                                       if node["id"] == "core" else ".export(value)")]

    def test_an_off_controller_has_no_key_and_the_profile_of_one_built_without_the_argument(self):
        plain = self.controller()
        self.assertNotIn("performance", plain._config)
        for off in (None, False, "off", {"enabled": False}, {"enabled": False, "repetitions": 7}):
            with self.subTest(off=off):
                built = self.controller(performance=off)
                self.assertEqual(built._config, plain._config)
                self.assertEqual(built._profile, plain._profile)

    def test_an_on_controller_keeps_the_complete_settings_and_has_another_profile(self):
        plain = self.controller(check_validation={})
        on = self.controller(check_validation={}, performance=True)
        self.assertEqual(on._config["performance"], DEFAULTS)
        self.assertNotEqual(on._profile, plain._profile)  # the setting is the owner's
        # Nothing else of the configuration follows the setting, but the estimate of what the freeze steps
        # cost: the designers also write performance files, and the owner is told for how many leaves.
        rest = lambda config: {key: value for key, value in config.items() if key not in ("performance", "freeze_estimate")}
        self.assertEqual(rest(on._config), rest(plain._config))
        self.assertEqual({key: value for key, value in on._config["freeze_estimate"].items()
                          if key not in ("performance_leaves", "performance_claims", "model_calls")},
                         {key: value for key, value in plain._config["freeze_estimate"].items() if key != "model_calls"})
        self.assertNotIn("performance_leaves", plain._config["freeze_estimate"])
        # The default scope measures what the project declares: with no claim, no leaf gets a session for
        # performance files. Under scope "leaves" every selected leaf that can have a criterion gets one.
        self.assertEqual((on._config["freeze_estimate"]["performance_leaves"],
                          on._config["freeze_estimate"]["performance_claims"]), (0, 0))
        leaves = self.controller(check_validation={}, performance={"scope": "leaves"})
        self.assertGreaterEqual(leaves._config["freeze_estimate"]["performance_leaves"], 1)
        self.assertNotIn("performance_claims", leaves._config["freeze_estimate"])
        named = self.controller(check_validation={}, performance={"tolerance_percent": 50, "max_repairs": 0})
        self.assertEqual(named._config["performance"], {**DEFAULTS, "tolerance_percent": 50, "max_repairs": 0})
        self.assertNotEqual(named._profile, on._profile)

    def test_a_setting_that_is_not_valid_is_refused_when_the_review_starts(self):
        for value, message in (({"repetitions": 2}, "performance repetitions must be an integer from 3 to 15"),
                               ({"budget": 5}, "performance is true, false, "), ("sometimes", "performance is true, false, ")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^" + message):
                self.controller(check_validation={}, performance=value)

    def test_performance_is_refused_when_leaf_test_validation_is_off(self):
        for off in (None, False):
            with self.subTest(check_validation=off), self.assertRaisesRegex(ValueError, "^" + re.escape(NEEDS_DESIGN) + "$"):
                self.controller(check_validation=off, performance={"scope": "leaves"})
        # An owner who leaves performance off is asked for nothing.
        self.assertNotIn("performance", self.controller(check_validation=False, performance={"enabled": False})._config)

    def test_performance_is_refused_when_the_design_is_off(self):
        # A job that is to write benchmarks: one that measures its leaves, and one with a claim of the project.
        held = {**CLAIM, "source": {"file": "core.py", "line": 1, "quote": "def read(config, key, default)"}}  # words the fixture's file holds
        for value in ({"scope": "leaves"}, {"scope": "leaves", "repetitions": 3}, {"claims": [held]}):
            with self.subTest(performance=value), self.assertRaisesRegex(ValueError, "^" + re.escape(NEEDS_DESIGN) + "$"):
                self.controller(check_validation={"design": False}, performance=value)
        self.assertNotIn("performance", self.controller(check_validation={"design": False}, performance="off")._config)

    def test_a_job_is_refused_when_the_test_designers_have_no_runner(self):
        # The fixture's author is a Python script, not codex, and the policy names no runner for the
        # designers: started, the job would skip the design with one event and measure nothing.
        policy = {"test_template": STARTS_PYTHON}
        self.refused("on", policy, "the test designers, who write its benchmarks, have no runner: the job's runner "
                                   "is not codex, so give check_validation runner_argv")
        # The same job with performance off is submitted as it is today (a manifest without an external
        # contract skips the step with its event).
        job, config = self.submitted("off", policy)
        self.assertEqual((job["status"], "performance" in config), ("queued", False))

    def test_a_job_is_refused_when_nothing_says_how_to_run_one_designed_file(self):
        # The fixture's check is no pytest check and the policy gives no test_template.
        policy = {"runner_argv": SESSION}
        self.refused("on", policy, "nothing says how to run one designed file, so no benchmark file could be "
                                   "started: the selection retains no pytest check, so give check_validation "
                                   r'test_template, as in \{"test_template": \{"argv": \["python", "-m", "pytest", ')
        job, config = self.submitted("off", policy)
        self.assertEqual((job["status"], "performance" in config), ("queued", False))

    def test_a_job_is_refused_when_the_command_for_a_designed_file_starts_no_python_interpreter(self):
        policy = {"runner_argv": SESSION, "test_template": STARTS_PYTEST}
        self.refused("on", policy, "the command that runs one designed test file does not start a Python "
                                   r"interpreter \(python -m pytest \.\.\.\), so nothing says how to start a benchmark "
                                   "file: give check_validation test_template in that form")
        job, config = self.submitted("off", policy)
        self.assertEqual((job["status"], "performance" in config), ("queued", False))

    def test_a_job_is_refused_when_its_manifest_has_no_knowledge_library(self):
        # The design step returns at once for such a manifest (a designed test's facts go into the
        # library): started, the job would write no benchmark and end with nothing measured.
        policy = {"runner_argv": SESSION, "test_template": STARTS_PYTHON}
        self.refused("on", policy, "the manifest has no knowledge library, without which no leaf test is designed "
                                   "and so no benchmark is written: give the manifest its knowledge")
        # What the designers and their command lack is said first: those are the owner's settings.
        self.refused("runner", {"test_template": STARTS_PYTHON}, "the test designers, who write its benchmarks, have no runner")
        job, config = self.submitted("off", policy)
        self.assertEqual((job["status"], "performance" in config), ("queued", False))

    def test_a_job_with_a_designer_runner_and_a_python_command_is_submitted_with_its_settings(self):
        self.with_knowledge()
        job, config = self.submitted("on", {"runner_argv": SESSION, "test_template": STARTS_PYTHON},
                                     performance={"repetitions": 9})
        self.assertEqual(job["status"], "queued")
        self.assertEqual(config["performance"], {**DEFAULTS, "repetitions": 9})
        self.assertTrue(performance.enabled(config))

    def test_a_graph_contract_job_is_refused_for_the_same_reasons_after_the_leaf_steps_own(self):
        self.graph_contract()
        # What the leaf steps themselves lack is said in their words, as for a job without performance.
        with self.assertRaisesRegex(ValueError, "^The leaf test policy keeps design on, and the test designers "
                                                "have no runner"):
            self.submitted("leaf-steps", {"test_template": STARTS_PYTHON}, performance=True)
        # A policy the leaf steps are content with, whose command starts no interpreter for a benchmark file.
        policy = {"runner_argv": SESSION, "test_template": STARTS_PYTEST}
        self.refused("on", policy, "the command that runs one designed test file does not start a Python interpreter")
        job, config = self.submitted("off", policy)
        self.assertEqual((job["status"], "performance" in config), ("queued", False))

    def test_the_designers_runner_and_the_command_are_looked_for_where_the_design_finds_them(self):
        self.with_knowledge()
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        script, codex = {"runner_argv": [sys.executable, "runner.py"]}, {"runner_argv": ["/usr/bin/codex", "exec"]}
        for config, policy, missing in (
                (script, {"test_template": STARTS_PYTHON}, "have no runner"),
                (codex, {"test_template": STARTS_PYTHON}, None),  # codex runs the designers' sessions itself
                (script, {"runner_argv": SESSION, "test_template": STARTS_PYTHON}, None),
                (script, {"runner_argv": SESSION}, "nothing says how to run one designed file"),
                (codex, {}, "nothing says how to run one designed file"),
                (script, {"runner_argv": SESSION, "test_template": STARTS_PYTEST}, "does not start a Python interpreter"),
                (codex, {"test_template": template("pytest")}, "does not start a Python interpreter"),
                (codex, {"test_template": template("python3", "-B", "-m", "pytest")}, None)):
            with self.subTest(config=config, policy=policy):
                refusal = execution._unconfigured_performance(config, plan, validate_policy(policy))
                if missing is None:
                    self.assertIsNone(refusal)
                else:
                    self.assertIn(missing, refusal)
        # A configuration that names the setting without a leaf test policy (no review makes one) is told so.
        for none in (None, validate_policy({"design": False, "runner_argv": SESSION})):
            self.assertIn("the leaf test design, whose designers write its benchmarks, is off",
                          execution._unconfigured_performance(script, plan, none))
        # Without a template the command is the retained pytest check's: one an interpreter starts serves.
        self.manifest["checks"][0]["argv"] = [sys.executable, "-m", "pytest", "tests"]
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.assertIsNone(execution._unconfigured_performance(script, plan, validate_policy({"runner_argv": SESSION})))
        self.manifest["checks"][0]["argv"] = [sys.executable, "-B", "bin/pytest", "tests"]
        plan = capabilities.plan_capabilities(self.root, self.manifest, excluded=["extra"])
        self.assertIn("does not start a Python interpreter",
                      execution._unconfigured_performance(script, plan, validate_policy({"runner_argv": SESSION})))


class ClaimTests(unittest.TestCase):
    """The claims of the setting, held against what a review reviews when it starts."""
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    direct_job = fixture.ExecutionTests.direct_job

    def setUp(self):
        fixture.ExecutionTests.setUp(self)
        (self.root / "README.md").write_text("# Tiny application\n\nIt is [three times\nfaster](docs/speed.md) than a "
                                             "dictionary.\n")
        self.git("add", "README.md")
        self.git("commit", "--quiet", "-m", "A README")

    def on(self, *claims, **fields):
        return self.controller(check_validation={}, performance={"claims": list(claims), **fields})

    def test_a_claim_that_holds_is_kept_in_the_controller_and_in_a_jobs_configuration(self):
        second = {**CLAIM, "id": "gpu", "kind": "benchmark", "capability": "extra", "device": "gpu", "claimed_gpus": 8,
                  "source": {"file": "README.md", "line": 1, "quote": "three  times\tfaster"}}
        built = self.on(CLAIM, second)
        kept = [CLAIM, {**second, "source": {**second["source"], "quote": "three times faster"}}]
        self.assertEqual(built._config["performance"], {**DEFAULTS, "claims": kept})
        self.assertEqual(performance.claims(built._config), kept)
        self.assertNotEqual(built._profile, self.on(CLAIM)._profile)  # the list is the owner's
        policy = {"runner_argv": SESSION, "test_template": STARTS_PYTHON}
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        job, config = self.direct_job(self.controller(check_validation=policy, performance={"claims": [CLAIM, second]}), "on")
        self.assertEqual(job["status"], "queued")
        self.assertEqual(config["performance"], {**DEFAULTS, "claims": kept})
        self.assertEqual((performance.scope(config), performance.claims(config)), ("declared", kept))
        # A saved job is read again as it was saved, whatever the checkout holds by then.
        again = execution.ExecutionController.from_saved(self.state, job["job_id"])
        self.assertEqual(again._config["performance"]["claims"], kept)

    def test_a_submission_says_how_the_selection_it_planned_measures_each_claim_and_keeps_that_with_the_job(self):
        from nanolize import performance_claims
        second = {**CLAIM, "id": "on-extra", "capability": "extra"}
        # (a check of its own for ``extra``, so that a selection with it can be submitted)
        self.manifest["checks"].append({"name": "export-contract", "argv": [sys.executable, "-c",
                                        "from extra import export; print(export(7))"], "capabilities": ["extra"],
                                        "compare": "output"})
        self.manifest = build_agent_knowledge(self.root, self.manifest)["manifest"]
        owner = self.controller(check_validation={"runner_argv": SESSION, "test_template": STARTS_PYTHON},
                                performance={"claims": [CLAIM, second]})
        # The review opens with the core alone (``extra`` is optional): its receipt says that the first claim is
        # designed and that the second is not applicable.
        self.assertEqual([(row["id"], row["way"], row.get("reason")) for row in performance_claims.review_ways(owner._config, owner.plan)],
                         [("claim-1", "designed", None), ("on-extra", "none", "capability_not_selected")])
        # The selection that is submitted takes ``extra`` in: the submission's answer says the ways for THAT
        # selection, the job keeps them, and one event says that they are not the receipt's.
        whole = {**self.selection(owner), "excluded": []}
        with patch.object(owner, "_launch"):
            job = owner.submit(whole, "ways")
        self.assertEqual([(row["id"], row["way"], row.get("language")) for row in job["performance_claims"]],
                         [("claim-1", "designed", "python"), ("on-extra", "designed", "python")])
        directory = self.state / "jobs" / job["job_id"]
        self.assertEqual(list(performance.submitted_ways(directory).values()), job["performance_claims"])
        said = [event["message"] for event in json.loads((directory / "public.json").read_text())["events"]
                if event.get("codes") == ["performance_ways_differ"]]
        self.assertEqual(said, ["The selection that was submitted is not the one the review's receipt spoke of, and 1 of the "
                                "project's 2 performance claims is measured another way than the receipt said: on-extra: none "
                                "(capability_not_selected) became designed (python). What the job holds itself to is the "
                                "answer of this submission."])
        # The same request again is answered with the same job and the same rows, and starts nothing.
        with patch.object(owner, "_launch"):
            again = owner.submit(whole, "ways")
        self.assertEqual((again["job_id"], again["performance_claims"]), (job["job_id"], job["performance_claims"]))
        # A submission of the selection the review opened with says its ways and no difference.
        same, config = self.direct_job(owner, "as-opened")
        self.assertEqual([(row["id"], row["way"], row.get("reason")) for row in same["performance_claims"]],
                         [("claim-1", "designed", None), ("on-extra", "none", "capability_not_selected")])
        events = json.loads((Path(config["job_dir"]) / "public.json").read_text())["events"]
        self.assertFalse([event for event in events if "performance_ways_differ" in (event.get("codes") or ())])
        # A job whose project declares no claim keeps no such file, and its answer has no such key.
        bare = self.controller(check_validation={"runner_argv": SESSION, "test_template": STARTS_PYTHON}, performance={"claims": []})
        job, config = self.direct_job(bare, "bare")
        self.assertNotIn("performance_claims", job)
        self.assertFalse((Path(config["job_dir"]) / performance.WAYS_FILE).exists())

    def test_a_claim_whose_quote_the_file_does_not_hold_is_refused_with_its_id(self):
        wrong = {**CLAIM, "id": "slower", "source": {**CLAIM["source"], "quote": "It is three times slower"}}
        with self.assertRaisesRegex(ValueError, "^performance claim slower: source.file 'README.md' does not hold "
                                                "source.quote: the words are not in the file"):
            self.on(CLAIM, wrong)
        self.assertFalse(self.state.exists())

    def test_a_claim_on_a_capability_the_plan_has_not_is_refused_with_its_id(self):
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: capability 'training' is no capability "
                                                r"of the plan \(its capabilities: app, core, extra\)$"):
            self.on({**CLAIM, "capability": "training"})
        # A capability the default selection leaves out is one of the plan: whether it can carry a benchmark
        # is decided when the benchmarks are designed.
        self.assertEqual(performance.claims(self.on({**CLAIM, "capability": "extra"})._config)[0]["capability"], "extra")

    def test_a_claim_on_a_file_that_is_none_of_the_reviewed_commit_is_refused(self):
        (self.root / "NOTES.md").write_text("It is three times faster\n")  # in the checkout, in no commit
        for name, words in (("NOTES.md", "is no file of the reviewed commit"), ("tests", "is no regular file of the "
                                                                                 "reviewed commit")):
            with self.subTest(name=name), self.assertRaisesRegex(
                    ValueError, "^performance claim claim-1: source.file " + repr(name) + " " + words):
                self.on({**CLAIM, "source": {**CLAIM["source"], "file": name}})

    def test_a_review_of_a_directory_of_a_larger_repository_reads_the_directorys_files(self):
        # The fixture's project as the directory original/ of a repository that has a README of its own.
        import shutil
        import subprocess
        shutil.rmtree(self.root / ".git")
        (self.base / "README.md").write_text("# Outer\n\nThe outer project is ten times faster.\n")
        for arguments in (("init", "--quiet", "--initial-branch=main"), ("config", "user.name", "Fixture"),
                          ("config", "user.email", "fixture@example.test"), ("add", "original", "README.md"),
                          ("commit", "--quiet", "-m", "Outer")):
            subprocess.check_output(["git", *arguments], cwd=self.base, stderr=subprocess.PIPE)
        with self.assertRaisesRegex(ValueError, "^Execution state must be outside the original repository$"):
            self.on(CLAIM)
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory())) / "private-state"
        built = self.on(CLAIM)  # written with the path the finder gives: relative to the reviewed directory
        self.assertEqual(performance.claims(built._config), [CLAIM])
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: source.file 'original/README.md' is no file "
                                                r"of the reviewed commit \(a claim's path is relative to the reviewed "
                                                r"directory\)$"):
            self.on({**CLAIM, "source": {**CLAIM["source"], "file": "original/README.md"}})
        # A file of the repository outside the reviewed directory is no file of the review.
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: source.file 'README.md' does not hold "
                                                "source.quote"):
            self.on({**CLAIM, "source": {"file": "README.md", "line": 3, "quote": "The outer project is ten times faster."}})

    def test_a_claim_whose_line_is_far_from_its_quote_is_refused_with_the_line_it_is_at(self):
        with self.assertRaisesRegex(ValueError, "^performance claim claim-1: source.quote starts at line 3 of "
                                                "'README.md', not within 5 lines of source.line 40$"):
            self.on({**CLAIM, "source": {**CLAIM["source"], "line": 40}})

    def test_under_the_scope_of_the_leaves_no_claim_is_held_against_anything(self):
        built = self.on({**CLAIM, "capability": "training", "source": {**CLAIM["source"], "file": "MISSING.md"}},
                        scope="leaves")
        self.assertEqual(built._config["performance"], {**DEFAULTS, "scope": "leaves"})

    def test_the_selection_page_lists_the_claims_among_its_planning_notes(self):
        from nanolize.viewer import write_capability_view
        gpu = {**CLAIM, "id": "on-gpu", "device": "gpu", "claimed_gpus": 8}
        plain, on = self.controller(check_validation={}), self.on(CLAIM, gpu)
        before, shown = execution_server._review_plan(plain)["limitations"], execution_server._review_plan(on)["limitations"]
        self.assertEqual(shown[:2], [on.budget_note, on.freeze_note])
        self.assertEqual(shown[2:5], [
            "Performance acceptance is on for what the project itself declares: the 2 claims listed below, at most 20 "
            "timed benchmarks, each allowed to be up to 20% slower than the original. Estimate: each timed benchmark "
            "file is run about 16 times while the contract is frozen and 9 to 15 times for each measured candidate. "
            "A claim is measured by the command claim it names, or by a benchmark a test designer writes for its "
            "capability where that is a selected leaf of the scope you submit with source of its own in a language a "
            "benchmark is designed for; a claim on any other capability is reported as not measured, with the reason. "
            "Each claim's line says which of these it is in the selection this page opens with. "
            "The list is shown here, not edited: for another list, tell the agent that started this review.",
            "Performance claim claim-1, a statement of the project (README.md, line 3): \"It is three times faster\". "
            "Measures: Reading a key of a configuration. Device: CPU. Capability: Core (core). How it is measured: a "
            "test designer writes its benchmark in Python, the language of the source its capability alone owns.",
            "Performance claim on-gpu, a statement of the project (README.md, line 3): \"It is three times faster\". "
            "Measures: Reading a key of a configuration. Device: GPU, measured with one GPU where the job's checks can "
            "get one (the project names 8 GPUs). Capability: Core (core). How it is measured: a test designer writes "
            "its benchmark in Python, the language of the source its capability alone owns, and it is measured with "
            "one GPU where the job's checks can get one."])
        # The page's other notes are what they were, but its own sentence on what it contains: a page that lists
        # claims shows words of the project's documents, to every visitor where it is public, and says so.
        contains = "This public preview contains capability labels, relative file mappings, and summary results."
        omits = "Source contents, local paths, check commands, and captured output are omitted."
        self.assertEqual(before[2:4], [contains, omits])
        says = {contains: "This public preview contains capability labels, relative file mappings, summary results and the "
                          "project's performance claims: the words each quotes from the project's documents, the names of "
                          "those files and how the project itself runs what it measures.",
                omits: "Source contents other than the lines the claims quote, local paths, the checks' commands and "
                       "captured output are omitted."}
        self.assertEqual(shown[5:], [says.get(note, note) for note in before[2:]])
        self.assertNotIn(contains, shown)
        self.assertNotIn(omits, shown)
        page = self.base / "review.html"
        write_capability_view(execution_server._review_plan(on), page, execution={"mode": "api", "submit_url": "/api/jobs"})
        written = page.read_text()
        for said in ("Performance claim on-gpu, a statement of the project (README.md, line 3)", "It is three times faster",
                     "the 2 claims listed below"):
            self.assertIn(said, written)
        self.assertNotIn(str(self.root), written)
        # No claim, and the scope of the leaves: one line each, and no claim's.
        self.assertEqual([line for line in execution_server._review_plan(self.on())["limitations"] if "erformance" in line
                          and not line.startswith("Freeze estimate")],
                         ["Performance acceptance is on, and the project declares no performance (the list of its claims "
                          "is empty): no benchmark is written and nothing is measured. The result will say that the "
                          "project declares no performance, which is neither a pass nor a gap."])
        leaves = execution_server._review_plan(self.on(CLAIM, scope="leaves"))["limitations"]
        self.assertTrue(leaves[2].startswith('Performance acceptance is on for every selected leaf (scope "leaves")'))
        self.assertEqual(leaves[3:], before[2:])  # no claim is listed: the page's own notes are what they were
        self.assertEqual(execution_server._review_plan(self.on())["limitations"][3:], before[2:])

    def test_the_framed_selection_page_knows_the_lines_on_performance_by_how_they_begin(self):
        # Inside the run page the selection page opens on the capability graph alone, and the planning notes wait
        # behind its Show details button, which says how many performance claims they list, or that the project
        # declares none (viewer.js: PERFORMANCE_NOTES, performanceNotes). The page is sent the notes as lines and
        # knows these two kinds by how they begin, so the beginnings are held here to what a review really sends:
        # a sentence changed in performance_claims.review_notes alone would leave the button without its count,
        # and the owner without a word that a list waits, in silence.
        script = (Path(__file__).resolve().parents[1] / "src" / "nanolize" / "assets" / "viewer.js").read_text(encoding="utf-8")
        claim, none = re.search(r'const PERFORMANCE_NOTES = \{claim: "([^"]+)", none: "([^"]+)"\};', script).groups()

        def counted(controller):
            lines = execution_server._review_plan(controller)["limitations"]
            return sum(line.startswith(claim) for line in lines), sum(line.startswith(none) for line in lines)
        gpu = {**CLAIM, "id": "on-gpu", "device": "gpu", "claimed_gpus": 8}
        task = {**CLAIM, "id": "task", "kind": "benchmark", "run": "python bench.py"}
        self.assertEqual(counted(self.on(CLAIM, gpu, task)), (3, 0))  # one line a claim, whatever its kind and device
        self.assertEqual(counted(self.on(CLAIM)), (1, 0))
        self.assertEqual(counted(self.on()), (0, 1))  # the one line that says nothing will be measured
        # A job that measures every selected leaf and a review without the setting have neither line.
        self.assertEqual(counted(self.on(CLAIM, scope="leaves")), (0, 0))
        self.assertEqual(counted(self.controller(check_validation={})), (0, 0))

    @unittest.skipUnless(shutil.which("node"), "Node.js is needed to run the page's script")
    def test_the_framed_selection_pages_button_says_what_a_review_sends_of_performance(self):
        # The page itself, shown the plan a review sends (tests/viewer_page_harness.cjs runs viewer.js over a
        # stand-in for the document): framed, as the run page's stage 02 holds it, its button says the claims that
        # wait among the notes; opened by itself it has no such button, and lists them at once.
        harness = Path(__file__).resolve().parent / "viewer_page_harness.cjs"

        def page(controller, *framed):
            payload = {"plan": execution_server._review_plan(controller), "verification": None,
                       "execution": {"mode": "api", "submit_url": "/api/jobs"}}
            shown = json.loads(subprocess.check_output(["node", str(harness), *framed], input=json.dumps(payload), text=True))
            self.assertEqual(shown["errors"], [])
            return shown
        gpu = {**CLAIM, "id": "on-gpu", "device": "gpu", "claimed_gpus": 8}
        plain = page(self.controller(check_validation={}), "--framed")["details"]
        self.assertRegex(plain["text"], r"^Show details( · \d+ notes?)?$")
        self.assertEqual(plain["title"], "The selection summary, the test scope, the scope check, the planning notes and the chat")
        two = page(self.on(CLAIM, gpu), "--framed")
        self.assertEqual((two["details"]["text"], two["details"]["marked"]), (plain["text"] + " · 2 performance claims", True))
        self.assertIn("the planning notes with the project's 2 performance claims, and the chat", two["details"]["title"])
        self.assertEqual(len([note for note in two["notes"] if note.startswith("Performance claim ")]), 2)
        none = page(self.on(), "--framed")["details"]
        self.assertEqual((none["text"], none["marked"]), (plain["text"] + " · no performance declared", True))
        self.assertEqual(page(self.on(CLAIM, scope="leaves"), "--framed")["details"], plain)
        whole = page(self.on(CLAIM, gpu))
        self.assertIsNone(whole["details"])
        self.assertEqual(whole["notes"], two["notes"])

    def test_a_review_without_the_setting_shows_and_stores_nothing_of_it(self):
        from nanolize.viewer import write_capability_view
        plain = self.controller(check_validation={})
        shown = execution_server._review_plan(plain)
        self.assertEqual(shown["limitations"][:2], [plain.budget_note, plain.freeze_note])
        self.assertFalse([line for line in shown["limitations"] if "erformance" in line])
        self.assertNotIn("performance", json.dumps(plain._config).lower())
        page = self.base / "review.html"
        write_capability_view(shown, page, execution={"mode": "api", "submit_url": "/api/jobs"})
        written = page.read_text()
        # The page's script names, in one statement, how the two kinds of line a review with the setting has
        # begin (to count them on a framed page's button). That statement aside, the written page holds
        # neither sentence: not in its data, not in its markup, not in what else its script says.
        names = re.search(r"const PERFORMANCE_NOTES = \{[^}]*\};", written).group()
        self.assertEqual(written.count(names), 1)
        written = written.replace(names, "")
        self.assertNotIn("Performance acceptance is on", written)
        self.assertNotIn("Performance claim ", written)
        # The page's data, which is what it is given to show, holds the review's notes as they are.
        data = re.search(r'<script id="nanolize-data" type="application/json">(.*?)</script>', written, re.S).group(1)
        self.assertEqual(json.loads(data)["plan"]["limitations"], shown["limitations"])
        for off in (None, False, "off", {"enabled": False, "claims": [CLAIM]}):
            with self.subTest(off=off):
                built = self.controller(check_validation={}, performance=off)
                self.assertEqual((built._config, built._profile), (plain._config, plain._profile))
                self.assertEqual(execution_server._review_plan(built), shown)

    def test_the_receipt_of_a_review_says_how_each_claim_will_be_measured_before_anybody_submits(self):
        # A host reads the receipt, and in an unattended run nobody reads the page: each claim's way is in both.
        runner = [sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"]
        grouped = {**CLAIM, "id": "whole-app", "capability": "app"}

        def started(setting):
            receipt = execution_server.start_execution_review(
                self.root, self.manifest, self.state, runner_argv=runner, allow_execution=True, strategy="fixed",
                public=False, unattended=True, check_validation={}, performance=setting)
            self.addCleanup(execution_server.stop_execution_review, self.state, receipt["review_id"])
            return receipt
        receipt = started({"claims": [CLAIM, grouped]})
        self.assertEqual([{key: value for key, value in row.items() if key != "said"} for row in receipt["performance_claims"]], [
            {"id": "claim-1", "capability": "core", "way": "designed", "language": "python"},
            {"id": "whole-app", "capability": "app", "way": "none", "reason": "capability_groups_others",
             "reason_class": "not_measured"}])
        self.assertTrue(receipt["performance_claims"][1]["said"].startswith(
            "not measured (capability_groups_others): its capability only groups other capabilities"))
        # Beside the receipt, like its other notes: what the service saved does not hold it.
        kept = json.loads((self.state / "reviews" / receipt["review_id"] / "receipt.json").read_text())
        self.assertNotIn("performance_claims", kept)
        # A review whose project declares no claim, and one without the option, say nothing of claims.
        self.assertNotIn("performance_claims", started({"claims": []}))
        self.assertNotIn("performance_claims", started(None))

    def test_a_claim_may_name_a_command_claim_the_manifest_declares_and_no_other(self):
        named = {**CLAIM, "command": "speed"}
        with self.assertRaisesRegex(ValueError, r"^performance claim claim-1: command 'speed' is no command claim of the "
                                                r"manifest \(it declares no performance_commands\)$"):
            self.on(named)
        with patch("nanolize.performance_commands.declared", return_value=[{"id": "memory"}, {"id": "speed"}]):
            self.assertEqual(performance.claims(self.on(named)._config), [named])
            with self.assertRaisesRegex(ValueError, r"is no command claim of the manifest \(its performance_commands: "
                                                    r"memory, speed\)$"):
                self.on({**CLAIM, "command": "other"})

    def test_a_review_is_not_started_for_a_claim_that_does_not_hold(self):
        spawn = Mock()
        with patch.object(execution_server, "subprocess", spawn), self.assertRaisesRegex(
                ValueError, "^performance claim claim-1: capability 'training' is no capability of the plan "
                            r"\(its capabilities: app, core, extra\)$"):
            execution_server.start_execution_review(self.root, self.manifest, self.state, allow_execution=True,
                                                    strategy="fixed", check_validation={},
                                                    performance={"claims": [{**CLAIM, "capability": "training"}]})
        spawn.Popen.assert_not_called()
        self.assertFalse(self.state.exists())


class AdapterTests(unittest.TestCase):
    """The option through the review service, the MCP tool and the review command."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner

    def review(self, *arguments):
        """The review command with ``arguments``, as far as the call of the review service: what it was called with."""
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start, \
                redirect_stdout(io.StringIO()):
            code = cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state",
                             "--allow-execution", *map(str, arguments), "--json"])
        self.assertEqual(code, 0)
        # Whether a person sits at the terminal decides what prints the submit code; it is no option of a controller.
        return start.call_args.args, {key: value for key, value in start.call_args.kwargs.items() if key != "on_submit_code"}

    def test_the_option_is_off_everywhere_unless_asked_for(self):
        for function in (execution.ExecutionController, execution_server.start_execution_review,
                         mcp_server.start_execution_review):
            self.assertIsNone(inspect.signature(function).parameters["performance"].default, function)
        self.assertIsNone(self.review()[1]["performance"])

    def test_the_review_service_rebuilds_its_controller_with_the_option(self):
        policy = {"runner_argv": SESSION, "test_template": STARTS_PYTHON}
        runner = [sys.executable, "-B", str(self.runner), "{worktree}", "{job_dir}"]
        for asked, kept in ((None, None), ({"tolerance_percent": 30}, {**DEFAULTS, "tolerance_percent": 30})):
            spawn, server = Mock(), Mock(url="http://127.0.0.1:12345")
            spawn.Popen.return_value.configure_mock(pid=1, **{"poll.return_value": 1})  # the service "exits" at once
            with self.subTest(performance=asked):
                with patch.object(execution_server, "subprocess", spawn), patch.dict(execution_server._CHILDREN), \
                        self.assertRaisesRegex(OSError, "failed to start"):
                    execution_server.start_execution_review(
                        self.root, self.manifest, self.state, runner_argv=runner, allow_execution=True,
                        strategy="fixed", api_only=True, auth_token="t" * 32,
                        check_validation=policy, **({} if asked is None else {"performance": asked}))
                payload = spawn.Popen.return_value.stdin.write.call_args.args[0]
                sent = json.loads(payload)
                self.assertEqual(sent["controller"]["performance"], asked)
                # The service's own process: its controller gets the option with the others ...
                with patch("sys.stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
                        patch.object(execution_server, "ExecutionController") as built, \
                        patch.object(execution_server, "ReviewServer", return_value=server):
                    execution_server._worker()
                self.assertEqual(built.call_args.kwargs["performance"], asked)
                # ... and a controller built from them keeps what the owner's call asked for.
                again = execution.ExecutionController(sent["path"], sent["manifest"], Path(sent["state_root"]) / "jobs",
                                                      allow_execution=True, **sent["controller"])
                self.assertEqual(again._config.get("performance"), kept)

    def test_a_review_is_not_started_for_a_setting_the_controller_refuses(self):
        spawn = Mock()
        with patch.object(execution_server, "subprocess", spawn), self.assertRaisesRegex(ValueError, re.escape(NEEDS_DESIGN)):
            execution_server.start_execution_review(self.root, self.manifest, self.state, allow_execution=True,
                                                    strategy="fixed",
                                                    check_validation={"design": False}, performance={"scope": "leaves"})
        spawn.Popen.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_the_mcp_tool_passes_the_option_on(self):
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            for value in (True, False, {"enabled": True, "tolerance_percent": 30, "repetitions": 7, "max_repairs": 1}):
                with self.subTest(performance=value):
                    mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True,
                                                      performance=value)
                    self.assertEqual(start.call_args.kwargs["performance"], value)
                    self.assertIs(type(start.call_args.kwargs["performance"]), type(value))

    def test_the_tool_and_the_command_reach_the_controller_with_the_option(self):
        # Only the controller is a stand-in here: the tool and the command call the review service's own start.
        settings = Path(self.base / "performance.json")
        settings.write_text(json.dumps({"max_repairs": 0}))
        with patch.object(execution_server, "ExecutionController", side_effect=ValueError("no review is started")) as built:
            from mcp.server.mcpserver.exceptions import ToolError
            with self.assertRaisesRegex(ToolError, "no review is started"):
                mcp_server.start_execution_review(str(self.root), "caps.json", str(self.state), allow_execution=True,
                                                  performance={"repetitions": 3})
            self.assertEqual(built.call_args.kwargs["performance"], {"repetitions": 3})
            with redirect_stdout(io.StringIO()) as output:
                code = cli.main(["review", str(self.root), "--capabilities", "caps.json", "--state-root",
                                 str(self.state), "--allow-execution", "--performance", str(settings), "--json"])
            self.assertEqual((code, json.loads(output.getvalue())["message"]), (2, "no review is started"))
            self.assertEqual(built.call_args.kwargs["performance"], {"max_repairs": 0})

    def test_the_review_command_takes_on(self):
        self.assertIs(self.review("--performance", "on")[1]["performance"], True)

    def test_performance_off_equals_no_option(self):
        self.assertEqual(self.review("--performance", "off"), self.review())

    def test_the_review_command_reads_the_fields_from_a_json_file(self):
        settings = Path(self.base / "performance.json")
        for fields in ({"tolerance_percent": 12.5, "repetitions": 9, "max_repairs": 0}, {}, {"enabled": False}):
            settings.write_text(json.dumps(fields))
            with self.subTest(fields=fields):
                self.assertEqual(self.review("--performance", settings)[1]["performance"], fields)

    def test_the_review_command_starts_nothing_for_a_file_it_cannot_read(self):
        missing, broken = self.base / "missing.json", self.base / "broken.json"
        broken.write_text("{tolerance_percent: 20")
        for value in (missing, broken):
            with self.subTest(value=value.name), patch("nanolize.execution_server.start_execution_review") as start, \
                    redirect_stdout(io.StringIO()) as output:
                code = cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state",
                                 "--allow-execution", "--performance", str(value), "--json"])
                self.assertEqual(code, 2, output.getvalue())
                start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
