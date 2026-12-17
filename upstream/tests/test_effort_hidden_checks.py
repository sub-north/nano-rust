# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance checks are hidden from the solver, so nothing a solver reads may depend on one.

Field reports (8 of 12 runs): the examiner wrote "Run the supplied standalone accept.py" into the
task prompt. The check is written into the workspace only for the judge, the honest solver
reported the task blocked, and the original baseline ended unverified after 0.6-1.1 M tokens.
"""
import unittest

import test_effort as fixture
from nanolize import effort, prompts
from nanolize.effort_schema import task_suite


class SuiteCase(unittest.TestCase):
    """The fixture's modify task with fields replaced, as task_suite reads it."""

    def refused(self, designed=False, **changed):
        with self.assertRaises(ValueError) as raised:
            task_suite(fixture.suite(**changed), designed=designed)
        return str(raised.exception)

    def accepted(self, designed=False, **changed):
        return task_suite(fixture.suite(**changed), designed=designed)["tasks"][0]


class SolverVisibleTextTests(SuiteCase):
    """What task_suite refuses of the text a solver reads (a task's prompt and its fixtures)."""

    def test_a_prompt_that_tells_the_solver_to_run_a_hidden_check_is_an_invalid_design(self):
        # The prompts the reports quote: the file name alone, its path among the hidden checks, a nested check.
        for prompt in ("Change the default. Run the supplied standalone accept.py from the repository root.",
                       "Change the default, then run .venv/bin/python .task-effort/checks/accept.py.",
                       "Change the default. Execute `ACCEPT.PY` when you are done."):
            with self.subTest(prompt=prompt):
                reason = self.refused(prompt=prompt)
                self.assertIn("Task modify ", reason)
                self.assertIn("hidden", reason)

    def test_a_check_is_named_however_the_path_before_its_name_is_spelled(self):
        # Before: only the bare name, the check's own relative path and .task-effort/checks were read as one.
        for prompt in ("Run python checks/accept.py from the repository root.", "Run python /workspace/accept.py.",
                       "Validate with python -m accept.", "Run .task-effort\\checks\\accept.py afterwards.",
                       "Run [accept.py](accept.py).", 'Run "accept.py": it must exit 0.', "See accept.py:12.",
                       "Run ./accept.py; then stop.", "改完以后运行accept.py。", "Run “accept.py”."):
            with self.subTest(prompt=prompt):
                self.assertIn("hidden", self.refused(prompt=prompt))

    def test_the_refusal_names_the_task_and_neither_the_check_nor_any_task_text(self):
        reason = self.refused(prompt="Private task wording. Run the supplied accept.py.")
        self.assertEqual(reason, "Task modify names a hidden acceptance check in text its solver reads "
                                 "(its prompt or a fixture); checks are written for the judge only, after the solver "
                                 "finished")
        for private in ("Private task wording", "accept.py"):  # whoever reads this did not write the design
            self.assertNotIn(private, reason)

    def test_a_nested_check_is_refused_by_its_path_and_by_its_file_name(self):
        checks = [{"path": "nested/accept_change.py", "content": "assert True\n"}]
        for prompt in ("Run nested/accept_change.py.", "Run accept_change.py.", "python -m accept_change"):
            with self.subTest(prompt=prompt):
                self.assertIn("hidden", self.refused(prompt=prompt, checks=checks))

    def test_a_fixture_the_solver_reads_may_not_name_a_hidden_check_either(self):
        fixtures = [{"path": "README.txt", "content": "Validate with python accept.py before you answer."}]
        self.assertIn("hidden", self.refused(fixtures=fixtures))

    def test_a_fixture_is_not_called_what_a_check_is_called(self):
        # Before: such a fixture was taken for a declared input, and the prompt could send the solver to "accept.py".
        for path in ("accept.py", "checks/accept.py"):
            with self.subTest(path=path):
                reason = self.refused(prompt="Read the input and change the default it describes.",
                                      fixtures=[{"path": path, "content": "DEFAULT = 2\n"}])
                self.assertIn("fixture", reason)

    def test_every_check_of_the_task_is_as_hidden(self):
        checks = [{"path": name, "content": "assert True\n"} for name in ("accept.py", "accept_final.py")]
        self.assertIn("hidden", self.refused(prompt="Change the default. Run accept_final.py afterwards.", checks=checks))

    def test_text_that_only_resembles_a_check_name_is_valid(self):
        for prompt in ("Keep tests/test_accept.py passing and document the change in docs/accept.pyi notes.",
                       "Accept python 3 style defaults in core.py.", "Edit myaccept.py and pre-accept.py.",
                       "Delete the stale accept.pyc cache and accept.py.bak.", "Rename the accept_py helper.",
                       "See pkg.accept.py.", "Follow https://example.org/docs/accept.py for the format.",
                       "Change VALUE. Independent acceptance checks will be run by the judge afterwards.",
                       "Run python -m acceptance_tools afterwards.",
                       # The checks' directory without a file in it sends a solver to no file (a rule it is given too).
                       "Change VALUE. Never edit anything under .task-effort/checks."):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.accepted(prompt=prompt)["prompt"], prompt)


class ReservedNameTests(SuiteCase):
    """A designed task names its check files accept.py or accept_<word>.py, so a name in the text a
    solver reads that is a check's is no product file's.

    Review: a check called core.py made "Change VALUE in core.py to 2" an invalid design (so did
    cli.py, setup.py, run.py and a test's name), after the examiner was paid and with no second
    design; and a check whose name held a space, a plus or a non-ASCII letter was never found in
    the text at all."""

    def check(self, path):
        return [{"path": path, "content": "assert True\n"}]

    def test_a_designed_task_names_its_checks_by_the_reserved_names(self):
        for path in ("accept.py", "accept_1.py", "accept_change_default.py", "nested/accept_modify.py"):
            with self.subTest(path=path):
                self.assertEqual(self.accepted(designed=True, checks=self.check(path))["checks"][0]["path"], path)
        for path in ("core.py", "cli.py", "setup.py", "run.py", "test_default.py", "accept test.py", "accept+v2.py",
                     "vérif.py", "Accept.py", "acceptance.py", "accept_.py", "accept/check.py"):
            with self.subTest(path=path):
                reason = self.refused(designed=True, checks=self.check(path))
                self.assertIn("accept.py or accept_<word>.py", reason)
                self.assertNotIn(path, reason)

    def test_a_product_file_is_named_freely_beside_a_check_with_a_reserved_name(self):
        # Before, with the check called core.py: invalid_task_design.
        for prompt in ("Change VALUE in core.py to 2.", "Add a --verbose flag to the command in cli.py.",
                       "Bump the version in setup.py to 2.0.", "Keep the repository's own test_default.py passing."):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.accepted(designed=True, prompt=prompt)["prompt"], prompt)

    def test_an_owners_own_suite_keeps_the_names_it_has(self):
        # Not designed by an agent: its checks are named as its owner named them, and only
        # a reserved name among them is looked for in the text.
        for path, prompt in (("core.py", "Change VALUE in core.py to 2."), ("verify.py", "Run verify.py when done."),
                             ("cli.py", "The entry point is cli.py.")):
            with self.subTest(path=path):
                self.assertEqual(self.accepted(prompt=prompt, checks=self.check(path))["prompt"], prompt)
        self.assertIn("hidden", self.refused(prompt="Run the supplied accept.py."))  # as a designed task's
        # A path into the checks' directory is a check's whatever the file is called.
        self.assertIn("hidden", self.refused(prompt="Then run .venv/bin/python .task-effort/checks/verify.py.",
                                             checks=self.check("verify.py")))


class HiddenCheckDesignTests(fixture.EffortScenario):
    """A measurement whose examiner designs the task. (That a design which tells the solver to run
    a hidden check is refused before any solver is paid: test_effort_study.)"""

    def test_a_design_whose_check_is_not_named_by_the_reserved_names_is_refused_with_that_reason(self):
        designed = fixture.suite(prompt="Change VALUE in core.py to 2 and confirm it with your own probe.",
                                 checks=[{"path": "core.py", "content": "assert True\n"}])
        with self.designing(designed):
            result = self.measure(tasks=None, runs=1)
        self.assertEqual([call["role"] for call in self.calls], ["examiner"])
        self.assertEqual([stop["reason"] for stop in result["stops"]], ["invalid_task_design"])
        # Before: "names the hidden acceptance check core.py": the product file the task is about.
        self.assertIn("accept.py or accept_<word>.py", result["stops"][0]["detail"])
        self.assertFalse((self.study / "suite.json").exists())

    def test_a_design_that_names_a_product_file_or_has_its_solver_verify_by_itself_is_measured(self):
        for name, prompt in (("product-file", "Change VALUE in core.py to 2 and confirm it with your own probe in "
                                              ".task-effort/scratch."),
                             ("own-probe", "Change VALUE to 2 and confirm it with your own probe in .task-effort/scratch.")):
            with self.subTest(prompt=prompt):
                self.study = self.base / ("study-" + name)
                self.calls.clear()
                with self.designing(fixture.suite(prompt=prompt)):
                    result = self.measure(tasks=None, runs=1)
                self.assertEqual((result["status"], result["stops"]), ("measured", []))
                self.assertEqual([call["role"] for call in self.calls], ["examiner", "solver", "judge"])


class PromptTests(unittest.TestCase):
    def test_the_examiner_is_told_that_checks_are_hidden_from_the_solver(self):
        text = prompts.text("examiner.prompt")
        self.assertIn("hidden from the solver", text)
        self.assertIn("never name, mention or require running a check", text)
        self.assertIn(".task-effort/scratch", text)

    def test_the_examiner_is_told_how_to_name_its_check_files(self):
        text = prompts.text("examiner.prompt")
        self.assertIn("accept.py or accept_<word>.py", text)
        self.assertIn("no file of the repository", text)

    def test_the_examiner_is_told_what_a_task_may_not_require_and_not_that_nothing_may_be_installed(self):
        text = prompts.text("examiner.prompt")
        self.assertIn("no network", text)
        self.assertIn("pytest", text)
        self.assertIn("does not need at run time", text)
        # Review: "nothing installed beyond ... the standard library" left no executable task for a project
        # with third-party runtime dependencies, against what the solver and the judge are told (only into .venv).
        self.assertNotIn("nothing installed beyond", text)
        self.assertNotIn("never require installing a package", text)
        for role in ("solver.prompt", "judge.prompt"):
            self.assertIn("virtual environment", prompts.text(role))

    def test_the_solver_is_told_that_missing_checks_and_tools_are_no_blocker(self):
        text = prompts.text("solver.prompt")
        self.assertIn("independent judge", text)
        self.assertIn("not in your workspace by design", text)
        self.assertIn("is not a blocker", text)
        self.assertIn("Never search for hidden graders", text)  # the rule that keeps them hidden stays

    def test_the_solver_still_reports_a_real_blocker_honestly(self):
        self.assertIn("Report resource, data or configuration blockers honestly", prompts.text("solver.prompt"))

    def test_the_payload_stays_on_the_last_line_for_owner_adapters(self):
        task = fixture.suite()["tasks"][0]
        self.assertIn('"task": "Do modify"', effort._solver_prompt(task).rsplit("\n", 1)[1])


if __name__ == "__main__":
    unittest.main()
