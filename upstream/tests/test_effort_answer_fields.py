# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed task asks for no field of its solver's final answer that the answer does not have.

Field report (tqdm): the examiner's prompt and rubric required the solver's final JSON to hold
changed_files and verification. A solver's answer has status, summary, artifacts, source_references
and blocker, and its schema refuses any other field, so no solver could answer as asked. The hidden
behavior acceptance passed (44 assertions), the judge failed the run for the two missing fields, the
original's baseline was unavailable and the comparison stayed unverified.
"""
import time
import unittest

import test_effort as fixture
from nanolize import effort, effort_runner, effort_schema, prompts
from nanolize.effort_schema import SOLVER_SCHEMA, design_schema, task_suite

REFUSED = ("asks for a field of its solver's final answer that no answer has, in its prompt or its rubric; a solver "
           "answers with status, summary, artifacts, source_references, blocker only, so what a task needs beyond "
           "them is a file it names or a statement in summary")
# The two fields of the report, asked for in each form that is read.
DEMANDS = (
    "Your final answer must be a JSON object with the fields `changed_files` (array of strings) and "
    "`verification` (string).",
    "Your final JSON answer must include `changed_files` and `verification`.",
    'Your final JSON must include the keys "changed_files" and "verification".',
    "Change the default. Return a final JSON object with two fields: `changed_files` and `verification`.",
    "- Finally, respond with a final JSON object containing the keys `changed_files` and `verification`.",
    "The solver's final JSON response includes the top-level fields `changed_files` and `verification`.",
    "The solver's final answer has the required fields `changed_files` (non-empty) and `verification`.",
    "The final answer must be a JSON object with the fields `changed_files` and `verification`.",
    "solver_submission must contain the keys `changed_files` and `verification`.",
    "Your final answer should also include the fields `status`, `summary`, `changed_files` and `verification`.",
    "Your final answer must be a JSON object with these fields:\n- `changed_files`: array of repository-relative "
    "paths\n- `verification`: what you ran\n\nKeep the existing tests passing.",
    "Your final JSON answer must include the following:\n  1. `changed_files` (list of paths)\n  2. `verification` - "
    "commands and results\n",
    'Return your final answer as:\n```json\n{"status": "completed", "summary": "...", "changed_files": ["src/x.py"], '
    '"verification": "..."}\n```',
    'Your final response must be a JSON object like {"changed_files": [...], "verification": {"commands": []}}.',
    # A file is named, but not where the answer is: scratch holds no deliverable, and the log is two sentences back.
    "Put your probes under `.task-effort/scratch/`. Your final answer must be a JSON object with the fields "
    "`changed_files` and `verification`.",
    "Write the log to `.task-effort/outputs/log.txt`. Keep the existing tests passing. Your final answer must be a "
    "JSON object with the fields `changed_files` and `verification`.",
    'Return a final JSON object: {"changed_files": ["..."], "verification": "..."}',
    'Your final JSON, in the following form:\n{\n  "changed_files": [],\n  "verification": ""\n}',
)
# What asks for no such field: the answer's own fields, a file's or the product's fields, and what the
# answer is to say. The first two are how designs of earlier jobs ended their prompts.
ALLOWED = (
    "Finish with a short summary of what you changed and what you verified.",
    "- Finish with a short plain-text summary of what you changed and what you verified.",
    'It is a JSON object with a `samples` array; each sample has the string fields `name`, `operation` (`"set"` or '
    '`"unset"`), `key`, `value`.',
    "Your final JSON answer includes the fields `status`, `summary`, `artifacts`, `source_references` and `blocker` only.",
    "Your final answer must be a JSON object with `status`, `summary`, `artifacts`, `source_references` (each with "
    "`path` and `line`) and `blocker`.",
    'Return your final answer as {"status": "completed", "summary": "...", "artifacts": [], "source_references": '
    '[{"path": "a.py", "line": 1}], "blocker": "none"}.',
    "In the `summary` field of your final answer, say whether `set_key` still preserves comments.",
    "Your final JSON answer must include a `summary` that says whether `set_key` preserves comments.",
    "Your final answer must include the path of the report in `artifacts`.",
    "Write the result to `.task-effort/outputs/report.json` with the keys `changed_files` and `verification`, and "
    "list it under `artifacts` in your final answer.",
    "In your final answer, list the report file, which has the keys `name` and `count`, in `artifacts`.",
    "Your final answer must describe the JSON object the command prints, including the keys `name` and `value`.",
    "The solver's answer must name the keys `name` and `value` of the JSON object that `inspect()` returns.",
    "In your final answer, name the key `quote_mode` that controls quoting.",
    "Add `--json` to the `list` command. Its output must be a JSON object with keys `name` and `value`. In your "
    "final answer, summarize what you changed.",
    "The final JSON written by the tool must contain the keys `total` and `rate`.",
    "The command's final JSON output has the keys `total` and `rate`.",
    "- Return a JSON object with keys `a` and `b` when `--json` is passed.",
    "Make `report()` return a final JSON object with the keys `a` and `b`.",
    "The final response has the attributes `history` and `url` after redirects.",
    "After your change the response has the attributes `status_code` and `headers`.",
    'Your final answer must quote the JSON the command prints, e.g. {"count": 3}.',
    'In your final answer state the output for this input: {"retries": 3}',
    'Your final answer must be the output of the command for {"retries": 3}.',
    'The solver\'s answer quotes the observed output {"count": 3} exactly.',
    "Your final answer must cover these keys:\n- `quote_mode`: what it does\n",
    # Not read, although a field may be meant: nothing says that the answer holds these names as fields.
    "Report `changed_files` and `verification` in your final answer.",
    "Your final answer must include `changed_files` and `verification`.",
    "The final JSON must contain the keys `changed_files` and `verification`.",
)


# The keys of a file the task asks for: what the examiner is told to use instead of answer fields.
FILES = (
    "Write your answer to `.task-effort/answers/answer.json`. Your answer must be a JSON object with the keys "
    "`prediction` and `evidence`.",
    "Write the report to `.task-effort/outputs/report.json` and list it in `artifacts`. Your JSON object must have "
    "the keys `changed_files` and `verification`.",
    "Your JSON must contain the keys `changed_files` and `verification`.",
    "Your JSON output must include the keys `changed_files` and `verification`.",
    "Your submission must be a JSON object with the fields `prediction` and `evidence`.",
    "The solver's answer has the keys `prediction` and `evidence`.",
    "The solver's JSON response includes the fields `prediction` and `evidence`.",
    # Called final, and its sentence or the one before names the file that holds it.
    "Write your final answer to `.task-effort/answers/answer.json`. Your final answer must be a JSON object with the "
    "keys `prediction` and `evidence`.",
    "Your final answer must be a JSON object with the keys `prediction` and `evidence`, saved as "
    "`.task-effort/answers/answer.json`.",
    "- Save the report as `.task-effort/outputs/report.json`\n- Your final JSON must include the keys `changed_files` "
    "and `verification`",
    'Write your final answer to `.task-effort/solutions/answer.json`. Return your final answer as: {"prediction": 1}',
    "Write your final answer to `.task-effort/answers/answer.json`. Your final answer must be a JSON object with "
    "these keys:\n- `prediction`: what you expect\n- `evidence`: why\n",
)


def design(**changed):
    """One modify task as an agent designs it, with ``changed`` fields of it replaced."""
    return fixture.suite(**changed)


class AnswerFieldTests(unittest.TestCase):
    def refused(self, tasks):
        with self.assertRaises(ValueError) as raised:
            task_suite(tasks, designed=True)
        return str(raised.exception)

    def test_a_design_that_asks_for_other_answer_fields_is_refused_in_its_prompt_and_in_its_rubric(self):
        for number, demand in enumerate(DEMANDS):
            with self.subTest(demand=demand):
                key = ("prompt", "rubric")[number % 2]
                # Before: accepted, so the task was sealed with an answer no solver can return.
                self.assertEqual(self.refused(design(**{key: "Change VALUE to 2. " + demand})), "Task modify " + REFUSED)
                self.assertEqual(self.refused(design(**{key: demand + " Then stop."})), "Task modify " + REFUSED)

    def test_text_that_asks_for_no_other_answer_field_is_valid(self):
        for text in ALLOWED:
            with self.subTest(text=text):
                tasks = design(prompt="Change VALUE to 2. " + text, rubric=text + " The change is in core.py.")
                self.assertEqual(task_suite(tasks, designed=True), tasks)

    def test_the_keys_of_a_file_a_task_asks_for_are_not_the_answers(self):
        # Review: each was refused ("asks for a field of its solver's final answer ... what a task needs beyond
        # them is a file it names"), although it names a file or speaks of no final answer at all.
        for text in FILES:
            with self.subTest(text=text):
                tasks = design(prompt="Change VALUE to 2. " + text, rubric=text + " The change is in core.py.")
                self.assertEqual(task_suite(tasks, designed=True), tasks)

    def test_a_run_of_white_space_costs_no_time_and_changes_nothing_that_is_read(self):
        # Review: "Your final answer" + n spaces + "x" took 0.34 s at 200, 2.4 s at 400 and 24 s at 800 inside
        # re, and a prompt or a rubric may be 16000 characters: one padded text hung the validation of a suite.
        heads = ("Your final answer", "Your final answer must be a JSON object with", "Return your final answer as",
                 "Your final answer must be a JSON object with the fields `a`", "The solver's final JSON response")
        for padding in (" " * 800, "\n" * 800, " \t\n" * 300, "\n \n" * 5000, " " * 15900):
            for head in heads:
                started = time.perf_counter()
                self.assertFalse(effort_schema._answer_fields(head + padding + "x") - {"a"})
                self.assertLess(time.perf_counter() - started, 2, (head, len(padding)))  # no subTest: the first stops it
        tasks = design(prompt="Change VALUE to 2. Your final answer" + " " * 15900 + "x")
        started = time.perf_counter()
        self.assertEqual(task_suite(tasks, designed=True), tasks)
        self.assertLess(time.perf_counter() - started, 2)
        # What is read does not depend on how its words are spaced or wrapped.
        spaced = ("Your  final\tanswer   must be a JSON object with the fields\n\n   `changed_files`  and \n "
                  "`verification`.")
        self.assertEqual(effort_schema._answer_fields(spaced), {"changed_files", "verification"})
        wrapped = ("Your final answer must be a JSON object with these fields:\n\n   - `changed_files`: paths\n\n"
                   "   - `verification`: what you ran\n")
        self.assertEqual(effort_schema._answer_fields(wrapped), {"changed_files", "verification"})

    def test_a_rubric_may_name_the_fields_of_the_judges_own_answer(self):
        # A rubric is the judge's text, so "your final answer" there may be the judge's.
        judged = ("Your final answer must be a JSON object with the fields `status`, `reason`, `checks` (each with "
                  "`name`, `passed` and `evidence`), `source_references_valid`, `artifacts_valid` and `blocker`.")
        tasks = design(rubric=judged)
        self.assertEqual(task_suite(tasks, designed=True), tasks)
        self.assertEqual(self.refused(design(prompt=judged)), "Task modify " + REFUSED)  # no solver's
        self.assertEqual(self.refused(design(rubric=judged.replace("`reason`", "`verification`"))), "Task modify " + REFUSED)

    def test_the_names_a_task_may_use_are_the_fields_of_the_solvers_schema(self):
        self.assertEqual(effort_schema.SOLVER_FIELDS, ("status", "summary", "artifacts", "source_references", "blocker"))
        self.assertEqual((tuple(SOLVER_SCHEMA["properties"]), SOLVER_SCHEMA["additionalProperties"]),
                         (effort_schema.SOLVER_FIELDS, False))
        answer = {"status": "completed", "summary": "Changed it.", "artifacts": [], "source_references": [],
                  "blocker": "none"}
        effort_runner._validate(answer, SOLVER_SCHEMA)
        with self.assertRaisesRegex(ValueError, "unknown fields"):  # what the reported task asked every solver for
            effort_runner._validate({**answer, "changed_files": ["core.py"], "verification": "ran it"}, SOLVER_SCHEMA)

    def test_an_owners_own_suite_and_a_frozen_suite_keep_the_validity_they_had(self):
        tasks = design(prompt=DEMANDS[0], rubric=DEMANDS[5])
        self.assertEqual(task_suite(tasks), tasks)

    def test_the_refusal_names_the_task_and_the_rule_and_no_task_text(self):
        reason = self.refused(design(prompt="Private wording. " + DEMANDS[0]))
        self.assertEqual(reason, "Task modify " + REFUSED)
        for private in ("changed_files", "verification", "Private wording"):
            self.assertNotIn(private, reason)

    def test_the_three_roles_are_told_one_contract(self):
        fields = "status, summary, artifacts, source_references and blocker"
        examiner, solver, judge = (prompts.text(name) for name in ("examiner.prompt", "solver.prompt", "judge.prompt"))
        self.assertIn("never for the solver's final answer, which this tool fixes: " + fields, examiner)
        self.assertIn("must not ask for another field, key or format of that answer", examiner)
        self.assertIn("goes into a file the task names under .task-effort/outputs, which the solver lists in artifacts, "
                      "or is stated in summary", examiner)
        self.assertIn("Your final answer has exactly the fields of that JSON (status, summary, artifacts, "
                      "source_references, blocker)", solver)
        self.assertIn("this is never a blocker", solver)
        self.assertIn("has a fixed form: " + fields, judge)
        self.assertIn("look for it in summary and in the files the solver declared, and judge it there", judge)
        # The judge is not told to pass what is missing.
        self.assertIn("a required file, behavior or statement that is nowhere is still missing and fails the run", judge)
        schema = design_schema(["modify"], 1)
        for key in ("prompt", "rubric"):
            described = schema["properties"]["tasks"]["items"]["properties"][key]
            self.assertEqual(described["description"],
                             prompts.render("examiner.schema.answer_rule", fields=", ".join(effort_schema.SOLVER_FIELDS)))
        self.assertIn("(status, summary, artifacts, source_references, blocker)",
                      prompts.render("examiner.schema.answer_rule", fields=", ".join(effort_schema.SOLVER_FIELDS)))
        effort_runner._validate(design(), schema)  # a description is vocabulary a runner checks a result by


class DesignedAnswerTests(fixture.EffortScenario):
    """A measurement whose examiner's task says what its solver's answer holds."""

    def test_a_design_that_asks_for_other_answer_fields_is_refused_before_it_is_frozen_or_any_solver_is_paid(self):
        reported = design(prompt="Restore the lock after a failed map. " + DEMANDS[0],
                          rubric="The checks pass. " + DEMANDS[5])
        with self.designing(reported):
            result = self.measure(tasks=None, runs=1)
        # Before: the suite was sealed, a solver and a judge ran, and the judge failed the run for the two fields.
        self.assertEqual([call["role"] for call in self.calls], ["examiner"])
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]),
                         ("incomplete", ["invalid_task_design"]))
        self.assertIn("Task modify " + REFUSED, result["stops"][0]["detail"])
        self.assertFalse((self.study / "suite.json").exists())

    def test_the_same_task_with_a_file_for_what_it_needs_is_measured(self):
        valid = design(prompt="Restore the lock after a failed map. Write the paths you changed and what you "
                              "verified to `.task-effort/outputs/report.json` (keys `changed_files` and "
                              "`verification`) and list that file in `artifacts`.",
                       rubric="The checks pass, and the declared report names the changed files.")
        with self.designing(valid):
            result = self.measure(tasks=None, runs=1)
        self.assertEqual((result["status"], result["stops"]), ("measured", []))
        self.assertEqual([call["role"] for call in self.calls], ["examiner", "solver", "judge"])
        self.assertEqual(effort._read(self.study / "suite.json"), valid)


if __name__ == "__main__":
    unittest.main()
