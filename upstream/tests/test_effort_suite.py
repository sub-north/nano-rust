# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The task suite of a task-effort study (format 2), the settings a study freezes, and a call's
tokens by category."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from nanolize import effort, effort_runner, effort_stats
from nanolize.effort_schema import STUDY_SETTINGS, TASK_TYPES, study_settings, task_suite
from nanolize.runners import _claude_session as session


def task(name="retry-on-timeout", **changes):
    return {"id": name, "type": "modify", "title": "Retry on a timeout", "prompt": "Make the client retry once.",
            "rubric": "The client retries once and keeps its other behavior.",
            "fixtures": [{"path": "input.txt", "content": "one"}],
            "checks": [{"path": "accept.py", "content": "assert True\n"}], **changes}


def suite(*tasks):
    return {"schema_version": 2, "tasks": list(tasks or [task()])}


class TaskSuiteTests(unittest.TestCase):
    def refused(self, value, said, **options):
        with self.assertRaisesRegex(ValueError, said):
            task_suite(value, **options)

    def test_free_ids_any_number_of_tasks_of_any_type_and_no_second_variant(self):
        given = suite(task("retry-on-timeout"), task("explain.cache", type="understand"), task("Fix_42"),
                      task("second-modify"), task("run-it", type="execute"))
        frozen = task_suite(given)
        self.assertEqual(frozen, given)  # as given, in the order given
        self.assertEqual(task_suite(frozen), frozen)
        self.assertEqual(task_suite(suite(*(task("t%d" % index) for index in range(20))))["tasks"][19]["id"], "t19")
        self.assertEqual({item["type"] for item in task_suite(suite(*(task(kind, type=kind) for kind in TASK_TYPES)))["tasks"]},
                         set(TASK_TYPES))

    def test_a_title_and_fixtures_may_be_left_out(self):
        bare = {key: value for key, value in task().items() if key not in {"title", "fixtures"}}
        frozen = task_suite(suite(bare))["tasks"][0]
        self.assertEqual((frozen["title"], frozen["fixtures"]), ("retry-on-timeout", []))

    def test_a_path_may_name_its_own_directory_and_is_kept_without_it(self):
        given = task(fixtures=[{"path": ".task-effort/inputs/data/a.txt", "content": "a"}],
                     checks=[{"path": ".task-effort/checks/accept.py", "content": "assert True\n"}])
        frozen = task_suite(suite(given))["tasks"][0]
        self.assertEqual((frozen["fixtures"][0]["path"], frozen["checks"][0]["path"]), ("data/a.txt", "accept.py"))

    def test_the_format_a_job_used_is_refused_and_says_why(self):
        variant = {key: task()[key] for key in ("prompt", "rubric", "fixtures", "checks")}
        old = {"id": "modify", "type": "modify", "title": "Old", "capabilities": ["core"],
               "development": variant, "heldout": {**variant, "prompt": "Another"}}
        for value in ({"schema_version": 1, "tasks": [old]}, {"schema_version": 2, "tasks": [old]},
                      {"schema_version": 1, "tasks": [task()]}, suite(task(capabilities=["core"])),
                      suite({**task(), "heldout": variant})):
            self.refused(value, "has the format a nanolize job used.*has no held-out variant: give each task its "
                                "prompt, rubric, fixtures and checks directly, drop capabilities, and write schema_version 2")

    def test_what_is_no_suite_is_refused(self):
        for value in (None, [], {"tasks": [task()]}, {"schema_version": 3, "tasks": [task()]},
                      {"schema_version": True, "tasks": [task()]}, {**suite(), "note": "x"}):
            self.refused(value, "schema_version 2 and tasks")
        for tasks in ([], [task("t%d" % index) for index in range(21)], "one"):
            self.refused({"schema_version": 2, "tasks": tasks}, "1 to 20 tasks")
        # A real run: these refusals named neither the task nor the field, in a suite of up to 20 tasks.
        self.refused(suite({key: value for key, value in task().items() if key != "rubric"}), "Task retry-on-timeout has no rubric$")
        self.refused(suite({key: value for key, value in task().items() if key not in {"rubric", "checks"}}),
                     "Task retry-on-timeout has no rubric and no checks$")
        self.refused(suite(task(note="x", extra=1)), "Task retry-on-timeout has a field the format does not know: extra, note ")
        self.refused(suite(task(), "task"), "Task number 2 is no object with id, type, prompt, rubric, checks")

    def test_an_id_is_a_unique_plain_name(self):
        for name in ("", ".hidden", "../up", "a/b", "a b", "x" * 65, 7, "-dash"):
            self.refused(suite(task(), task(name)), "Task number 2: an id is a short name of letters, digits, dot, dash and "
                                                    "underscore that begins with a letter or a digit; this one is not: ")
        self.refused(suite({key: value for key, value in task().items() if key != "id"}), "Task number 1: an id is .*, and this task has none")
        self.refused(suite(task("same"), task("same")), "Task ids must differ, whatever the case of their letters: same, same")
        self.refused(suite(task("Same"), task("same")), "Task ids must differ, whatever the case of their letters: Same, same")

    def test_the_limits_of_a_task(self):
        file = {"path": "accept.py", "content": "assert True\n"}
        self.refused(suite(task(type="refactor")), "Task retry-on-timeout: type is one of understand, diagnose, modify, execute")
        self.refused(suite(task(prompt=" ")), "Task retry-on-timeout: the prompt holds only white space")
        self.refused(suite(task(prompt="")), "Task retry-on-timeout: the prompt is empty")
        self.refused(suite(task(prompt=7)), "Task retry-on-timeout: the prompt is no text")
        self.refused(suite(task(rubric="x" * 16001)), "Task retry-on-timeout: the rubric has 16001 characters, at most 16000 are allowed")
        self.refused(suite(task(title="x" * 200)), "Task retry-on-timeout: the title has 200 characters, at most 160 are allowed")
        self.refused(suite(task(checks=[])), "1 to 20 hidden acceptance checks")
        self.refused(suite(task(checks=[{**file, "path": "accept_%d.py" % index} for index in range(21)])), "1 to 20 hidden")
        self.refused(suite(task(fixtures=[{"path": "f%d" % index, "content": "x"} for index in range(21)])), "at most 20 fixtures")
        self.refused(suite(task(checks=[{**file, "path": "accept.txt"}])),
                     "Task retry-on-timeout: a check is a Python script, so its path ends in .py; this one does not: accept.txt")
        self.refused(suite(task(checks=[{"path": "accept.py", "content": " \n"}])),
                     "Task retry-on-timeout: the content of the check accept.py holds only white space")
        self.refused(suite(task(checks=[file, file])), "Task retry-on-timeout: the path of a check is given twice, or "
                                                       "lies inside another check's: accept.py")
        self.refused(suite(task(fixtures=[{"path": "a", "content": "x"}, {"path": "a/b", "content": "x"}])),
                     "the path of a fixture is given twice, or lies inside another fixture's: a/b")
        # Review of a real run: such a refusal named neither the task nor the path, and called a check a fixture.
        for group, kind, place, path in (("fixtures", "fixture", "inputs", "../out"), ("fixtures", "fixture", "inputs", "/tmp/x.env"),
                                         ("fixtures", "fixture", "inputs", "sub/../../out"),
                                         ("fixtures", "fixture", "inputs", ".task-effort/checks/x"),
                                         ("checks", "check", "checks", "../out.py"), ("checks", "check", "checks", "/tmp/x.py")):
            self.refused(suite(task(**{group: [{"path": path, "content": "x"}]})),
                         "Task retry-on-timeout: the path of a " + kind + " is relative and stays inside .task-effort/"
                         + place + ", where the tool writes it; this one does not: " + path.replace(".", r"\."))
        self.refused(suite(task(fixtures=[{"path": "a", "content": "x", "mode": 7}])),
                     "Task retry-on-timeout: a fixture is an object with path and content, and nothing else")
        self.refused(suite(task(fixtures=[{"path": "f%d" % index, "content": "x" * 131072} for index in range(9)])),
                     "fixtures and checks exceed 1 MiB")
        self.refused(suite(task(fixtures=[{"path": "data/a", "content": "x" * 131073}])),
                     "Task retry-on-timeout: the content of the fixture data/a has 131073 characters, at most 131072 are allowed")

    def test_text_a_solver_reads_never_names_a_hidden_check_whoever_wrote_the_suite(self):
        for designed in (False, True):
            self.refused(suite(task(prompt="Make it retry, then run accept.py to confirm.")),
                         "Task retry-on-timeout names a hidden acceptance check in text its solver reads", designed=designed)
            self.refused(suite(task(fixtures=[{"path": "notes.txt", "content": "see .task-effort/checks/accept.py"}])),
                         "names a hidden acceptance check", designed=designed)
            self.refused(suite(task(fixtures=[{"path": "accept.py", "content": "x"}])),
                         "has a fixture that is called as one of its hidden acceptance checks", designed=designed)
        task_suite(suite(task(rubric="The judge runs accept.py.")))  # the rubric is the judge's

    def test_a_designed_suite_supplies_every_input_it_names(self):
        named = task(prompt="Read .task-effort/inputs/sample.env and make the client retry.")
        self.refused(suite(named), "Task retry-on-timeout names an input under .task-effort/inputs that is none of its "
                                   "fixtures.*a task supplies every input file it names", designed=True)
        checked = task(checks=[{"path": "accept.py", "content": "assert open('.task-effort/inputs/other.txt').read()\n"}])
        self.refused(suite(checked), "names an input under .task-effort/inputs that is no fixture of the task", designed=True)
        task_suite(suite(task(prompt="Read .task-effort/inputs/input.txt and make the client retry.")), designed=True)
        task_suite(suite(named))  # a suite of the user's own is not held to this rule

    def test_a_designed_suite_asks_for_no_field_a_solvers_answer_lacks(self):
        asked = task(prompt="Make it retry. Your final answer must be a JSON object with the fields `changed_files` "
                            "and `verification`.")
        self.refused(suite(asked), "Task retry-on-timeout asks for a field of its solver's final answer that no answer has",
                     designed=True)
        task_suite(suite(task(prompt="Make it retry. Your final answer must be a JSON object with the fields `status` "
                                     "and `summary`.")), designed=True)
        task_suite(suite(asked))

    def test_a_designed_suite_calls_its_checks_by_the_reserved_names(self):
        named = task(checks=[{"path": "test_retry.py", "content": "assert True\n"}])
        self.refused(suite(named), "a designed task calls its acceptance check files accept.py or accept_<word>.py", designed=True)
        task_suite(suite(task(checks=[{"path": "accept_retry.py", "content": "assert True\n"}])), designed=True)
        task_suite(suite(named))  # the user may call a check of their own as they like

    def test_the_given_suite_is_not_changed(self):
        given = suite({key: value for key, value in task().items() if key != "title"})
        before = copy.deepcopy(given)
        task_suite(given)
        self.assertEqual(given, before)


class StudySettingsTests(unittest.TestCase):
    def test_what_makes_runs_comparable_is_in_the_digest_and_nothing_else_is(self):
        first = study_settings({"model": "one-model"})
        self.assertEqual(set(first), {*STUDY_SETTINGS, "runner_executable", "runner_settings_sha256", "settings_sha256"})
        self.assertFalse({"runs", "repetitions", "concurrency", "max_total_tokens", "keep_workspaces"} & set(first))
        self.assertEqual(study_settings({"model": "one-model"})["settings_sha256"], first["settings_sha256"])
        runner = [sys.executable, "-B", "runner.py"]
        for change in ({"model": "another-model"}, {"reasoning_effort": "high"}, {"runner_argv": runner},
                       {"grading": "agent"}, {"run_timeout": 60}, {"judge_timeout": 60}, {"max_output_bytes": 4096},
                       {"check_runner_argv": [sys.executable, "-I", "-B", "{acceptance_runner}", "{check_path}"]}):
            self.assertNotEqual(study_settings({"model": "one-model", **change})["settings_sha256"], first["settings_sha256"], change)
        self.assertEqual(study_settings({"model": "one-model", "runner_argv": runner})["runner_executable"][0],
                         str(Path(sys.executable).resolve()))

    def test_the_model_a_runner_pins_is_the_studys_and_none_stays_none(self):
        pinned = study_settings({"runner_argv": [sys.executable, "-B", "runner.py", "--model", "pinned-model"]})
        self.assertEqual(pinned["model"], "pinned-model")
        self.assertIsNone(study_settings({"runner_argv": [sys.executable, "-B", "runner.py"]})["model"])
        # Code that uses nanolize as a library reads nothing of the owner's Codex configuration.
        self.assertIsNone(study_settings()["model"])

    def test_unusable_settings_are_refused(self):
        for value, said in (({"repetitions": 3}, "hold only"), ({"grading": "strict"}, "grading"),
                            ({"run_timeout": 0}, "--run-timeout is a number of seconds"), ({"judge_timeout": "long"}, "--judge-timeout is"),
                            ({"max_output_bytes": 10}, "max_output_bytes"), ({"model": "a model"}, "model"),
                            ({"synthetic": 1}, "synthetic"), ({"runner_argv": "codex exec"}, "--runner-argv must be a command"),
                            ({"check_runner_argv": ["python", "{check_path}"]}, "check"), ("fast", "hold only"),
                            ({"runner_argv": ["bash", "-c", "codex exec"]}, "not a shell command"),
                            ({"runner_argv": ["codex", "exec", "resume", "--last"]}, "fresh sessions")):
            with self.assertRaisesRegex(ValueError, said):
                study_settings(value)


class TokenCategoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.call = Path(self.temporary.name)

    def categories(self, *events):
        """What a call whose runner printed ``events`` is counted as: (its receipt's usage, its tokens by category, its cost)."""
        text = "\n".join(json.dumps(event) for event in events) + "\n"
        (self.call / "stdout.ndjson").write_text(text)
        usage = effort_runner.usage_from_events(text)
        return (usage, *effort.token_categories(self.call, {"usage": usage}))

    def test_a_codex_sessions_turns_are_uncached_input_cached_input_and_output(self):
        usage, found, cost = self.categories(
            {"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 700, "output_tokens": 50,
                                                 "reasoning_output_tokens": 20}},
            {"type": "turn.completed", "usage": {"input_tokens": 2000, "input_tokens_details": {"cached_tokens": 1500},
                                                 "output_tokens": 80}})
        self.assertEqual(found, {"uncached_input": 800, "cached_input": 2200, "cache_write": 0, "output": 130})
        self.assertEqual((sum(found.values()), cost), (usage["total_tokens"], None))  # reasoning is part of the output
        self.assertEqual(effort_stats.weighted_tokens(found, effort_stats.DEFAULT_WEIGHTS), 800 + 220 + 650)

    def test_a_claude_session_names_what_it_wrote_to_the_cache_and_the_total_stays_what_it_was(self):
        counts = {"input": 105, "cache_creation": 200, "cache_read": 700, "output": 41}
        self.assertEqual(session.usage(counts), {"input_tokens": 1005, "output_tokens": 41, "cached_input_tokens": 700})
        block = session.usage(counts, written=True)  # what a role call reports
        self.assertEqual(block, {"input_tokens": 1005, "output_tokens": 41, "cached_input_tokens": 700,
                                 "cache_write_tokens": 200})
        aggregate = {"type": "nanolize.usage", "schema_version": 1, "scope": "all_calls", "complete": True}
        usage, found, cost = self.categories({**aggregate, "usage": block, "cost_usd": 0.125})
        # The harness counts what it counted: every reader of the total (a job's token limit) sees no change.
        without = effort_runner.usage_from_events(json.dumps({**aggregate, "usage": {
            key: value for key, value in block.items() if key != "cache_write_tokens"}}))
        self.assertEqual(usage, without)
        self.assertEqual((usage["status"], usage["total_tokens"], usage["input_tokens"]), ("complete", 1046, 1005))
        self.assertEqual(found, {"uncached_input": 105, "cached_input": 700, "cache_write": 200, "output": 41})
        self.assertEqual((sum(found.values()), cost), (1046, 0.125))
        self.assertEqual(effort_stats.weighted_tokens(found, effort_stats.DEFAULT_WEIGHTS), 105 + 70 + 250 + 205)

    def test_the_adapters_event_names_the_cost_only_where_it_is_known(self):
        said = []
        from unittest.mock import patch
        with patch.object(session, "say", side_effect=said.append):
            session.say_usage({"input": 1, "cache_creation": 2, "cache_read": 3, "output": 4}, 0.5, written=True)
            session.say_usage({"input": 1, "cache_creation": 2, "cache_read": 3, "output": 4}, None, written=True)
            session.say_usage({"input": 1, "cache_creation": 2, "cache_read": 3, "output": 4})  # an author's, a controller's
        self.assertEqual([("cost_usd" in event, event.get("cost_usd"), event["usage"].get("cache_write_tokens")) for event in said],
                         [(True, 0.5, 2), (False, None, 2), (False, None, None)])

    def test_a_call_without_numbers_has_no_categories(self):
        self.assertEqual(effort.token_categories(self.call, {"usage": {"status": "unavailable", "input_tokens": None}}), (None, None))
        self.assertEqual(effort.token_categories(self.call, {}), (None, None))
        usage, found, cost = self.categories({"type": "error", "message": "stopped"})
        self.assertEqual((usage["status"], found, cost), ("unavailable", None, None))

    def test_checks_that_ran_without_a_model_cost_nothing_in_any_category(self):
        usage = {"status": "complete", "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                 "reasoning_output_tokens": 0, "total_tokens": 0, "source": "programmatic_checks"}
        self.assertEqual(effort.token_categories(self.call, {"usage": usage}),
                         (dict.fromkeys(effort_stats.CATEGORIES, 0), None))

    def test_what_a_stream_says_is_bounded_by_what_the_receipt_counted(self):
        # Only the events the usage was counted from are read, and never more cache writes than uncached input.
        (self.call / "stdout.ndjson").write_text("\n".join(json.dumps(event) for event in (
            {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 5, "cache_write_tokens": 900}},
            {"type": "nanolize.usage", "usage": {"cache_write_tokens": 50}, "cost_usd": 3},
            "not an event", {"type": "turn.completed", "usage": "none"})) + "\nnot json\n")
        usage = {"status": "complete", "input_tokens": 100, "output_tokens": 5, "cached_input_tokens": 40,
                 "total_tokens": 105, "source": "codex_turn_events"}
        self.assertEqual(effort.token_categories(self.call, {"usage": usage}),
                         ({"uncached_input": 0, "cached_input": 40, "cache_write": 60, "output": 5}, None))


if __name__ == "__main__":
    unittest.main()
