# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small real call of each runner before any work depends on it (runner_trial).

A broken runner showed only at its first real call, and a job's author is first called after its
whole freeze: more than seven hours in, for a large original. The trial calls every runner that
is not nanolize's built-in codex command once, as a command and MCP tool before a job is
submitted and as a job's first step, where a failure pauses the job resumably instead of failing
it. Every runner here is a stand-in: no model is called.
"""
import inspect
import io
import json
import os
import signal
import stat
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import test_execution as fixture
from nanolize import cli, effort_runner, execution, execution_server, mcp_server, runner_trial

USAGE = "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 7, 'output_tokens': 2}}))\n"
# An author as execution._run_runner starts one: the prompt on standard input, the workspace as
# working directory. It says where it ran and what it read, then does what the prompt asks.
AUTHOR = ("import json, os, pathlib, sys\n"
          "prompt = sys.stdin.read()\n"
          "pathlib.Path(sys.argv[1]).write_text(json.dumps({'cwd': os.getcwd(), 'argv': sys.argv[2:], 'prompt': prompt,\n"
          "    'files': sorted(str(p.relative_to('.')) for p in pathlib.Path('.').rglob('*') if '.git' not in p.parts)}))\n"
          "pathlib.Path('" + runner_trial.FILE + "').write_text('ok')\n" + USAGE)
# A role as effort_runner.run_agent starts one: it answers what the schema asks for.
ROLE = ("import json, os, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        "schema = json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "pathlib.Path(sys.argv[3]).write_text(json.dumps({'cwd': os.getcwd(), 'prompt': prompt, 'schema': schema,\n"
        "    'files': sorted(os.listdir('.'))}))\n"
        "answer = {'ok': True} if 'ok' in schema['properties'] else {'calls': [{'tool': '" + runner_trial.TOOL + "',\n"
        "    'arguments_json': '{}', 'request_id': None, 'background': None, 'when': None}], 'reason': 'trial',\n    'follow': None}\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(answer))\n" + USAGE)


class TrialTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def author(self, program=AUTHOR, name="author"):
        return [sys.executable, "-c", program, str(self.base / (name + ".json")), "{worktree}", "{plan_path}"]

    def role(self, name, program=ROLE):
        return [sys.executable, "-c", program, "{result_path}", "{schema_path}", str(self.base / (name + ".json"))]

    def seen(self, name):
        return json.loads((self.base / (name + ".json")).read_text())

    def only(self, **settings):
        """The trial of one stand-in runner: a fixed job without leaf test validation."""
        settings = {"strategy": "fixed", "check_validation": False, **settings}
        return runner_trial.try_runners(allow_execution=True, **settings)

    def test_every_given_runner_is_called_once_the_way_a_job_calls_it_and_passes(self):
        result = runner_trial.try_runners(
            self.author(), controller_policy={"runner_argv": self.role("controller")},
            check_validation={"runner_argv": self.role("check_validation")}, allow_execution=True)
        self.assertEqual((result["status"], result["not_tried"]), ("passed", []))
        self.assertEqual([record["runner"] for record in result["runners"]], ["author", "controller", "check_validation"])
        for record in result["runners"]:
            self.assertEqual((record["ok"], record["checks"], record["reason"], record["errors"], record["exit_code"]),
                             (True, {"session": True, "answer": True, "usage": True}, None, [], 0), record)
            self.assertEqual(record["usage"]["tokens"], 9, record)  # as the job reads it from the runner's events
            self.assertGreater(record["seconds"], 0)
        # The author: the owner's argv with the workspace's paths, the workspace as working directory,
        # which is a fresh empty authoring repository holding only where a job's contract stands.
        author = self.seen("author")
        self.assertEqual([os.path.realpath(path) for path in author["argv"]],
                         [author["cwd"], author["cwd"] + "/.nanolize-rewrite/contract.json"])
        self.assertEqual(author["files"], [".nanolize-rewrite", ".nanolize-rewrite/contract.json"])
        self.assertEqual(author["prompt"], runner_trial.author_prompt())
        self.assertIn(runner_trial.FILE, author["prompt"])
        # The controller: a round's own answer schema; the test designers: one field. Each prompt ends
        # as a job's does, with a payload line and the isolation notice.
        from nanolize.strategies.controller import answer_schema
        controller, writer = (self.seen(name) for name in ("controller", "check_validation"))
        # As a runner is handed it: a field an answer may leave out (follow's repair) is required and may be null.
        self.assertEqual(controller["schema"], effort_runner.given(answer_schema()))
        self.assertEqual(controller["prompt"], effort_runner.as_sent(runner_trial.controller_prompt()))
        self.assertIn('tool "' + runner_trial.TOOL + '"', controller["prompt"])
        self.assertEqual(writer["schema"], runner_trial.SCHEMA)
        self.assertEqual(writer["prompt"], effort_runner.as_sent(runner_trial.role_prompt()))
        for prompt in (runner_trial.controller_prompt(), runner_trial.role_prompt()):
            self.assertEqual(json.loads(prompt.rsplit("\n", 1)[1]), runner_trial.PAYLOAD)
        # Every workspace was temporary and empty, and is gone: none was a job's.
        places = [Path(run["cwd"]) for run in (author, controller, writer)]
        self.assertEqual(len(set(places)), 3)
        for place, run in zip(places[1:], (controller, writer)):
            self.assertEqual(run["files"], [])
        for place in places:
            self.assertFalse(place.exists(), place)
            self.assertFalse(place.is_relative_to(self.base))

    def test_an_author_that_exits_non_zero_is_a_failed_record_with_its_last_lines(self):
        broken = ("import sys\nsys.stdin.read()\nprint('starting session', flush=True)\n"
                  "print('\\x1b[31merror: API Error: 403 forbidden\\x1b[0m', file=sys.stderr)\nsys.exit(3)\n")
        result = self.only(runner_argv=[sys.executable, "-c", broken])  # no exception: a result
        record, = result["runners"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual((record["runner"], record["ok"], record["reason"], record["exit_code"], record["usage"]),
                         ("author", False, "session_failed", 3, None))
        self.assertEqual(record["checks"], {"session": False, "answer": False, "usage": False})
        self.assertEqual(record["errors"], ["starting session", "error: API Error: 403 forbidden"])  # no escapes
        self.assertEqual(runner_trial.said(record),
                         "The author's runner did not pass its trial call: its session ended with exit status 3.")

    def test_a_runner_reports_its_error_events_before_its_other_lines(self):
        events = ("import json, sys\nsys.stdin.read()\nprint('x' * 5000, flush=True)\n"
                  "print(json.dumps({'type': 'error', 'message': 'You have hit your usage limit.'}))\n"
                  "print(json.dumps({'type': 'turn.failed', 'error': {'message': 'usage limit'}}))\nsys.exit(1)\n")
        record, = self.only(runner_argv=[sys.executable, "-c", events])["runners"]
        self.assertEqual(record["errors"], ["You have hit your usage limit.", "usage limit", "x" * runner_trial.LINE])

    def test_an_event_line_of_any_shape_is_read_without_an_error(self):
        # Before: a line whose "type" is no string raised while a failing runner's last lines were read,
        # which made the record a trial_error and, in a job, an error that ended the job.
        odd = ("import sys\nsys.stdin.read()\nprint('{\"type\": [\"x\"]}')\nprint('{\"type\": {\"a\": 1}, \"error\": 3}')\n"
               "print('error: no credentials')\nsys.exit(1)\n")
        lines = "print('{\"type\": [\"x\"]}')\nprint('{\"type\": \"item.completed\", \"item\": {\"type\": [\"y\"]}}')\n"
        role = self.role("v", ROLE + lines)
        config = runner_trial.settings([sys.executable, "-c", odd], "fixed", None, {"runner_argv": role})
        for guard in (None, lambda: None):  # the command, and a job
            author, writer = runner_trial.trial(config, guard=guard)["runners"]
            self.assertEqual((author["reason"], author["exit_code"], author["errors"]),
                             ("session_failed", 1, ["error: no credentials"]))
            self.assertEqual((writer["ok"], writer["usage"]["tokens"]), (True, 9))
        # The job's own readers of a runner's events, which the trial uses, take such lines too.
        log = self.base / "runner.log"
        log.write_text('{"type": ["x"]}\n{"type": {"a": 1}, "usage": {"input_tokens": 50}}\n'
                       '{"type": "turn.completed", "usage": {"input_tokens": 7, "output_tokens": 2}}\n')
        self.assertEqual(execution._runner_usage(log, 0)["tokens"], 9)
        self.assertIsNone(execution._runner_unavailable({"job_dir": str(self.base), "root": str(self.base)}, 0, log))
        usage = effort_runner.usage_from_events(log.read_text() + '{"item": {"type": ["y"]}}\n')
        self.assertEqual((usage["status"], usage["total_tokens"]), ("complete", 9))

    def test_a_role_that_writes_no_answer_fails_its_answer_check(self):
        silent = "import json, sys\nsys.stdin.read()\n" + USAGE
        for name, settings in (("controller", {"strategy": "controller", "controller_policy": {"runner_argv": self.role("c", silent)}}),
                               ("check_validation", {"check_validation": {"runner_argv": self.role("v", silent)}})):
            with self.subTest(runner=name):
                result = self.only(runner_argv=self.author(), **settings)
                author, record = result["runners"]
                self.assertTrue(author["ok"])  # one runner's failure is that runner's alone
                self.assertEqual((result["status"], record["runner"], record["ok"], record["reason"]),
                                 ("failed", name, False, "no_answer"))
                self.assertEqual(record["checks"], {"session": True, "answer": False, "usage": True})

    def test_an_answer_of_another_form_fails_and_says_what_the_schema_check_found(self):
        other = ("import json, pathlib, sys\nsys.stdin.read()\n"
                 "pathlib.Path(sys.argv[1]).write_text(json.dumps({'ok': True}))\n" + USAGE)
        record = self.only(runner_argv=self.author(), strategy="controller",
                           controller_policy={"runner_argv": self.role("c", other)})["runners"][1]
        self.assertEqual((record["ok"], record["reason"], record["checks"]["answer"]), (False, "invalid_answer", False))
        self.assertEqual(record["errors"][0], "Result is missing required fields")

    def test_the_controllers_trial_answers_in_the_schema_of_the_job_it_tries(self):
        # A round's schema names the tools its job has: the tool of a switch of the owner's (compare_performance)
        # only where the switch is on. The trial was given the strategy settings alone, so its schema left that
        # tool out of a job whose rounds may name it.
        from nanolize import strategies
        strategy = strategies.normalize("controller", {"runner_argv": self.role("controller")})
        seen = []
        with patch.object(runner_trial, "_agent", side_effect=lambda name, runner, schema, *rest, **options:
                          seen.append(schema)), patch.object(runner_trial.codex_boundary, "private_paths", return_value=[]):
            for config in ({"strategy": strategy}, {"strategy": strategy, "performance": {}}):
                runner_trial._controller(config, self.base, 60, None)
        plain, judged = (schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"] for schema in seen)
        self.assertEqual(sorted(set(judged) - set(plain)), ["compare_performance"])
        self.assertIn(runner_trial.TOOL, plain)

    def test_a_controller_that_writes_into_its_read_only_workspace_fails_as_its_rounds_would(self):
        writes = ROLE + "pathlib.Path('notes.txt').write_text('scratch')\n"
        record = self.only(runner_argv=self.author(), strategy="controller",
                           controller_policy={"runner_argv": self.role("c", writes)})["runners"][1]
        self.assertEqual((record["ok"], record["reason"], record["checks"]["answer"]), (False, "workspace_changed", False))
        # A test designer's workspace is its own to write in.
        self.assertTrue(self.only(runner_argv=self.author(),
                                  check_validation={"runner_argv": self.role("v", writes)})["runners"][1]["ok"])

    def test_a_runner_that_reports_no_usage_fails_its_usage_check(self):
        quiet_author = AUTHOR.replace(USAGE, "")
        quiet_role = ROLE.replace(USAGE, "")
        result = self.only(runner_argv=self.author(quiet_author),
                           check_validation={"runner_argv": self.role("v", quiet_role)})
        self.assertEqual(result["status"], "failed")
        for record in result["runners"]:
            self.assertEqual((record["ok"], record["reason"], record["checks"]),
                             (False, "no_usage", {"session": True, "answer": True, "usage": False}), record)
        self.assertIsNone(result["runners"][0]["usage"])
        self.assertEqual(result["runners"][1]["usage"]["status"], "unavailable")
        # An adapter's own aggregate is usage a role's receipt counts (effort_runner.usage_from_events).
        aggregate = ROLE.replace(USAGE, "print(json.dumps({'type': 'nanolize.usage', 'schema_version': 1, 'scope': "
                                        "'all_calls', 'complete': True, 'usage': {'input_tokens': 3, 'output_tokens': 1}}))\n")
        record = self.only(runner_argv=self.author(), check_validation={"runner_argv": self.role("v", aggregate)})["runners"][1]
        self.assertEqual((record["ok"], record["usage"]["tokens"]), (True, 4))

    def test_an_author_whose_usage_event_counts_no_token_fails_its_usage_check(self):
        # Before: an author whose session failed before any model call (a wrong model) and whose
        # closing event carried counts of zero had its usage check recorded as passed.
        nothing = "print(json.dumps({'type': 'result', 'is_error': True, 'usage': {'input_tokens': 0, 'output_tokens': 0}}))\n"
        refused = "import json, sys\nsys.stdin.read()\n" + nothing + "sys.exit(1)\n"
        record, = self.only(runner_argv=[sys.executable, "-c", refused])["runners"]
        self.assertEqual((record["ok"], record["reason"], record["checks"]),
                         (False, "session_failed", {"session": False, "answer": False, "usage": False}))
        self.assertEqual(record["usage"], {"status": "reported", "tokens": 0})  # what the job's reader read
        # The same count from a session that did everything else: no usage is why it does not pass.
        record, = self.only(runner_argv=self.author(AUTHOR.replace(USAGE, nothing)))["runners"]
        self.assertEqual((record["ok"], record["reason"], record["checks"]),
                         (False, "no_usage", {"session": True, "answer": True, "usage": False}))
        # A count above zero in any of the kinds the job adds up is usage.
        cached = nothing.replace("'input_tokens': 0", "'cache_read_input_tokens': 5")
        record, = self.only(runner_argv=self.author(AUTHOR.replace(USAGE, cached)))["runners"]
        self.assertEqual((record["ok"], record["checks"]["usage"], record["usage"]["tokens"]), (True, True, 5))

    def test_a_role_whose_usage_events_count_no_token_fails_its_usage_check(self):
        # Before: a role that answered and whose events counted nothing passed, since its receipt
        # calls a count of zero from a session that succeeded complete.
        zero = ROLE.replace(USAGE, USAGE.replace("7", "0").replace("2", "0"))
        aggregate = ROLE.replace(USAGE, "print(json.dumps({'type': 'nanolize.usage', 'schema_version': 1, 'scope': "
                                        "'all_calls', 'complete': True, 'usage': {'input_tokens': 0, 'output_tokens': 0}}))\n")
        for name, settings in (("controller", {"strategy": "controller", "controller_policy": {"runner_argv": self.role("c", zero)}}),
                               ("check_validation", {"check_validation": {"runner_argv": self.role("v", zero)}}),
                               ("check_validation", {"check_validation": {"runner_argv": self.role("a", aggregate)}})):
            with self.subTest(runner=name, settings=sorted(settings)):
                result = self.only(runner_argv=self.author(), **settings)
                author, record = result["runners"]
                self.assertTrue(author["ok"])
                self.assertEqual((result["status"], record["runner"], record["ok"], record["reason"], record["checks"]),
                                 ("failed", name, False, "no_usage", {"session": True, "answer": True, "usage": False}))
                # What the role's receipt read stays in the record.
                self.assertEqual((record["usage"]["status"], record["usage"]["tokens"]), ("complete", 0))

    def test_an_author_that_writes_no_file_or_does_not_end_in_time_fails(self):
        idle = "import json, sys\nsys.stdin.read()\n" + USAGE
        record, = self.only(runner_argv=[sys.executable, "-c", idle])["runners"]
        self.assertEqual((record["ok"], record["reason"], record["checks"]),
                         (False, "no_answer", {"session": True, "answer": False, "usage": True}))
        slow = "import sys, time\nsys.stdin.read()\ntime.sleep(60)\n"
        record, = self.only(runner_argv=[sys.executable, "-c", slow], timeout=1)["runners"]
        self.assertEqual((record["ok"], record["reason"], record["exit_code"]), (False, "timed_out", execution.TIME_LIMITED))
        self.assertLess(record["seconds"], 30)

    def test_a_runner_that_cannot_be_started_is_a_failed_record(self):
        record, = self.only(runner_argv=[str(self.base / "no-such-runner")])["runners"]
        self.assertEqual((record["ok"], record["reason"]), (False, "not_started"))
        self.assertIn("FileNotFoundError", record["errors"][0])
        missing = self.only(runner_argv=self.author(), check_validation={"runner_argv": [str(self.base / "no-such-role")]})
        self.assertEqual((missing["runners"][1]["ok"], missing["runners"][1]["reason"]), (False, "session_failed"))

    def codex_on_path(self):
        """A stand-in codex first on PATH that leaves a mark when anything runs it."""
        tools, mark = self.base / "bin", self.base / "codex-ran"
        tools.mkdir()
        (tools / "codex").write_text("#!/bin/sh\necho ran >> " + str(mark) + "\nexit 1\n")
        os.chmod(tools / "codex", stat.S_IRWXU)
        environment = patch.dict(os.environ, {"PATH": str(tools) + os.pathsep + os.environ["PATH"]})
        environment.start()
        self.addCleanup(environment.stop)
        return mark

    def test_the_built_in_codex_command_is_never_tried(self):
        mark = self.codex_on_path()
        # Every runner is the built-in command: no process is started at all.
        with patch("subprocess.Popen", side_effect=AssertionError("a process was started")):
            result = runner_trial.try_runners(check_validation={}, allow_execution=True)
        self.assertEqual((result["status"], result["runners"]), ("passed", []))
        self.assertEqual(result["not_tried"], ["author", "controller", "check_validation"])
        # Naming the built-in commands changes nothing: they are the built-in commands.
        with patch("subprocess.Popen", side_effect=AssertionError("a process was started")):
            named = runner_trial.try_runners(list(execution.DEFAULT_RUNNER), check_validation={
                "runner_argv": effort_runner.default_runner()}, allow_execution=True)
        self.assertEqual((named["runners"], named["not_tried"]), (result["runners"], result["not_tried"]))
        # An owner's controller beside a codex author: the controller alone is called.
        mixed = runner_trial.try_runners(controller_policy={"runner_argv": self.role("controller")},
                                         check_validation={}, allow_execution=True)
        self.assertEqual(([record["runner"] for record in mixed["runners"]], mixed["not_tried"], mixed["status"]),
                         (["controller"], ["author", "check_validation"], "passed"))
        self.assertFalse(mark.exists(), "the built-in codex command was run")

    def test_a_codex_command_with_other_flags_leaves_no_trust_entry_in_the_owners_codex_config(self):
        # `codex exec --cd DIR` records DIR as trusted in $CODEX_HOME/config.toml (codex_trust). Before, every
        # trial left its temporary folder there for good: one entry for each job start, resume and command.
        home, tools = self.base / "codex-home", self.base / "tools"
        home.mkdir()
        tools.mkdir()
        (home / "config.toml").write_text('model = "x"\n')
        codex = tools / "codex"
        codex.write_text(
            "#!" + sys.executable + "\nimport json, os, pathlib, sys\nsys.stdin.read()\n"
            "cwd = sys.argv[sys.argv.index('--cd') + 1]\n"
            "config = pathlib.Path(os.environ['CODEX_HOME']) / 'config.toml'\n"
            "config.write_text(config.read_text() + '\\n[projects.\"' + cwd + '\"]\\ntrust_level = \"trusted\"\\n')\n"
            "pathlib.Path(sys.argv[1]).write_text(config.read_text())\n"
            "if '--answer' in sys.argv:\n"
            "    pathlib.Path(sys.argv[sys.argv.index('--answer') + 1]).write_text(json.dumps({'ok': True}))\n"
            "else:\n"
            "    pathlib.Path(cwd, " + repr(runner_trial.FILE) + ").write_text('ok')\n" + USAGE)
        os.chmod(codex, stat.S_IRWXU)
        author = [str(codex), str(self.base / "author-saw"), "exec", "--json", "-m", "some-model", "--cd", "{worktree}", "-"]
        role = [str(codex), str(self.base / "role-saw"), "exec", "--cd", "{worktree}", "--answer", "{result_path}"]
        with patch.dict(os.environ, {"CODEX_HOME": str(home)}):
            result = self.only(runner_argv=author, check_validation={"runner_argv": role})
        self.assertEqual([(record["runner"], record["ok"]) for record in result["runners"]],
                         [("author", True), ("check_validation", True)])
        for saw in ("author-saw", "role-saw"):  # each call did leave its folder trusted
            self.assertIn("/workspace\"]\ntrust_level", (self.base / saw).read_text())
        self.assertEqual((home / "config.toml").read_text(), 'model = "x"\n')  # and none is left

    def test_a_trial_that_cannot_be_made_is_a_failed_record_and_no_error(self):
        # Before: a temporary directory that could not be made (a full quota) raised out of the trial.
        with patch.object(tempfile, "mkdtemp", side_effect=OSError(122, "Disk quota exceeded")), \
                patch("subprocess.Popen", side_effect=AssertionError("a process was started")):
            result = self.only(runner_argv=self.author(), check_validation={"runner_argv": self.role("v")})
        self.assertEqual(result["status"], "failed")
        self.assertEqual([(record["runner"], record["ok"], record["reason"], record["errors"]) for record in result["runners"]],
                         [(name, False, "trial_error", ["OSError: [Errno 122] Disk quota exceeded"])
                          for name in ("author", "check_validation")])
        self.assertEqual(runner_trial.said(result["runners"][0]),
                         "The author's runner did not pass its trial call: the trial could not be made.")
        # One runner's workspace that cannot be made is that runner's record; the next is still tried.
        real = Path.mkdir

        def mkdir(path, *arguments, **options):
            if path.name == "author" and path.parent.name.startswith(runner_trial.PREFIX):
                raise OSError(28, "No space left on device")
            return real(path, *arguments, **options)

        with patch.object(Path, "mkdir", mkdir):
            result = self.only(runner_argv=self.author(), check_validation={"runner_argv": self.role("v")})
        self.assertEqual([(record["runner"], record["ok"], record["reason"]) for record in result["runners"]],
                         [("author", False, "trial_error"), ("check_validation", True, None)])

    def test_a_workers_own_stop_passes_through_a_jobs_trial_and_is_no_runners_record(self):
        # A worker whose watchdog gave up raises RuntimeError("Owned resource tracking failed") into the
        # thread that runs the trial. Before: it became the author's record and the next runner was called.
        stops = []

        def stopped(*arguments, **options):
            stops.append("author")
            raise RuntimeError("Owned resource tracking failed: [Errno 122] Disk quota exceeded")

        config = runner_trial.settings(self.author(), "fixed", None, {"runner_argv": self.role("v")})
        with patch.object(tempfile, "tempdir", str(self.base)), patch.object(execution, "_run_author", side_effect=stopped):
            with self.assertRaisesRegex(RuntimeError, "Owned resource tracking failed"):
                runner_trial.trial(config, guard=lambda: None)  # a job's trial
            self.assertEqual(stops, ["author"])
            self.assertFalse((self.base / "v.json").exists())  # the next runner was not called
            self.assertEqual(list(self.base.glob(runner_trial.PREFIX + "*")), [])  # and nothing is left behind
            # Without a job there is no worker to stop: whatever is raised is that runner's record.
            result = runner_trial.trial(config)
        self.assertEqual([(record["runner"], record["ok"], record["reason"]) for record in result["runners"]],
                         [("author", False, "trial_error"), ("check_validation", True, None)])
        # In a job too, a runner that cannot be started is a record, and so is a repository git cannot make.
        missing = {**config, "runner_argv": [str(self.base / "no-such-runner")]}
        self.assertEqual([record["reason"] for record in runner_trial.trial(missing, guard=lambda: None)["runners"]],
                         ["not_started", None])
        from nanolize import rewrite
        with patch.object(rewrite, "init_authoring_repository", side_effect=RuntimeError("Git operation failed: full")):
            unmade = runner_trial.trial(config, guard=lambda: None)["runners"]
        self.assertEqual([(record["reason"], record["errors"]) for record in unmade],
                         [("trial_error", ["RuntimeError: Git operation failed: full"]), (None, [])])

    def test_a_job_whose_runners_are_all_the_built_in_command_says_and_starts_nothing(self):
        mark = self.codex_on_path()
        config = {**runner_trial.settings(check_validation={}), "runner_trial": True, "job_dir": str(self.base / "job")}
        with patch("subprocess.Popen", side_effect=AssertionError("a process was started")), \
                patch.object(execution, "_event", side_effect=AssertionError("an event was written")):
            runner_trial.at_job_start(config)
        self.assertFalse((self.base / "job").exists())  # no record either
        self.assertFalse(mark.exists())

    def test_what_a_job_does_not_use_is_neither_tried_nor_listed(self):
        # A fixed job has no controller; without a command of their own the test designers
        # do not run under a job runner that is not codex (execution._leaf_runner).
        config = runner_trial.settings(self.author(), "fixed", None, {})
        self.assertEqual(runner_trial._roles(config), {"author": True})
        # A job has no task agents: the trial knows no runner of theirs, and no setting names one.
        self.assertEqual(list(runner_trial.LABELS), ["author", "controller", "check_validation"])
        self.assertNotIn("task_effort", config)
        for takes in (runner_trial.settings, runner_trial.try_runners):
            with self.assertRaisesRegex(TypeError, "task_effort"):
                takes(self.author(), "fixed", task_effort={"runner_argv": self.role("t")})
        self.assertFalse((self.base / "t.json").exists())

    def test_settings_a_review_would_refuse_are_refused_before_any_call(self):
        with patch("subprocess.Popen", side_effect=AssertionError("a process was started")):
            with self.assertRaisesRegex(ValueError, "needs controller_policy.runner_argv when the job's runner is not codex"):
                runner_trial.try_runners(self.author(), allow_execution=True)
            with self.assertRaisesRegex(ValueError, "Unknown controller_policy settings: rounds"):
                runner_trial.try_runners(controller_policy={"rounds": 3}, allow_execution=True)
            with self.assertRaisesRegex(ValueError, "runner_argv must be a fixed nonempty argv list"):
                runner_trial.try_runners("codex", allow_execution=True)
            with self.assertRaisesRegex(ValueError, "timeout must be a number of seconds from 1 to 3600"):
                self.only(runner_argv=self.author(), timeout=0)
            with self.assertRaises(PermissionError):  # it launches the owner's runners
                runner_trial.try_runners(self.author(), strategy="fixed")
        self.assertFalse((self.base / "author.json").exists())

    def test_the_trial_prompts_are_fixed_short_and_name_no_file_of_a_project(self):
        for prompt in (runner_trial.author_prompt(), runner_trial.controller_prompt(), runner_trial.role_prompt()):
            self.assertLess(len(prompt), 700)
            self.assertNotIn("/", prompt)  # no path
            self.assertNotIn(".py", prompt)
        self.assertEqual(runner_trial.author_prompt(), runner_trial.author_prompt())


class AdapterTests(unittest.TestCase):
    """The command, the MCP tool and the defaults of the job's own trial."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)

    def run_cli(self, *arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli.main(["runner-trial", *map(str, arguments)])
        return code, output.getvalue()

    def runner(self, program):
        path = self.base / "runner.json"
        path.write_text(json.dumps([sys.executable, "-c", program, str(self.base / "author.json")]))
        return path

    def test_the_command_exits_zero_only_when_every_tried_runner_passed(self):
        alone = ("--strategy", "fixed", "--check-validation", "off", "--allow-execution")
        code, out = self.run_cli("--runner", self.runner(AUTHOR), *alone, "--json")
        result = json.loads(out)
        self.assertEqual((code, result["status"], [record["ok"] for record in result["runners"]]), (0, "passed", [True]))
        code, out = self.run_cli("--runner", self.runner("import sys\nprint('error: no credentials')\nsys.exit(1)\n"),
                                 *alone, "--json")
        result = json.loads(out)
        self.assertEqual((code, result["status"], result["runners"][0]["errors"]), (1, "failed", ["error: no credentials"]))
        # Without --json: one sentence for each runner, a failing runner's last lines under its own.
        code, out = self.run_cli("--runner", self.runner("import sys\nprint('error: no credentials')\nsys.exit(1)\n"), *alone)
        self.assertEqual((code, out), (1, "The author's runner did not pass its trial call: its session ended with "
                                          "exit status 1.\n    error: no credentials\n"))
        # A controller job's settings, one file each, as review reads them.
        policy = self.base / "controller.json"
        policy.write_text(json.dumps({"runner_argv": [sys.executable, "-c", ROLE, "{result_path}", "{schema_path}",
                                                      str(self.base / "controller.json.seen")]}))
        code, out = self.run_cli("--runner", self.runner(AUTHOR), "--controller-policy", policy,
                                 "--check-validation", "off", "--allow-execution")
        self.assertEqual(code, 0, out)
        first, second = out.splitlines()
        self.assertRegex(first, r"^The author's runner passed its trial call \(\d+ s\)\.$")
        self.assertRegex(second, r"^The controller's runner passed its trial call \(\d+ s\)\.$")

    def test_the_command_needs_the_owners_authorization_and_refuses_bad_settings_with_exit_two(self):
        unread = self.base / "missing.json"
        code, out = self.run_cli("--runner", unread, "--json")  # refused before any settings file is read
        self.assertEqual((code, json.loads(out)["error"]), (2, "PermissionError"))
        code, out = self.run_cli("--runner", self.runner(AUTHOR), "--allow-execution", "--json")
        self.assertEqual(code, 2)
        self.assertIn("controller_policy.runner_argv", json.loads(out)["message"])
        self.assertFalse((self.base / "author.json").exists())  # no runner was called
        # The command has no option for a task assessment: the parser refuses one.
        for option in (["--no-task-effort"], ["--task-effort", unread]):
            errors = io.StringIO()
            with self.subTest(option=option[0]), redirect_stderr(errors), self.assertRaises(SystemExit) as refused:
                self.run_cli("--runner", self.runner(AUTHOR), "--strategy", "fixed", *option, "--allow-execution")
            self.assertEqual(refused.exception.code, 2)
            self.assertIn("unrecognized arguments: " + option[0], errors.getvalue())
        self.assertFalse((self.base / "author.json").exists())

    def test_the_mcp_tool_takes_the_review_tools_settings_and_asks_for_the_default_validation_policy(self):
        with patch("nanolize.runner_trial.try_runners", return_value={"status": "passed"}) as operation:
            self.assertEqual(mcp_server.try_runners(["agent"], strategy="fixed", timeout=20, allow_execution=True),
                             {"status": "passed"})
        self.assertEqual(operation.call_args.args, (["agent"],))
        self.assertEqual(operation.call_args.kwargs, {
            "strategy": "fixed", "controller_policy": None, "check_validation": {},
            "timeout": 20, "allow_execution": True})
        self.assertNotIn("task_effort", inspect.signature(mcp_server.try_runners).parameters)
        self.assertIs(inspect.signature(mcp_server.try_runners).parameters["allow_execution"].default, False)
        from mcp.server.mcpserver.exceptions import ToolError
        with self.assertRaisesRegex(ToolError, "PermissionError"):
            mcp_server.try_runners(["agent"], strategy="fixed")

    def test_the_review_command_and_tool_ask_for_the_jobs_trial_and_the_library_does_not(self):
        # The library's default is off, so no caller, test or recording of today changes.
        for function in (execution.ExecutionController, execution_server.start_execution_review):
            self.assertIs(inspect.signature(function).parameters["runner_trial"].default, False)
        self.assertIs(inspect.signature(mcp_server.start_execution_review).parameters["runner_trial"].default, True)
        with patch("nanolize.execution_server.start_execution_review", return_value={"status": "ready"}) as start:
            for flags, expected in (([], True), (["--no-runner-trial"], False)):
                with redirect_stdout(io.StringIO()):
                    cli.main(["review", "candidate", "--capabilities", "caps.json", "--state-root", "state",
                              "--allow-execution", *flags, "--json"])
                self.assertIs(start.call_args.kwargs["runner_trial"], expected)
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True)
            self.assertIs(start.call_args.kwargs["runner_trial"], True)
            mcp_server.start_execution_review("candidate", "caps.json", "state", allow_execution=True, runner_trial=False)
            self.assertIs(start.call_args.kwargs["runner_trial"], False)


BROKEN = ("import sys\nsys.stdin.read()\n"
          "print('error: API Error: 403 forbidden for /home/someone/settings.json')\nsys.exit(1)\n")


class JobTests(unittest.TestCase):
    """The trial as a job's first step: its events, its pause and its resume."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    wait = fixture.ExecutionTests.wait

    def working_runner(self, trial_seconds=0):
        """The fixture's author, which also answers the trial (after ``trial_seconds``) and reports usage; it
        says where the trial ran and in which process."""
        self.runner.write_text(
            "from pathlib import Path\nimport json, os, sys, time\n"
            "root, control = Path(sys.argv[1]), Path(sys.argv[2]); prompt = sys.stdin.read()\n" + USAGE
            + "if " + repr(runner_trial.FILE) + " in prompt:\n"
            "    Path(" + repr(str(self.base / "trial-pid")) + ").write_text(str(os.getpid()))\n"
            "    Path(" + repr(str(self.base / "trial-ran-in")) + ").write_text(str(root))\n"
            "    time.sleep(" + repr(trial_seconds) + ")\n"
            "    (root / " + repr(runner_trial.FILE) + ").write_text('ok'); sys.exit(0)\n"
            "(control / 'runner-entered').write_text('entered')\n"
            "(root / 'core.py').write_text(" + repr(fixture.GOOD) + ")\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")

    def events(self, job):
        return [(event["phase"], event["message"]) for event in json.loads(self.private(job, "public.json").read_text())["events"]]

    def test_a_job_without_the_setting_has_no_trace_of_it(self):
        self.write_runner()  # the fixture's author knows nothing of a trial: it would fail one
        plain, explicit = self.controller(), self.controller(runner_trial=False)
        self.assertEqual(plain._profile, explicit._profile)
        self.assertNotIn("runner_trial", plain._config)
        self.assertNotEqual(self.controller(runner_trial=True)._profile, plain._profile)  # the setting is the owner's
        with self.assertRaisesRegex(ValueError, "runner_trial must be true or false"):
            self.controller(runner_trial="yes")
        job, config = self.direct_job(plain)
        self.assertNotIn("runner_trial", config)
        with patch.object(runner_trial, "trial", side_effect=AssertionError("a trial was made")), \
                patch.object(runner_trial, "at_job_start", side_effect=AssertionError("a trial was asked for")):
            execution._pipeline(config)
        result = plain.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertFalse(self.private(job, runner_trial.RECORD).exists())
        self.assertFalse(any("trial" in message for _, message in self.events(job)))

    def test_the_trial_is_the_jobs_first_step_and_each_result_is_an_event(self):
        self.working_runner()
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        self.assertIs(config["runner_trial"], True)
        order = []

        def settle(*arguments, **options):
            order.append(self.events(job))
            raise RuntimeError("stop after the first step")

        from nanolize import check_executor
        with patch.object(check_executor, "resolved", side_effect=settle), \
                self.assertRaisesRegex(RuntimeError, "stop after the first step"):
            execution._pipeline(config)
        # Before where the checks run was settled, the first thing a job does, the trial had passed.
        self.assertEqual(order[0][1:], [
            ("preparing", "Trying the job's runners with one small call each before anything is prepared: "
                          "the author's runner."),
            ("preparing", order[0][2][1])])
        self.assertRegex(order[0][2][1], r"^The author's runner passed its trial call \(\d+ s\)\.$")
        record = json.loads(self.private(job, runner_trial.RECORD).read_text())
        self.assertEqual((record["status"], record["runners"][0]["runner"], record["not_tried"]), ("passed", "author", []))
        # In a temporary workspace that was never the job's authoring workspace, which does not exist yet.
        ran_in = Path((self.base / "trial-ran-in").read_text())
        self.assertFalse(ran_in.exists())
        self.assertFalse(ran_in.is_relative_to(self.state))
        self.assertFalse(self.private(job, "authoring").exists())
        self.assertFalse(self.private(job, "worktree").exists())
        self.assertEqual(execution.author_usage(self.private(job, ".")), [])  # the trial is no author call of the job
        # A later launch of the job makes no further trial: every runner passed.
        self.runner.write_text(BROKEN)
        with patch.object(runner_trial, "trial", side_effect=AssertionError("a second trial was made")):
            runner_trial.at_job_start(config)

    def test_a_controller_jobs_runners_are_each_tried_and_one_that_fails_stops_the_job(self):
        self.working_runner()
        silent = [sys.executable, "-c", "import json, sys\nsys.stdin.read()\n" + USAGE, "{result_path}"]
        controller = self.controller(runner_trial=True, strategy="controller", controller_policy={"runner_argv": silent})
        job, config = self.direct_job(controller)
        with self.assertRaises(execution.RunnerTrialFailed) as stopped:
            execution._pipeline(config)
        self.assertEqual(str(stopped.exception), "The controller's runner did not pass its trial call: it ended "
                                                 "without the answer the prompt asked for.")
        self.assertEqual(stopped.exception.reasons, ("no_answer",))  # why each failing runner did not pass
        messages = [message for _, message in self.events(job)]
        self.assertEqual(messages[1], "Trying the job's runners with one small call each before anything is prepared: "
                                      "the author's runner, the controller's runner.")
        self.assertRegex(messages[2], r"^The author's runner passed its trial call")
        self.assertEqual(messages[3], str(stopped.exception))
        record = json.loads(self.private(job, runner_trial.RECORD).read_text())
        self.assertEqual([(item["runner"], item["ok"], item["reason"]) for item in record["runners"]],
                         [("author", True, None), ("controller", False, "no_answer")])
        self.assertFalse(runner_trial.passed(self.private(job, ".")))
        self.assertFalse(self.private(job, "worktree").exists())  # nothing was prepared

    def test_a_job_that_never_calls_its_test_designers_runner_does_not_try_it(self):
        # Tests are designed only for a manifest with a knowledge library
        # (execution._freeze_designed_tests). Before: the runner was tried, and could
        # pause the job, although the job would never have called it.
        self.working_runner()
        calls = self.base / "role-calls"
        role = [sys.executable, "-c", "import json, pathlib, sys\nsys.stdin.read()\n"
                "open(" + repr(str(calls)) + ", 'a').write('called\\n')\n"
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'ok': True}))\n" + USAGE, "{result_path}"]
        controller = self.controller(runner_trial=True, check_validation={"runner_argv": role})
        job, config = self.direct_job(controller)
        self.assertNotIsInstance(config["manifest"].get("knowledge"), dict)
        self.assertEqual(runner_trial.planned(config), ["author"])
        execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertFalse(calls.exists())  # neither the trial nor the job called it
        # With a library the job designs tests with it, so its trial tries it.
        library = {**config, "manifest": {**config["manifest"], "knowledge": {"contracts": []}}}
        self.assertEqual(runner_trial.planned(library), ["author", "check_validation"])
        # Unless its owner turned the test design off: nothing else calls that runner. (Before, a
        # switch for writing test facts kept it in the trial.)
        off = {**library, "check_validation": {**library["check_validation"], "design": False}}
        self.assertEqual(runner_trial.planned(off), ["author"])
        # Settings without a manifest (the command, the tool): the runner the owner named is tried.
        self.assertEqual(runner_trial.planned(runner_trial.settings(
            config["runner_argv"], "fixed", None, {"runner_argv": role})), ["author", "check_validation"])

    def test_an_error_of_the_trials_own_bookkeeping_stops_the_job_as_a_failed_trial_does(self):
        # Before: it reached the worker as an ordinary error, and the job ended failed and
        # unresumable although nothing had been done.
        self.working_runner()
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        with patch.object(tempfile, "mkdtemp", side_effect=OSError(122, "Disk quota exceeded")), \
                self.assertRaises(execution.RunnerTrialFailed) as stopped:
            runner_trial.at_job_start(config)
        self.assertEqual(str(stopped.exception),
                         "The author's runner did not pass its trial call: the trial could not be made.")
        record = json.loads(self.private(job, runner_trial.RECORD).read_text())
        self.assertEqual((record["runners"][0]["reason"], record["runners"][0]["errors"]),
                         ("trial_error", ["OSError: [Errno 122] Disk quota exceeded"]))
        # A record that cannot be saved: the job waits instead of failing, and no runner is called for
        # a trial that could not be kept (the record is first written before the first call).
        real = execution._save

        def save(path, value):
            if Path(path).name == runner_trial.RECORD:
                raise OSError(28, "No space left on device")
            return real(path, value)

        with patch.object(execution, "_save", side_effect=save), \
                self.assertRaises(execution.RunnerTrialFailed) as stopped:
            runner_trial.at_job_start(config)
        self.assertEqual(str(stopped.exception), "The trial of the job's runners could not be made (OSError).")
        self.assertEqual(stopped.exception.reasons, ("trial_error",))
        self.assertFalse((self.base / "trial-ran-in").exists())
        self.assertFalse(any("passed its trial call" in message for _, message in self.events(job)))

    def test_job_tools_by_hand_are_refused_on_a_job_paused_at_its_trial_which_stays_resumable(self):
        # Before: job-step ran the freeze by hand on such a fixed job and left it failed and unresumable.
        from nanolize import job_debug
        self.runner.write_text(BROKEN)
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        directory = self.private(job, ".")
        execution._update_public(directory, lambda record: execution._paused(  # as its worker leaves it
            record, "The author's runner did not pass its trial call.", waits_for="runner_trial_failed"))
        before = self.private(job, "public.json").read_bytes()
        for by_hand in (lambda: job_debug.step(directory, 1, allow_execution=True),
                        lambda: job_debug.call(directory, "create_workspace", allow_execution=True)):
            with self.assertRaisesRegex(ValueError, r"its first step.*resume it \(nanolize job-resume\)"):
                by_hand()
        self.assertEqual(self.private(job, "public.json").read_bytes(), before)  # a refusal writes nothing
        self.assertFalse(self.private(job, "worktree").exists())
        waiting = controller.status(job["job_id"])
        self.assertEqual((waiting["status"], waiting["pause"]["reason"], waiting["actions"]),
                         ("paused", "runner_trial_failed", ["cancel", "resume"]))
        with patch.object(controller, "_launch"):
            self.assertEqual(controller.resume(job["job_id"])["status"], "queued")

    def test_the_resume_of_a_job_paused_at_its_trial_says_what_is_true(self):
        # Before: "Validated checkpoint accepted; resuming only unfinished stages." for a job without a checkpoint.
        self.runner.write_text(BROKEN)
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        waiting = lambda record: execution._paused(record, "The author's runner did not pass its trial call.",
                                                   waits_for="runner_trial_failed")
        execution._update_public(self.private(job, "."), waiting)
        with patch.object(controller, "_launch"):
            controller.resume(job["job_id"])
        self.assertEqual(self.events(job)[-1], ("queued", "Resuming the job at its first step: the trial of its "
                                                          "runners is made again before anything is prepared."))
        execution._update_public(self.private(job, "."), waiting)
        with patch.object(controller, "_launch"):
            controller.resume(job["job_id"], extra_seconds=60)  # more run time for a job that has no checkpoint
        self.assertEqual(self.events(job)[-2:], [
            ("budget_extended", "The owner added to the job's budget; it continues at its first step."),
            ("queued", "Resuming the job at its first step: the trial of its runners is made again before "
                       "anything is prepared.")])
        self.assertFalse(any("checkpoint" in message for _, message in self.events(job)))

    def test_a_cancelled_job_is_cancelled_and_not_a_failed_trial(self):
        self.working_runner()
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        execution._save(self.private(job, "cancel.json"), {"requested_at": "now"})
        self.addCleanup(execution._UNWINDING.clear)  # a stop raised in this thread marks the process as unwinding
        with self.assertRaises(execution.JobCancelled):
            runner_trial.at_job_start(config)
        self.assertFalse(self.private(job, runner_trial.RECORD).exists())

    def test_a_job_whose_trial_fails_is_paused_and_goes_on_once_the_runner_is_repaired(self):
        self.runner.write_text(BROKEN)
        controller = self.controller(runner_trial=True)
        job = controller.submit(self.selection(controller), "trial")  # a real worker
        paused = self.wait(controller, job, timeout=240)
        self.assertEqual((paused["status"], paused["pause"]["reason"], paused["resume_available"], paused["actions"]),
                         ("paused", "runner_trial_failed", True, ["cancel", "resume"]), self.explain(paused))
        self.assertNotIn("error", paused)  # a pause is no failure
        # The pause's event says which runner failed and how, in nanolize's words, and what to do.
        message = paused["events"][-1]["message"]
        self.assertTrue(message.startswith("The author's runner did not pass its trial call: its session ended with "
                                           "exit status 1. Nothing was prepared and nothing else was run."), message)
        for expected in (runner_trial.RECORD, "nanolize job-resume", "the trial is made again"):
            self.assertIn(expected, message)
        # What the runner printed is the provider's text: it is in the job's private record alone.
        for said in ("API Error", "forbidden", "someone"):  # its words; a time or an id may hold any digits
            self.assertNotIn(said, json.dumps(paused))
        record = json.loads(self.private(job, runner_trial.RECORD).read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["runners"][0]["errors"], ["error: API Error: 403 forbidden for /home/someone/settings.json"])
        self.assertEqual(json.loads(self.private(job, "failure.json").read_text())["type"], "RunnerTrialFailed")
        # Nothing was done before the trial, so nothing is lost.
        for name in ("worktree", "authoring", "checkpoint.json", "plan.json", execution.AUTHOR_USAGE):
            self.assertFalse(self.private(job, name).exists(), name)
        # A resume before the repair makes the trial again and pauses again.
        controller.resume(job["job_id"])
        again = self.wait(controller, job, timeout=240)
        self.assertEqual((again["status"], again["pause"]["reason"]), ("paused", "runner_trial_failed"), self.explain(again))
        # Whoever launched the job repairs the runner; the job's frozen command stays. The resumed
        # job tries again, passes and runs to its end.
        self.working_runner()
        frozen = json.loads(self.private(job, "config.json").read_text())["runner_argv"]
        controller.resume(job["job_id"])
        done = self.wait(controller, job, timeout=240)
        self.assertEqual(done["status"], "completed_with_gaps", self.explain(done))
        self.assertEqual(json.loads(self.private(job, "config.json").read_text())["runner_argv"], frozen)
        self.assertEqual(json.loads(self.private(job, runner_trial.RECORD).read_text())["status"], "passed")
        self.assertTrue(any(message.startswith("The author's runner passed its trial call")
                            for _, message in self.events(job)))
        self.assertEqual(self.private(job, "worktree/core.py").read_text(), fixture.GOOD)
        self.assertNotIn("waits_for", done)


class KilledWorkerTests(unittest.TestCase):
    """A worker killed in the middle of a trial: what it leaves, and who cleans it up."""
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job
    wait = fixture.ExecutionTests.wait
    working_runner = JobTests.working_runner

    def alive(self, pid):
        try:  # a process that ended and waits to be reaped is not running
            return Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def test_the_job_stays_resumable_and_a_resume_ends_the_runner_and_removes_the_workspace(self):
        # Before: the job ended failed and unresumable, and the runner and its temporary workspace stayed.
        self.working_runner(trial_seconds=120)
        controller = self.controller(runner_trial=True)
        job = controller.submit(self.selection(controller), "killed")
        deadline = time.monotonic() + 120
        while not (self.base / "trial-ran-in").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pid, workspace = int((self.base / "trial-pid").read_text()), Path((self.base / "trial-ran-in").read_text())
        left = workspace.parent.parent  # the trial's temporary directory
        self.addCleanup(lambda: self.alive(pid) and os.kill(pid, signal.SIGKILL))
        self.assertTrue(left.name.startswith(runner_trial.PREFIX))
        os.kill(controller._workers[job["job_id"]].pid, signal.SIGKILL)
        stopped = self.wait(controller, job, timeout=240)
        self.assertEqual((stopped["status"], stopped["pause"]["reason"], stopped["resume_available"], stopped["actions"]),
                         ("paused", "runner_trial_failed", True, ["cancel", "resume"]), self.explain(stopped))
        self.assertIn("worker stopped during the trial of its runners", stopped["events"][-1]["message"])
        self.assertTrue(self.alive(pid))  # nothing could end it: its worker is gone
        self.assertTrue(left.is_dir())
        # The resume ends what the trial left running, the new trial removes what it left, and the job goes on.
        self.working_runner()
        controller.resume(job["job_id"])
        done = self.wait(controller, job, timeout=240)
        self.assertEqual(done["status"], "completed_with_gaps", self.explain(done))
        self.assertFalse(self.alive(pid))
        self.assertFalse(left.exists())
        self.assertEqual(json.loads(self.private(job, runner_trial.RECORD).read_text())["status"], "passed")

    def test_a_cleanup_or_the_next_trial_removes_only_a_directory_a_trial_made(self):
        self.working_runner()
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        directory = self.private(job, ".")

        def interrupted(path):
            """The record a trial keeps while it runs, as a killed worker leaves it."""
            execution._save(directory / runner_trial.RECORD, {"schema_version": 1, "operation": "runner_trial",
                                                               "status": "running", "workspace": str(path)})
            execution._update_public(directory, lambda record: execution._paused(record, "stopped",
                                                                                 waits_for="runner_trial_failed"))

        left = self.base / (runner_trial.PREFIX + "abc123")
        (left / "author" / "workspace").mkdir(parents=True)
        interrupted(left)
        self.assertTrue(runner_trial.interrupted(directory))
        self.assertFalse(runner_trial.passed(directory))
        controller.cleanup(job["job_id"])  # the owner releases the job's resources
        self.assertFalse(left.exists())
        (left / "author" / "workspace").mkdir(parents=True)
        execution._event(directory, "queued", "resumed", status="queued", reopen=True)  # as a resume leaves it
        runner_trial.at_job_start(config)  # the next launch: before its own trial
        self.assertFalse(left.exists())
        self.assertFalse(runner_trial.interrupted(directory))
        self.assertTrue(runner_trial.passed(directory))
        # A record that names anything else is not followed: only a trial's own directory is removed.
        other = self.base / "project"
        other.mkdir()
        (other / "kept.txt").write_text("mine")
        linked = self.base / (runner_trial.PREFIX + "linked")
        linked.symlink_to(other)
        for path in (other, linked):
            interrupted(path)
            runner_trial.release(config)
            controller.cleanup(job["job_id"])
            self.assertEqual((other / "kept.txt").read_text(), "mine")

    def test_a_trial_keeps_a_record_of_its_directory_while_it_runs(self):
        seen = []
        real = execution._save

        def save(path, value):
            if Path(path).name == runner_trial.RECORD:
                seen.append((value["status"], value.get("workspace"), Path(value.get("workspace") or "/nowhere").is_dir()))
            return real(path, value)

        self.working_runner()
        controller = self.controller(runner_trial=True)
        job, config = self.direct_job(controller)
        with patch.object(execution, "_save", side_effect=save):
            runner_trial.at_job_start(config)
        ran_in = Path((self.base / "trial-ran-in").read_text())
        self.assertEqual(seen, [("running", str(ran_in.parent.parent), True), ("passed", None, False)])
        self.assertNotIn("workspace", json.loads(self.private(job, runner_trial.RECORD).read_text()))


class WaitingWorkerTests(unittest.TestCase):
    synthetic_worker = __import__("test_execution_control").ExecutionControlTests.synthetic_worker

    def test_the_worker_leaves_a_job_whose_trial_failed_paused_without_a_checkpoint(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        directory = self.synthetic_worker()
        stopped = execution.RunnerTrialFailed("The controller's runner did not pass its trial call: it reported no usage.")
        with patch.object(execution, "_pipeline", side_effect=stopped), patch.object(execution, "WATCHDOG_TICK", 3600), \
                patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
            self.assertEqual(execution._worker(directory / "config.json"), 1)
        record = json.loads((directory / "public.json").read_text())
        self.assertEqual((record["status"], record["phase"], record["waits_for"], record["resume_available"]),
                         ("paused", "paused", "runner_trial_failed", True))
        self.assertEqual(record["events"][-1]["message"],
                         "The controller's runner did not pass its trial call: it reported no usage. Nothing was "
                         "prepared and nothing else was run. What each failing runner printed last is in the job's "
                         "private " + runner_trial.RECORD + ". Repair the runner or its settings, then resume the job "
                         "(nanolize job-resume): the trial is made again and the job goes on once every runner passes.")
        self.assertNotIn("error", record)
        self.assertEqual(execution._pause(directory)["reason"], "runner_trial_failed")
        self.assertIn("runner_trial_failed", execution.WAITS)

    def test_a_runner_that_only_reports_no_usage_is_told_the_way_to_run_as_before(self):
        # Such a runner ran jobs before (its usage was recorded as unavailable). Before: the pause said
        # "repair the runner" and named no way on for an owner who accepts uncounted usage.
        way = ("A runner that only reports no usage can run a job as before, with its usage uncounted: cancel this "
               "job and start one without the trial (nanolize review --no-runner-trial, or runner_trial=false).")
        for reasons, named in ((["no_usage"], True), (["session_failed", "no_usage"], True), (["session_failed"], False)):
            with self.subTest(reasons=reasons):
                temporary = tempfile.TemporaryDirectory()
                self.addCleanup(temporary.cleanup)
                self.base = Path(temporary.name)
                directory = self.synthetic_worker()
                stopped = execution.RunnerTrialFailed("The author's runner did not pass its trial call.", reasons)
                with patch.object(execution, "_pipeline", side_effect=stopped), \
                        patch.object(execution, "WATCHDOG_TICK", 3600), \
                        patch.object(execution, "terminate_owned_processes", return_value={"stopped": True}):
                    self.assertEqual(execution._worker(directory / "config.json"), 1)
                message = json.loads((directory / "public.json").read_text())["events"][-1]["message"]
                self.assertEqual(message.endswith(" " + way), named, message)
                self.assertIn("then resume the job (nanolize job-resume)", message)


if __name__ == "__main__":
    unittest.main()
