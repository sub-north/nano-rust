# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author call reported it used is kept with the job, and the owner can bound the total."""
import json
import tempfile
import unittest
from pathlib import Path

import test_execution as fixture
from nanolize import execution

CODEX = ('{"type":"thread.started","thread_id":"t"}\n'
         '{"type":"item.completed","item":{"type":"agent_message","text":"working"}}\n'
         '{"type":"turn.completed","usage":{"input_tokens":1200,"cached_input_tokens":1000,"output_tokens":300}}\n')
CLAUDE = ('{"type":"assistant","message":{"usage":{"input_tokens":5,"output_tokens":7}}}\n'
          '{"type":"result","usage":{"input_tokens":40,"cache_read_input_tokens":900,"cache_creation_input_tokens":60,'
          '"output_tokens":100}}\n')


class UsageTests(unittest.TestCase):
    def test_usage_is_read_from_the_events_that_end_a_call_and_only_after_the_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "runner.log"
            log.write_text("plain text before\n" + CODEX)
            self.assertEqual(execution._runner_usage(log, 0), {
                "status": "reported", "tokens": 1500, "input_tokens": 1200, "cached_input_tokens": 1000, "output_tokens": 300})
            offset = log.stat().st_size
            self.assertIsNone(execution._runner_usage(log, offset))  # nothing written since: no report
            with log.open("a") as stream:
                stream.write(CLAUDE + '{"type":"turn.completed","usage":{"input_tokens":"many","output_tokens":-1}}\nnot json {\n')
            # A message's own usage is part of the call's result: only the result event counts, and odd values count nothing.
            self.assertEqual(execution._runner_usage(log, offset), {
                "status": "reported", "tokens": 1100, "input_tokens": 40, "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 60, "output_tokens": 100})
            self.assertIsNone(execution._runner_usage(Path(directory) / "missing.log", 0))


class JobUsageTests(unittest.TestCase):
    setUp = fixture.ExecutionTests.setUp
    git = fixture.ExecutionTests.git
    write_runner = fixture.ExecutionTests.write_runner
    controller = fixture.ExecutionTests.controller
    selection = fixture.ExecutionTests.selection
    private = fixture.ExecutionTests.private
    explain = fixture.ExecutionTests.explain
    direct_job = fixture.ExecutionTests.direct_job

    def reporting_runner(self, first=fixture.GOOD):
        """An author that reports 1,500 tokens for each call the way codex exec --json does."""
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            f"(root / 'core.py').write_text({first!r} if n == 1 else {fixture.GOOD!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n"
            f"sys.stdout.write({CODEX!r})\n")

    def finish(self, **options):
        controller = self.controller(**options)
        job, config = self.direct_job(controller)
        execution._pipeline(config)
        return job, controller.status(job["job_id"])

    def test_each_author_call_leaves_what_it_used_with_the_job(self):
        self.reporting_runner(first=fixture.BAD)
        job, result = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        used = execution.author_usage(self.private(job, "."))
        self.assertEqual([(item["workspace"], item["status"], item["tokens"]) for item in used],
                         [("job", "reported", 1500), ("job", "reported", 1500)])
        runner = json.loads(self.private(job, "attempts/2/runner.json").read_text())
        self.assertEqual((runner["usage"]["status"], runner["usage"]["tokens"]), ("reported", 1500))
        self.assertNotIn("max_total_tokens", json.loads(self.private(job, "config.json").read_text()))

    def test_a_runner_that_reports_nothing_is_recorded_as_such(self):
        self.write_runner()
        job, result = self.finish()
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual([(item["status"], item["tokens"]) for item in execution.author_usage(self.private(job, "."))],
                         [("unavailable", None)])
        self.assertEqual(json.loads(self.private(job, "attempts/1/runner.json").read_text())["usage"],
                         {"status": "unavailable", "tokens": None, "cost": None})

    def test_the_pages_are_given_what_the_authors_used_and_what_the_code_alone_is(self):
        # Changes 5.6 and 2.4: the run page's model and the delivery report's data carry the numbers
        # (before: usage was in a private file only, and the code-only size in code-quality.json only).
        from nanolize import report_site, run_dashboard
        self.reporting_runner(first=fixture.BAD)
        job, result = self.finish(max_total_tokens=1_000_000)
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        directory = self.private(job, ".")
        config = json.loads(self.private(job, "config.json").read_text())
        progress = run_dashboard._job_progress(directory, config)
        self.assertEqual(progress["counters"]["author_tokens"], 3000)  # two calls of 1,500
        self.assertEqual(progress["limits"]["max_total_tokens"], 1_000_000)
        quality = json.loads(self.private(job, "code-quality.json").read_text())
        delivered = quality["delivered"]
        code = delivered["total_tokens"] - delivered["composition"]["python_comment_tokens"] - delivered["composition"]["python_docstring_tokens"]
        self.assertEqual(progress["quality"], {"code_tokens": code,
                                               "code_retained_percent": quality["summary"]["undocumented_retained_percent"],
                                               "documented_percent": quality["summary"]["documented_percent"]["delivered"]})
        site = Path(json.loads(self.private(job, "report-site.json").read_text())["site_dir"])
        size = json.loads((site / "data.json").read_text())["summary"]["code_size"]
        self.assertEqual(size["code_only"]["after"], code)
        self.assertLess(size["code_only"]["after"], size["code_only"]["before"])
        self.assertEqual(set(size["documented_percent"]), {"original", "delivered"})
        # Without a measured record nothing is added, and nothing is said of authors that reported nothing.
        self.assertEqual(report_site._code_only(None), {})
        self.assertEqual(report_site._code_only({"status": "unavailable"}), {})
        self.assertIsNone(run_dashboard._quality(self.base))
        self.assertEqual(run_dashboard._usage(self.base), {})

    def test_a_usage_line_that_cannot_be_written_loses_the_number_and_the_job_says_so(self):
        # Before: the loss left no trace, so a token limit counted less than was used and nothing said why.
        from unittest.mock import patch
        self.reporting_runner()
        controller = self.controller()
        job, config = self.direct_job(controller)
        with patch.object(execution, "_record_usage", side_effect=OSError(28, "No space left on device")):
            execution._pipeline(config)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))  # the call itself is not lost
        self.assertEqual(execution.author_usage(self.private(job, ".")), [])
        self.assertIn("The usage of an author call could not be recorded (OSError); the job's token count leaves it out.",
                      [event["message"] for event in result["events"]])

    def spent(self):
        """A job whose first call regresses and reports 1,500 tokens under a limit of 1,000: no repair call is left."""
        self.reporting_runner(first=fixture.BAD)
        controller = self.controller(max_total_tokens=1000)
        job, config = self.direct_job(controller)
        with self.assertRaises(execution.TokenBudgetExceeded):
            execution._pipeline(config)
        return controller, job, config

    def test_the_owners_token_limit_ends_author_calls_and_the_job_waits_for_its_owner(self):
        # Before: the candidate that still failed was delivered, as at the attempt limit.
        controller, job, config = self.spent()
        self.assertEqual(len(execution.author_usage(self.private(job, "."))), 1)
        self.assertFalse(self.private(job, "result.json").exists())
        self.assertTrue(self.private(job, "attempts/1/verification.json").is_file())
        for value in (0, -1, 1.5, True, "many"):
            with self.assertRaisesRegex(ValueError, "max_total_tokens"):
                self.controller(max_total_tokens=value)
            with self.assertRaisesRegex(ValueError, "extra_tokens"):
                controller._extension(config, {"status": "paused"}, tokens=value)
        with self.assertRaisesRegex(ValueError, "no token limit"):
            controller._extension({**config, "max_total_tokens": None}, {"status": "paused"}, tokens=10)

    def test_added_tokens_let_the_job_repair_from_where_it_stopped(self):
        controller, job, config = self.spent()
        kept = self.private(job, "attempts/1/verification.json").read_bytes()
        more = controller._extension(config, {"status": "paused"}, tokens=5000)
        self.assertEqual((more["max_total_tokens"], more["max_total_tokens_owner"]), (6000, 1000))
        execution._save(self.private(job, "config.json"), more)
        execution._pipeline(more)
        result = controller.status(job["job_id"])
        self.assertEqual(result["status"], "completed_with_gaps", self.explain(result))
        self.assertEqual(len(execution.author_usage(self.private(job, "."))), 2)  # the first call is not paid for again
        self.assertEqual(self.private(job, "attempts/1/verification.json").read_bytes(), kept)
        # The job is still its owner's: the profile is of the limit the owner configured.
        loaded = execution.ExecutionController.from_saved(self.state, job["job_id"], allow_execution=True)
        self.assertEqual(loaded._profile, controller._profile)

    def test_a_job_out_of_tokens_delivers_what_it_has_once_its_owner_asks(self):
        controller, job, config = self.spent()
        asked = controller._extension(config, {"status": "paused"}, deliver=True)
        execution._save(self.private(job, "config.json"), asked)
        execution._pipeline(asked)
        result = controller.status(job["job_id"])
        self.assertEqual((result["status"], result["result"]["stop_reason"], result["result"]["attempts"]),
                         ("delivered_with_failures", "token_limit_reached", 1), self.explain(result))
        self.assertEqual(len(execution.author_usage(self.private(job, "."))), 1)


if __name__ == "__main__":
    unittest.main()
