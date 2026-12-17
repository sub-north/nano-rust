# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The candidate tools of controller jobs: run_agent
only writes drafts, save_candidate makes them a candidate, and restore_candidate,
merge_candidate_parts and select_candidate make and choose candidates by id. Each test drives a
frozen job tool by tool through job_tools.invoke, as the controller and job-call do."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
from nanolize import controller_memory, execution, job_debug, job_tools
from nanolize import rewrite_stages as stages
from nanolize.job_tools import JOURNAL, begin_session, freeze, invoke, ledger, read_state
from nanolize import prompts

GOOD = "def read(config, key, default):\n    return config.get(key, default)\n"
BAD = "def read(config, key, default):\n    return config.get(key) or default\n"  # loses falsy values
UTIL = "def double(value):\n    return 2 * value\n"
# What a reviewer of these tests leaves in the one file a reviewer writes, by the word of its instructions
# (WORKSPACE stands for the path of the session's workspace, which lies in the job's directory).
REVIEW = {"summary": "read() loses stored false values.",
          "findings": [{"capabilities": ["core"], "path": "core.py", "statement": "read() returns the default for a stored 0."}]}
REVIEWS = {"report": REVIEW,
           "strays": {"summary": "Checked WORKSPACE/core.py against /etc/hosts.", "findings": [
               {"capabilities": ["core", "extra", "ghost"], "path": "../original/core.py",
                "statement": "See WORKSPACE/core.py,\nline 2: the default wins."}]},
           "fenced": {"summary": "One defect.", "findings": [
               {"capabilities": ["core"], "path": "core.py", "statement": "Wrong:\n```python\nreturn config.get(key) or default\n```"}]},
           "broken": "{\"summary\": "}
# The author: the words of the controller's instructions are what it does (default: write good
# code). Every call records its prompt and the feedback it saw; "barrier" waits until two calls
# have started, so calls that pass it ran at the same time.
RUNNER = """from pathlib import Path
import json, shutil, sys, time
root, control = map(Path, sys.argv[1:3]); prompt = sys.stdin.read()
counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n)); (control / ('prompt-' + str(n))).write_text(prompt)
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
(control / ('seen-' + str(n) + '.json')).write_text(json.dumps(feedback))
actions = ((feedback.get('controller_request') or {}).get('instructions') or 'good').split()
barrier = Path(BARRIER)
if 'barrier' in actions:
    (barrier / (root.parent.name + '.start')).write_text(str(time.time()))
    deadline = time.monotonic() + 30
    while len(list(barrier.glob('*.start'))) < 2:
        if time.monotonic() > deadline: sys.exit('the calls did not overlap')
        time.sleep(0.02)
if 'limit' in actions:
    print(json.dumps({'type': 'error', 'message': 'You have hit your usage limit. Try again at 2:49 PM.'}))
    sys.exit(1)
if 'denied' in actions:
    print('Failed to authenticate. API Error: 403 {"error":{"type":"permission_error","message":"Request not allowed"}}')
    sys.exit(1)
if 'nothing' in actions: sys.exit(1)
for action, name, body in (('good', 'core.py', GOOD), ('bad', 'core.py', BAD), ('util', 'util.py', UTIL)):
    if action in actions: (root / name).write_text(body)
if 'tests' in actions: (root / 'tests').mkdir(exist_ok=True); (root / 'tests' / 'test_mine.py').write_text('assert 1\\n')
if 'clean' in actions: shutil.rmtree(root / 'tests', ignore_errors=True)
for action, report in REVIEWS.items():
    if action in actions:
        (control / 'review.json').write_text((report if isinstance(report, str) else json.dumps(report)).replace('WORKSPACE', str(root)))
if 'linked' in actions: (control / 'review.json').symlink_to(control / 'contract.json')
if 'tamper' in actions: (control / 'contract.json').write_text('{}')
if 'barrier' in actions: (barrier / (root.parent.name + '.end')).write_text(str(time.time()))
if 'fail' in actions: sys.exit(7)
"""


def read(path):
    return json.loads(Path(path).read_text())


class NextJob:
    """A frozen controller job whose author is RUNNER."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    assert_original_unchanged = tools.JobToolTests.assert_original_unchanged

    def start(self, **options):
        self.barrier = self.base / "barrier"
        self.barrier.mkdir()
        self.runner.write_text(RUNNER.replace("BARRIER", repr(str(self.barrier))).replace("GOOD", repr(GOOD))
                               .replace("BAD", repr(BAD)).replace("UTIL", repr(UTIL)).replace("REVIEWS", repr(REVIEWS)))
        policy = {"runner_argv": [sys.executable, "-c", "pass"], **options.pop("policy", {})}
        _, self.config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, **options))
        self.job_dir = Path(self.config["job_dir"])
        begin_session(self.job_dir, "test")
        for name in freeze.NEXT_ORDER:
            self.assertNotEqual(self.call(name)["outcome"], "blocked", name)

    def call(self, name, **params):
        return invoke(self.config, name, params)

    def job_state(self):
        return read_state(self.config)

    def sealed(self):
        return read(self.job_dir / "checkpoint.json")

    def progress(self):
        return read(self.job_dir / "rewrite-progress.json")

    def drafts(self, root=None):
        return stages.generated_files(root or self.job_dir / "authoring")

    def seen(self, n):
        """The feedback the job's n-th author call saw."""
        return read(self.job_dir / "authoring" / ".nanolize-rewrite" / ("seen-" + str(n) + ".json"))

    def head(self):
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.job_dir / "worktree", text=True).strip()

    def candidate(self, instructions="good", reason="An implementation"):
        """An author call and the save that makes its drafts the next candidate; returns the id."""
        self.assertIn(self.call("run_agent", instructions=instructions)["outcome"], {"completed", "failed"})
        saved = self.call("save_candidate", reason=reason)
        self.assertEqual(saved["outcome"], "done", saved)
        return saved["candidate_id"]

    def record(self, candidate_id):
        return next(item for item in ledger.candidates(self.job_state()) if item["id"] == candidate_id)


class AuthorCallTests(NextJob, unittest.TestCase):
    def test_an_author_call_only_writes_drafts_and_a_save_makes_them_the_candidate(self):
        self.start(max_attempts=3)
        base = self.head()
        called = self.call("run_agent")
        self.assertEqual((called["outcome"], called["role"], called["mode"]), ("completed", "implement", "initial"))
        self.assertEqual(((self.job_dir / "authoring" / "core.py").read_text(), self.head()), (GOOD, base))
        sealed = self.sealed()
        self.assertEqual((sealed["phase"], sealed["progress"]["author_attempts"]), ("frozen", 1))
        self.assertIsNone(ledger.candidate(self.job_state()))  # nothing was integrated
        saved = self.call("save_candidate", reason="The first implementation")
        self.assertEqual((saved["outcome"], saved["candidate_id"], saved["attempt"]), ("done", "candidate-1", 1))
        self.assertNotEqual(self.head(), base)
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), GOOD)
        record = self.record("candidate-1")
        self.assertEqual(record["made"], {"by": "author", "mode": "initial", "reason": "The first implementation"})
        self.assertEqual((record["commit"], record["archive"]["files"]), (self.head(), self.drafts()))
        sealed = self.sealed()
        self.assertEqual((sealed["phase"], sealed["attempt"], ledger.head(sealed["progress"])["candidate"]),
                         ("edited", 1, "candidate-1"))
        self.assertEqual(self.progress(), sealed["progress"])
        self.assertEqual([(op["tool"], [item["kind"] for item in op.get("artifacts") or []])
                          for op in self.job_state().history if op["tool"] in {"run_agent", "save_candidate"}],
                         [("run_agent", ["agent"]), ("save_candidate", ["candidate"])])

    def test_an_author_call_is_counted_and_sealed_before_it_starts_and_an_interrupted_one_is_not_given_back(self):
        self.start(max_attempts=2)
        during = {}

        def interrupted(config, deadline, **options):
            during.update(read(self.job_dir / "checkpoint.json")["progress"])
            raise execution.JobStopped("The owner stopped the job")
        with patch.object(execution, "_run_runner", side_effect=interrupted), self.assertRaises(execution.JobStopped):
            self.call("run_agent", role="repair")
        self.assertEqual((during["author_attempts"], during["repair_attempts"], during["author_call"]["status"]),
                         (1, 1, "running"))
        execution._recover_checkpoint(self.config)  # what a resume does first
        self.assertEqual(self.progress()["author_attempts"], 1)
        handoff = controller_memory.handoff(self.config, self.job_state())
        self.assertEqual((handoff["previous_attempt"]["status"], handoff["previous_attempt"]["mode"]),
                         ("incomplete", "behavior_repair"))
        self.assertEqual(self.call("run_agent")["outcome"], "completed")
        blocked = self.call("run_agent")
        self.assertEqual((blocked["outcome"], blocked["reason"]), ("blocked", "No author attempt remains"))

    def test_an_unavailable_runner_stops_the_job_with_the_call_given_back_and_the_drafts_kept(self):
        # The call was counted before: at a job's last allowed call, a session the service refused
        # then ended the job for good ("the configured attempt limit was reached") with nothing generated.
        self.start(max_attempts=2)
        self.call("run_agent")
        drafts = self.drafts()
        with self.assertRaisesRegex(execution.RunnerOutputRejected, "usage limit"):
            self.call("run_agent", instructions="limit")
        progress = self.progress()
        self.assertEqual((progress["author_attempts"], progress["rejected_attempts"],
                          progress.get("consecutive_rejections", 0)), (1, 1, 0))
        self.assertEqual((progress, self.drafts()), (self.sealed()["progress"], drafts))
        self.assertEqual(self.job_state().history[-1]["status"], "stopped")

    def test_a_model_service_that_refuses_the_session_is_a_runner_that_cannot_run(self):
        # Before: "Failed to authenticate. API Error: 403" after four seconds was rejected output,
        # one of the three in a row that pause a job, and the pause named another rejection.
        self.start(max_attempts=3)
        self.call("run_agent")
        drafts = self.drafts()
        with self.assertRaisesRegex(execution.RunnerOutputRejected, "could not run: Failed to authenticate. API Error: 403"):
            self.call("run_agent", instructions="denied")
        progress = self.progress()
        self.assertEqual((progress["author_attempts"], progress["rejected_attempts"],
                          progress.get("consecutive_rejections", 0)), (1, 1, 0))
        self.assertEqual((self.drafts(), self.job_state().history[-1]["status"]), (drafts, "stopped"))
        self.assertEqual(self.call("run_agent", instructions="good")["outcome"], "completed")  # the call it did not use

    def test_what_a_runner_says_it_could_not_run_is_read_where_the_runner_says_it(self):
        self.start(max_attempts=3)
        log, event = self.job_dir / "runner.log", json.dumps

        def said(text):
            log.write_text(text)
            return execution._runner_unavailable(self.config, 0)
        # As the runners report it: an error event, the result of a failed session, or the last line of text.
        for text in ("API Error: 529 {\"type\":\"overloaded_error\"}\n", "Invalid API key · Please run /login\n",
                     "Working on it.\nFailed to authenticate. API Error: 403 {\"error\":{\"type\":\"permission_error\"}}\n\n",
                     event({"type": "result", "is_error": True, "result": "Failed to authenticate. API Error: 401"}) + "\n",
                     event({"type": "error", "message": "unexpected status 401 Unauthorized: Missing bearer in header"}) + "\n",
                     event({"type": "turn.failed", "error": {"message": "stream disconnected before completion: 503 Service Unavailable"}}) + "\n",
                     event({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}) + "\n",
                     event({"type": "error", "message": "You have hit your usage limit. Try again at 2:49 PM."}) + "\n"):
            self.assertIsNotNone(said(text), text)
        # Review: an author's own words were read as the runner's. In a session of text only the last
        # line is the runner's, and only when it begins as such a report does; in a session of events
        # an assistant's text is no error event.
        for text in ("I could not finish. The login handler raises an authentication error when the token is stale.\n",
                     "Remaining: the client's rate limit backoff is not implemented yet.\n",
                     "API Error: 403 is what the handler now returns.\nI could not finish the rewrite.\n",
                     "The docs mention that too many requests give API Error: 429.\n",
                     event({"type": "assistant", "message": {"content": [{"type": "text", "text": "API Error: 503 handling"}]}}) + "\n",
                     event({"type": "result", "is_error": False, "result": "The docs mention API Error: 403"}) + "\n"):
            self.assertIsNone(said(text), text)
        # Review: only the first mebibyte of a session was read, so a long one hid the event that ends it.
        long = "".join(event({"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 1000}]}}) + "\n"
                       for _ in range(1100))
        self.assertIn("529", said(long + event({"type": "result", "is_error": True, "result": "API Error: 529 Overloaded"}) + "\n"))
        # Review: the provider's text went into the private record and the controller's context as it came.
        dirty = ('Failed to authenticate. API Error: 403 {"error":{"message":"org acme not allowed"}} see '
                 "/home/alice/.claude/debug/1.txt and " + str(self.job_dir) + "/runner.log\x1b[0m\n")
        clean = said(dirty)
        self.assertTrue(clean.startswith("Failed to authenticate. API Error: 403"), clean)
        for unwanted in ("/home/alice", str(self.job_dir), "\x1b"):
            self.assertNotIn(unwanted, clean)

    def test_a_refused_session_in_a_workspace_stops_the_job_as_one_of_its_own_does(self):
        # Review: a workspace author's log was never read, so two batches of three refused sessions were
        # six failed calls, each counted, and the job went on.
        self.start(max_attempts=None)
        self.candidate()
        ids = [self.call("create_implementation_workspace", reason="w")["workspace_id"] for _ in range(3)]
        before = self.progress()["author_attempts"]
        with self.assertRaisesRegex(execution.RunnerOutputRejected, "could not run: Failed to authenticate. API Error: 403"):
            self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "denied"} for workspace in ids])
        self.assertEqual((self.progress()["author_attempts"], self.job_state().history[-1]["status"]), (before, "stopped"))
        calls = [read(self.job_dir / "implementation-workspaces" / workspace / "record.json")["calls"][-1] for workspace in ids]
        self.assertEqual({(call["status"], call["exit_code"]) for call in calls}, {("rejected", 1)})
        self.assertTrue(all(call["problem"].startswith("could not run: Failed to authenticate") for call in calls))

    def test_a_save_refused_again_on_drafts_nobody_rewrote_is_one_rejection(self):
        # Before: a refused save, an author call that failed without output and the save of the
        # unchanged drafts again were three rejections in a row; a few minutes of a model
        # service's outage paused the job for an hour.
        self.start(max_attempts=9)
        self.candidate()
        self.call("run_agent", instructions="tests")
        first = self.call("save_candidate", reason="With a test of my own")
        self.assertEqual((first["outcome"], self.progress()["consecutive_rejections"]), ("rejected", 1))
        nothing = self.call("run_agent", role="repair", instructions="nothing")
        self.assertEqual((nothing["outcome"], nothing["reason"]), ("rejected", "runner_failed_without_output"))
        self.assertEqual(self.progress()["consecutive_rejections"], 2)  # a broken runner still counts
        again = self.call("save_candidate", reason="The same drafts")
        self.assertEqual((again["outcome"], again["reason"]), ("rejected", first["reason"]))
        self.assertEqual((self.progress()["consecutive_rejections"], self.progress()["rejected_attempts"]), (2, 3))
        # An author that ran and whose drafts are refused again was rejected again, the same bytes or not.
        self.assertEqual(self.call("run_agent", role="repair", instructions="tests")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Written again")["outcome"], "rejected")
        self.assertEqual(self.progress()["consecutive_rejections"], 3)
        self.call("run_agent", role="repair", instructions="good clean")
        self.assertEqual(self.call("save_candidate", reason="Without the test")["outcome"], "done")
        self.assertEqual((self.progress()["consecutive_rejections"], "refused_drafts" in self.progress()), (0, False))

    def advised(self):
        from nanolize.strategies import advice
        step = advice.step(read_state(self.config))
        return type(step.error).__name__ if hasattr(step, "error") else step.tool

    def test_only_the_first_repeat_of_a_refused_save_is_not_counted_and_every_paid_round_is(self):
        # Review of the rule above. Saving the same drafts again and again never paused a job (it did at
        # the third save before), and a workspace author that ran and whose output was refused again
        # did not count at all, though it was paid for: five rounds left the count at one.
        self.start(max_attempts=None)
        self.candidate()
        self.call("run_agent", instructions="tests")
        counts = []
        for number in range(1, 5):
            self.assertEqual(self.call("save_candidate", reason="again " + str(number))["outcome"], "rejected")
            counts.append((self.progress()["consecutive_rejections"], self.advised()))
        self.assertEqual(counts, [(1, "run_agent"), (1, "run_agent"), (2, "run_agent"), (3, "RunnerOutputRejected")])

    def test_a_workspace_author_that_ran_and_is_refused_again_counts_each_time(self):
        self.start(max_attempts=None)
        self.candidate()
        workspace = self.call("create_implementation_workspace", reason="another try")["workspace_id"]
        counts = []
        for number in range(1, 4):
            batch = self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "good tests"}])
            self.assertEqual(batch["calls"][0]["status"], "completed")
            kept = self.call("save_workspace_candidate", workspace_id=workspace, reason="keep " + str(number))
            restored = self.call("restore_candidate", candidate_id=kept["candidate_id"], reason="integrate " + str(number))
            self.assertEqual(restored["outcome"], "rejected")
            counts.append((self.progress()["author_attempts"], self.progress()["consecutive_rejections"], self.advised()))
        self.assertEqual(counts, [(2, 1, "run_agent"), (3, 2, "run_agent"), (4, 3, "RunnerOutputRejected")])

    def test_a_reviewer_that_changes_a_generated_file_is_rejected_and_the_drafts_are_put_back(self):
        self.start(max_attempts=4)
        self.call("run_agent")
        drafts = self.drafts()
        rejected = self.call("run_agent", role="reviewer", instructions="bad util")
        self.assertEqual((rejected["outcome"], rejected["reason"], rejected["mode"]),
                         ("rejected", "reviewer_changed_files", "review"))
        self.assertEqual(self.drafts(), drafts)
        kept = self.job_dir / "attempts" / str(rejected["attempt"]) / "rejected-output"
        self.assertEqual(((kept / "core.py").read_text(), (kept / "util.py").read_text()), (BAD, UTIL))
        quiet = self.call("run_agent", role="reviewer", instructions="read")
        self.assertEqual((quiet["outcome"], quiet["mode"]), ("completed", "review"))
        progress = self.sealed()["progress"]
        # Three calls were spent; the drafts are still the implementing call's, and so is the candidate.
        self.assertEqual((progress["author_attempts"], progress["author_call"]["mode"], progress["phase"]),
                         (3, "initial", "initial"))
        self.call("save_candidate", reason="Reviewed")
        self.assertEqual(self.record("candidate-" + str(rejected["attempt"] + 1))["made"]["mode"], "initial")

    def review_file(self):
        return self.job_dir / "authoring" / ".nanolize-rewrite" / "review.json"

    def test_a_reviewers_report_comes_back_in_the_calls_result_and_reaches_the_next_round(self):
        # A reported job: the reviewer wrote its conclusion, and the controller's next round read
        # "completed, no file changed". The report has one place now, and the job hands it on.
        from nanolize.strategies import controller as policy
        self.start(max_attempts=4)
        self.call("run_agent")
        drafts = self.drafts()
        # Called as a round of the controller calls it: what an owner calls by hand is not shown to the agent.
        reviewed = invoke(self.config, "run_agent", {"role": "reviewer", "instructions": "report"}, caller=policy.CALLER)
        self.assertEqual((reviewed["outcome"], reviewed["mode"], reviewed["changes"]),
                         ("completed", "review", {"added": 0, "removed": 0, "modified": 0}), reviewed)
        review = reviewed["review"]
        self.assertEqual({key: review[key] for key in ("status", "summary", "findings", "findings_total")},
                         {"status": "reported", **REVIEW, "findings_total": 1})
        self.assertFalse(self.review_file().exists())  # taken: the next call does not find it
        self.assertEqual(self.drafts(), drafts)
        op = self.job_state().history[-1]
        self.assertEqual([(item["kind"], item["id"] == review["artifact"]) for item in op["artifacts"]],
                         [("review", True), ("agent", False)])
        kept = ledger.get(self.job_dir, self.job_state().history, review["artifact"])
        self.assertEqual(kept, {"status": "reported", **REVIEW, "attempt": reviewed["attempt"], "role": "reviewer"})
        # What the controller's next round is given of the call (last_results): the report itself.
        results, _ = policy._results(self.job_state())
        self.assertEqual((results[-1]["tool"], results[-1]["result"]["review"]), ("run_agent", review))
        # The drafts are still the implementing call's, and a save makes them the candidate.
        self.assertEqual(self.call("save_candidate", reason="Reviewed")["outcome"], "done")

    def test_a_reviewer_that_reports_nothing_is_told_apart_from_one_that_does(self):
        self.start(max_attempts=3)
        self.call("run_agent")
        quiet = self.call("run_agent", role="reviewer", instructions="read")
        self.assertEqual((quiet["outcome"], quiet["review"]), ("completed", {"status": "missing"}))
        self.assertEqual([item["kind"] for item in self.job_state().history[-1]["artifacts"]], ["agent"])
        # Only a reviewer's call has a report: an implementing call's result names none.
        self.assertNotIn("review", self.call("run_agent", instructions="util"))

    def test_what_a_reviewer_reports_is_checked_before_the_controller_reads_it(self):
        self.start(max_attempts=6)
        self.call("run_agent")
        strays = self.call("run_agent", role="reviewer", instructions="strays")["review"]
        # A capability the job did not select and one that does not exist are dropped, a path that is no draft
        # becomes null, and no text names a path of the job or of the machine or runs over a line.
        self.assertEqual((strays["status"], strays["summary"], strays["findings"]),
                         ("reported", "Checked <private>/authoring/core.py against <path>",
                          [{"capabilities": ["core"], "path": None,
                            "statement": "See <private>/authoring/core.py, line 2: the default wins."}]))
        self.assertNotIn(str(self.job_dir), json.dumps(ledger.get(self.job_dir, self.job_state().history, strays["artifact"])))
        # A statement that quotes code in a block: nothing of the report is passed on (the controller reads no code).
        fenced = self.call("run_agent", role="reviewer", instructions="fenced")
        self.assertEqual((fenced["outcome"], fenced["review"]["status"], set(fenced["review"])),
                         ("completed", "invalid", {"status", "reason"}))
        self.assertIn("code block", fenced["review"]["reason"])
        self.assertNotIn("config.get", json.dumps(self.job_state().history[-1]))
        self.assertEqual([item["kind"] for item in self.job_state().history[-1]["artifacts"]], ["agent"])
        broken = self.call("run_agent", role="reviewer", instructions="broken")
        self.assertEqual((broken["outcome"], broken["review"]), ("completed", {"status": "invalid", "reason": "the file is not JSON"}))
        # A link in the report's place is never followed: the frozen contract it names is neither read nor removed.
        contract = self.review_file().with_name("contract.json").read_bytes()
        linked = self.call("run_agent", role="reviewer", instructions="linked")
        self.assertEqual((linked["outcome"], linked["review"]),
                         ("completed", {"status": "invalid", "reason": "the file is a link or cannot be opened"}))
        self.assertEqual((self.review_file().with_name("contract.json").read_bytes(), self.review_file().is_symlink()),
                         (contract, False))

    def test_a_report_an_earlier_call_left_is_never_taken_for_a_later_reviewers(self):
        self.start(max_attempts=4)
        self.call("run_agent", instructions="good report")  # an implementing call that wrote the file: nobody reads it
        self.assertTrue(self.review_file().is_file())
        quiet = self.call("run_agent", role="reviewer", instructions="read")
        self.assertEqual(quiet["review"], {"status": "missing"})
        self.assertFalse(self.review_file().exists())

    def test_a_rejected_reviewers_report_still_comes_back(self):
        # A reviewer that also changed a generated file: the change is discarded and the call rejected, as
        # before; what it reported is about the drafts that are back, and is not thrown away with it.
        self.start(max_attempts=4)
        self.call("run_agent")
        drafts = self.drafts()
        rejected = self.call("run_agent", role="reviewer", instructions="bad report")
        self.assertEqual((rejected["outcome"], rejected["reason"]), ("rejected", "reviewer_changed_files"))
        self.assertEqual((rejected["review"]["status"], rejected["review"]["findings"]), ("reported", REVIEW["findings"]))
        self.assertEqual((self.drafts(), self.review_file().exists()), (drafts, False))

    def test_a_refused_save_returns_the_worktree_keeps_the_drafts_and_seals_the_used_attempt(self):
        self.start(max_attempts=4)
        first = self.candidate()
        head = self.head()
        self.call("run_agent", instructions="bad util")
        # Refused after integration wrote the drafts into the worktree: the worktree goes back too.
        with patch.object(execution, "_commit", side_effect=ValueError("Runtime cache files were staged")):
            late = self.call("save_candidate", reason="Refused at the commit")
        self.assertEqual((late["outcome"], late["reason"]), ("rejected", "integration_rejected"))
        self.assertEqual((self.head(), (self.job_dir / "worktree" / "core.py").read_text()), (head, GOOD))
        self.assertFalse((self.job_dir / "worktree" / "util.py").exists())
        self.call("run_agent", instructions="tests")
        refused = self.call("save_candidate", reason="With a test of my own")
        self.assertEqual(refused["outcome"], "rejected", refused)
        self.assertEqual((self.head(), (self.job_dir / "worktree" / "core.py").read_text()), (head, GOOD))
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=self.job_dir / "worktree", text=True)
        self.assertEqual(status, "")  # integration left nothing (the private baseline is in the original's worktree)
        self.assertEqual((self.job_dir / "authoring" / "core.py").read_text(), BAD)  # kept for a repair
        self.assertTrue((self.job_dir / "authoring" / "tests" / "test_mine.py").is_file())
        sealed = self.sealed()
        self.assertEqual((sealed["phase"], sealed["attempt"], sealed["progress"]["rejected_attempts"]),
                         ("frozen", refused["attempt"], 2))
        self.assertEqual((self.progress(), ledger.candidate(self.job_state())), (sealed["progress"], first))
        # Sealed: nothing excuses progress changed after a refusal (it would be sealed by the next step).
        path = self.job_dir / "rewrite-progress.json"
        path.write_text(json.dumps({**sealed["progress"], "author_attempts": 0}))
        with self.assertRaisesRegex(execution.CheckpointInvalid, "rewrite progress differs"):
            self.call("get_run_state")
        path.write_text(json.dumps(sealed["progress"]))
        # The next author is told why and repairs the drafts; the save after it takes the next number.
        self.call("run_agent", role="repair", instructions="good clean")
        told = self.seen(4)["rejected_output"]
        self.assertEqual((told["attempt"], told["reason"]), (refused["attempt"], refused["reason"]))
        saved = self.call("save_candidate", reason="Without the test")
        self.assertEqual((saved["outcome"], saved["candidate_id"]), ("done", "candidate-" + str(refused["attempt"] + 1)))

    def test_the_authors_feedback_carries_the_controllers_request_and_the_evidence_on_its_drafts(self):
        self.start(max_attempts=4)
        self.candidate("bad")
        self.call("run_checks")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        blocked = self.call("run_agent", role="repair", capabilities=["extra"])  # outside the selection
        self.assertEqual(blocked["outcome"], "blocked")
        self.assertEqual(self.progress()["author_attempts"], 1)  # refused before anything was spent
        self.call("run_agent", role="repair", instructions="good", capabilities=["core"])
        seen = self.seen(2)
        self.assertEqual(seen["controller_request"],
                         {"role": "repair", "instructions": "good", "capabilities": ["core"], "issue_ids": []})
        self.assertNotIn("strategy_guidance", seen)
        self.assertEqual(seen["repair_strategy"]["phase"], "behavior_repair")
        self.assertEqual([item["id"] for item in seen["failed_obligations"]], ["check-1"])  # bound to the candidate
        self.assertEqual((seen["repair_context"]["capabilities"], seen["handoff"]["current"]["candidate"]),
                         (["core"], "candidate-1"))
        prompt = (self.job_dir / "authoring" / ".nanolize-rewrite" / "prompt-2").read_text()
        self.assertIn(prompts.text("author.prompt.controller_job"), prompt)
        self.assertNotIn("strategy_guidance", prompt)  # the request, never the fixed pipeline's guidance
        # Once the drafts differ from the candidate, nothing observed on the candidate is said of them.
        self.call("run_agent", role="repair")
        seen = self.seen(3)
        self.assertFalse(seen["handoff"]["current"]["draft_matches_candidate"])
        self.assertNotIn("failed_obligations", seen)

    def test_a_repair_of_a_candidate_that_only_fails_delivery_checks_is_a_delivery_repair(self):
        self.start(max_attempts=3, candidate_checks=[{"name": "lint", "argv": [sys.executable, "-c", "raise SystemExit(1)"]}])
        self.candidate()
        self.assertEqual(self.call("run_checks")["outcome"], "failed")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        repaired = self.call("run_agent", role="repair")
        self.assertEqual(repaired["mode"], "delivery_repair")
        self.assertEqual(self.seen(2)["repair_strategy"]["phase"], "delivery_repair")
        self.call("save_candidate", reason="Repaired the delivery check")
        self.assertEqual(self.record("candidate-2")["made"]["mode"], "delivery_repair")


class CandidateTests(NextJob, unittest.TestCase):
    def test_restore_makes_a_new_candidate_whose_evidence_must_be_observed_again(self):
        self.start(max_attempts=3)
        first = self.candidate()
        self.call("run_checks")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertIsNotNone(ledger.latest(self.job_state(), "verification")[1])
        self.candidate("bad util")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the passing one")
        self.assertEqual((restored["outcome"], restored["candidate_id"], restored["restored_from"]),
                         ("done", "candidate-3", first))
        self.assertEqual(self.drafts(), self.record(first)["archive"]["files"])  # util.py is gone
        self.assertEqual(self.record("candidate-3")["made"],
                         {"by": "restore", "mode": "restore", "restored_from": first, "reason": "Back to the passing one"})
        self.assertEqual((ledger.candidate(self.job_state()), self.progress()["author_attempts"]), ("candidate-3", 2))
        # What was observed on the restored candidate stays bound to it: the new one is verified anew.
        self.assertEqual(ledger.latest(self.job_state(), "verification"), (None, None))
        self.call("run_checks")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(ledger.latest(self.job_state(), "verification")[0]["candidate"], "candidate-3")
        drafts = self.drafts()
        for candidate_id, reason in (("candidate-9", "x"), ("agent-1", "x"), (first, "  ")):
            refused = self.call("restore_candidate", candidate_id=candidate_id, reason=reason)
            self.assertEqual(refused["outcome"], "blocked", refused)
        self.assertEqual((self.drafts(), ledger.candidate(self.job_state())), (drafts, "candidate-3"))
        (self.job_dir / "candidates" / first / "core.py").write_text(BAD)
        with self.assertRaisesRegex(execution.CheckpointInvalid, "Candidate archive changed"):
            self.call("restore_candidate", candidate_id=first, reason="A changed archive")

    def test_select_candidate_records_why_and_restores_a_candidate_that_is_not_current(self):
        self.start(max_attempts=3)
        first, second = self.candidate(), self.candidate("good util")
        chosen = self.call("select_candidate", candidate_id=second, reason="It also exports a helper")
        self.assertEqual(chosen, {"outcome": "selected", "candidate_id": second, "selected": second})
        sealed = ledger.head(self.sealed()["progress"])
        self.assertEqual((sealed["candidate"], sealed["selected"]),
                         (second, {"id": second, "reason": "It also exports a helper"}))
        self.assertEqual(self.call("get_run_state")["candidate"], second)  # sealed: the next call finds no difference
        other = self.call("select_candidate", candidate_id=first, reason="The smaller one")
        self.assertEqual((other["outcome"], other["candidate_id"], other["selected"], other["restored_from"]),
                         ("done", "candidate-3", "candidate-3", first))
        sealed = ledger.head(self.sealed()["progress"])
        self.assertEqual((sealed["candidate"], sealed["selected"]), ("candidate-3", {"id": "candidate-3",
                                                                                       "reason": "The smaller one"}))
        self.assertEqual(self.drafts(), self.record(first)["archive"]["files"])
        self.assertEqual(self.call("select_candidate", candidate_id="candidate-7", reason="x")["outcome"], "blocked")

    def test_merge_combines_files_of_saved_candidates_and_refuses_overlap_missing_files_and_controls(self):
        self.start(max_attempts=3)
        first, second = self.candidate(), self.candidate("bad util")
        drafts = self.drafts()
        for parts, problem in (([{"candidate_id": first, "paths": ["core.py"]},
                                 {"candidate_id": second, "paths": ["core.py"]}], "Parts overlap: core.py"),
                               ([{"candidate_id": first, "paths": [".nanolize-rewrite/contract.json"]}],
                                "Not a generated file of " + first),
                               ([{"candidate_id": first, "paths": ["util.py"]}], "Not a generated file of " + first),
                               ([{"candidate_id": "candidate-9", "paths": ["core.py"]}], "Unknown candidate")):
            refused = self.call("merge_candidate_parts", parts=parts, reason="Combine")
            self.assertEqual(refused["outcome"], "blocked")
            self.assertIn(problem, refused["reason"])
        self.assertEqual((self.drafts(), ledger.candidate(self.job_state())), (drafts, second))
        merged = self.call("merge_candidate_parts", reason="Good core with the helper", parts=[
            {"candidate_id": first, "paths": ["core.py"]}, {"candidate_id": second, "paths": ["util.py"]}])
        self.assertEqual((merged["outcome"], merged["candidate_id"]), ("done", "candidate-3"))
        self.assertEqual(((self.job_dir / "worktree" / "core.py").read_text(),
                          (self.job_dir / "worktree" / "util.py").read_text()), (GOOD, UTIL))
        self.assertEqual(self.record("candidate-3")["made"], {
            "by": "merge", "mode": "merge", "reason": "Good core with the helper",
            "parts": [{"candidate_id": first, "files": 1}, {"candidate_id": second, "files": 1}]})

    def test_a_candidate_sealed_before_its_journal_line_keeps_its_record(self):
        self.start(max_attempts=2)
        self.candidate()
        # A worker killed after the candidate's checkpoint, before the call's journal line.
        journal = self.job_dir / JOURNAL
        lines = journal.read_bytes().splitlines(keepends=True)
        self.assertEqual(json.loads(lines[-1])["tool"], "save_candidate")
        journal.write_bytes(b"".join(lines[:-1]))
        fork = Path(job_debug.fork(self.job_dir, self.base / "fork")["fork"])  # or a fork taken there
        execution._recover_checkpoint(self.config)  # and a resumed worker's session
        begin_session(self.job_dir, "resume")
        for directory in (self.job_dir, fork):
            state = read_state(read(directory / "config.json"))
            self.assertNotIn("candidate-1", [item["id"] for item in ledger.index(state.history)])
            self.assertEqual([item["id"] for item in ledger.candidates(state)], ["candidate-1"])
            record, archive = ledger.archived(directory, state.history, "candidate-1", state.progress)
            self.assertEqual((record["made"]["by"], archive), ("author", directory / "candidates" / "candidate-1"))
        restored = self.call("restore_candidate", candidate_id="candidate-1", reason="Its record survived")
        self.assertEqual((restored["outcome"], restored["candidate_id"]), ("done", "candidate-2"))
        self.assertEqual([item["id"] for item in ledger.candidates(self.job_state())], ["candidate-1", "candidate-2"])

    def test_every_job_has_the_final_candidate_tools(self):
        final = {"run_agent", "save_candidate", "restore_candidate", "merge_candidate_parts", "select_candidate",
                 "create_implementation_workspace", "run_workspace_agents", "get_workspace_status",
                 "save_workspace_candidate"}
        names = {spec.name for spec in job_tools.tools()}
        self.assertEqual((final - names, {"run_author", "adopt_workspace"} & names), (set(), set()))
        # create_workspace is the freeze's (the job's worktrees), not an implementation workspace.
        self.assertIs(job_tools.lookup("create_workspace").fn, freeze.create_workspace)
        schema = {name: job_tools.lookup(name).params for name in final}
        run_agent = schema["run_agent"]
        self.assertNotIn("required", run_agent)
        self.assertEqual(run_agent["properties"]["role"]["default"], "implement")
        self.assertEqual(run_agent["properties"]["role"]["enum"], ["implement", "repair", "optimize", "reviewer"])
        for name in ("select_candidate", "restore_candidate"):
            self.assertEqual(schema[name]["required"], ["candidate_id", "reason"])
        self.assertEqual(schema["merge_candidate_parts"]["required"], ["parts", "reason"])
        self.assertIn("never check aliases", run_agent["properties"]["issue_ids"]["description"])


if __name__ == "__main__":
    unittest.main()
