# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidates and the calls that can be made on them (implementation plan S5; controller-tools-design.md
7.3, 7.4 and 8).

A restore, a merge or the selection of another candidate keeps an author call's drafts that no save
took yet unless the call says discard_drafts. The tools table says before a call what spend() would
refuse it for (the job's time, the owner's tokens) and that a comparison waits for the freeze steps
a new contract still owes. list_candidate_files and compare_candidates read saved candidates'
archives and show no code."""
import json
import unittest
from unittest.mock import patch

import test_job_tools as tools
import test_next_candidates as candidates
from nanolize import execution
from nanolize.job_tools import Context, Refused, authoring, contract, ledger, lookup, read_journal
from nanolize.strategies import controller

GOOD, BAD, UTIL = candidates.GOOD, candidates.BAD, candidates.UTIL
TIME = "Too little job time remains for another author call"
TOKENS = "The owner's token limit is spent: no further author call"


class DraftTests(candidates.NextJob, unittest.TestCase):
    def test_an_author_calls_unsaved_drafts_stay_unless_the_call_says_discard_drafts(self):
        self.start(max_attempts=5)
        first, second = self.candidate(), self.candidate("good util")
        self.call("run_agent", role="repair", instructions="bad")
        drafts, sealed = self.drafts(), self.sealed()
        attempt = self.progress()["author_call"]["attempt"]
        for name, params in (("restore_candidate", {"candidate_id": first}),
                             ("merge_candidate_parts", {"parts": [{"candidate_id": first, "paths": ["core.py"]}]}),
                             ("select_candidate", {"candidate_id": first})):
            refused = self.call(name, reason="Back to the first", **params)
            self.assertEqual(refused["outcome"], "blocked", name)
            self.assertIn("author call " + str(attempt) + " (behavior_repair)", refused["reason"])
            self.assertIn("discard_drafts", refused["reason"])
            self.assertEqual((self.drafts(), self.sealed(), ledger.candidate(self.job_state())), (drafts, sealed, second))
        # Selecting the current candidate replaces no draft; nor does a save, which keeps them as a candidate.
        self.assertEqual(self.call("select_candidate", candidate_id=second, reason="Keep it")["outcome"], "selected")
        restored = self.call("restore_candidate", candidate_id=first, reason="Back to the first", discard_drafts=True)
        self.assertEqual((restored["outcome"], self.drafts()), ("done", self.record(first)["archive"]["files"]))
        self.call("run_agent", role="repair", instructions="good util")
        self.assertEqual(self.call("save_candidate", reason="The repair")["outcome"], "done")
        merged = self.call("merge_candidate_parts", reason="The first core", parts=[{"candidate_id": first,
                                                                                    "paths": ["core.py"]}])
        self.assertEqual(merged["outcome"], "done")

    def test_only_an_ended_call_after_the_sealed_attempt_has_unsaved_drafts_and_only_a_controller_job_keeps_them(self):
        ended = {"attempt": 2, "mode": "behavior_repair", "status": "completed"}
        cases = [({"author_call": ended}, True), ({"author_call": {**ended, "status": "failed"}}, True),
                 ({"author_call": {**ended, "status": "running"}}, False), ({"author_call": {**ended, "attempt": 1}}, False),
                 ({}, False)]
        for progress, unsaved in cases:
            state = tools.state("edited", 1, progress=progress)
            self.assertEqual(authoring.unsaved_call(state) is not None, unsaved, progress)
        state = tools.state("edited", 1, progress={"author_call": ended})
        authoring.keep_drafts(Context(state.config, state, "owner"), False)  # a fixed job's pipeline saves them first
        controlled = tools.state("edited", 1, progress={"author_call": ended},
                                 config={"job_dir": "/nonexistent", "strategy": {"name": "controller"}})
        with patch.object(authoring, "unchanged_worktree") as checked:  # the integrity check comes first (no worktree here)
            with self.assertRaisesRegex(Refused, "author call 2 \\(behavior_repair\\)"):
                authoring.keep_drafts(Context(controlled.config, controlled, "owner"), False)
            authoring.keep_drafts(Context(controlled.config, controlled, "owner"), True)
        self.assertEqual(checked.call_count, 1)


class BlockedTests(candidates.NextJob, unittest.TestCase):
    def blocked(self, name):
        return {item["name"]: item["blocked"] for item in controller._tools(self.job_state())}[name]

    def test_an_author_call_is_blocked_before_it_when_time_or_tokens_ran_out(self):
        self.start(max_attempts=4)
        progress = self.progress()
        for name, patched in (("_author_time_left", TIME), ("_tokens_left", TOKENS)):
            with patch.object(execution, name, return_value=False):
                for tool in ("run_agent", "run_workspace_agents"):
                    self.assertEqual((lookup(tool).requires(self.job_state()), self.blocked(tool)), (patched,) * 2, tool)
                self.assertEqual(self.call("run_agent"), {"outcome": "blocked", "reason": patched})
                # The words of spend()'s refusal, which is unchanged.
                with self.assertRaises(Refused) as refused:
                    authoring.spend(self.config, dict(progress), ["implement"])
                self.assertEqual(str(refused.exception), patched)
        self.assertEqual(self.progress()["author_attempts"], 0)
        self.assertIsNone(self.blocked("run_agent"))
        self.assertEqual(self.call("run_agent")["outcome"], "completed")

    def test_a_fixed_jobs_author_call_is_blocked_as_before(self):
        with patch.object(execution, "_author_time_left", side_effect=AssertionError("asked")), \
                patch.object(execution, "_tokens_left", side_effect=AssertionError("asked")):
            self.assertIsNone(authoring.authorable(tools.state("frozen", 0)))

    def test_a_comparison_waits_for_the_freeze_steps_a_new_contract_still_owes(self):
        self.start(max_attempts=3)
        self.candidate()
        self.assertIsNone(self.blocked("compare_behavior"))
        self.assertEqual(self.call("save_contract", reason="The same checks again")["outcome"], "saved")
        self.assertEqual([step["step"] for step in contract.pending(self.job_state())], ["capture_baseline"])
        reason = lookup("compare_behavior").requires(self.job_state())
        self.assertIn("capture_baseline", reason)
        self.assertEqual((self.blocked("compare_behavior"), self.call("compare_behavior")),
                         (reason, {"outcome": "blocked", "reason": reason}))
        self.assertIsNone(self.blocked("run_checks"))  # the other observations need only the sealed workspace
        self.call("capture_baseline")
        self.assertIsNone(self.blocked("compare_behavior"))
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")


class MergeTests(candidates.NextJob, unittest.TestCase):
    def test_a_merge_replaces_a_draft_its_author_left_read_only(self):
        """Decision 71: a part's file copied over a draft its author left read-only (so the candidate saved from it
        keeps that mode) raised PermissionError after the drafts were sealed, and so did every merge after it. The
        merge replaces the draft: the copy has the archived file's own mode."""
        import os
        self.start(max_attempts=4)
        self.call("run_agent", instructions="good")
        os.chmod(self.job_dir / "authoring" / "core.py", 0o444)
        first = self.call("save_candidate", reason="Read-only core")["candidate_id"]
        self.assertEqual(self.record(first)["archive"]["modes"]["core.py"], 0o444)
        made = self.call("create_implementation_workspace", reason="Another core", candidate_id=first)

        def author(config, deadline, authoring=None, log_path=None, **_):  # an editor that replaces the file it writes
            (authoring / "core.py").unlink()
            (authoring / "core.py").write_text(BAD)
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            self.call("run_workspace_agents", requests=[{"workspace_id": made["workspace_id"]}])
        other = self.call("save_workspace_candidate", workspace_id=made["workspace_id"], reason="Its core")
        mode = self.record(other["candidate_id"])["archive"]["modes"]["core.py"]
        self.assertNotEqual(mode, 0o444)
        merged = self.call("merge_candidate_parts", reason="Its core", parts=[{"candidate_id": other["candidate_id"],
                                                                               "paths": ["core.py"]}])
        self.assertEqual(merged["outcome"], "done")  # before: PermissionError, the operation's line an error
        draft = self.job_dir / "authoring" / "core.py"
        self.assertEqual((draft.read_text(), draft.stat().st_mode & 0o777), (BAD, mode))
        self.assertEqual(self.record(merged["candidate_id"])["archive"]["modes"]["core.py"], mode)
        # And back: the first candidate's read-only file replaces the draft again, with its own mode.
        back = self.call("merge_candidate_parts", reason="The first core", parts=[{"candidate_id": first,
                                                                                    "paths": ["core.py"]}])
        self.assertEqual(back["outcome"], "done")
        self.assertEqual(draft.stat().st_mode & 0o777, 0o444)
        self.assertEqual([op["status"] for op in self.job_state().history if op["tool"] == "merge_candidate_parts"],
                         ["ok", "ok"])

    def test_a_merge_writes_into_a_draft_whose_directory_its_author_left_read_only(self):
        """Decision 71's other side: an author left its package directory read-only (its files writable; a
        directory's mode is no part of a candidate). Removing the draft before the copy is refused there, so the
        merge raised PermissionError once the drafts were sealed, and so did every merge after it. The draft is
        written into, as every merge did before decision 71, and the directory stays as its author left it."""
        import os
        self.start(max_attempts=4)
        package = self.job_dir / "authoring" / "pkg"
        self.addCleanup(lambda: package.is_dir() and os.chmod(package, 0o755))  # so the test's folder can go

        def author(config, deadline, authoring=None, log_path=None, **_):
            authoring = authoring or self.job_dir / "authoring"  # run_agent's author works in the job's own drafts
            (authoring / "pkg").mkdir(exist_ok=True)
            (authoring / "pkg" / "core.py").write_text(GOOD if authoring == self.job_dir / "authoring" else BAD)
            if authoring == self.job_dir / "authoring":
                os.chmod(authoring / "pkg", 0o555)
            return 0
        with patch.object(execution, "_run_runner", side_effect=author):
            self.call("run_agent", instructions="good")
            first = self.call("save_candidate", reason="Its package read-only")["candidate_id"]
            self.assertEqual(os.stat(package).st_mode & 0o777, 0o555)
            made = self.call("create_implementation_workspace", reason="Another core", candidate_id=first)
            self.call("run_workspace_agents", requests=[{"workspace_id": made["workspace_id"]}])
        other = self.call("save_workspace_candidate", workspace_id=made["workspace_id"], reason="Its core")
        merged = self.call("merge_candidate_parts", reason="Its core",
                           parts=[{"candidate_id": other["candidate_id"], "paths": ["pkg/core.py"]}])
        self.assertEqual(merged["outcome"], "done")  # before: PermissionError, the operation's line an error
        self.assertEqual((package / "core.py").read_text(), BAD)
        self.assertEqual(os.stat(package).st_mode & 0o777, 0o555)  # the author's directory, as it left it
        self.assertEqual([op["status"] for op in self.job_state().history if op["tool"] == "merge_candidate_parts"],
                         ["ok"])


class ListingTests(candidates.NextJob, unittest.TestCase):
    def test_a_candidates_files_and_two_candidates_differences_are_counted_and_no_code_is_shown(self):
        self.start(max_attempts=3)
        self.assertEqual(self.call("list_candidate_files", candidate_id="candidate-1")["outcome"], "blocked")
        first, second = self.candidate(), self.candidate("bad util")
        listed = self.call("list_candidate_files", candidate_id=second)
        self.assertEqual(listed, {"outcome": "ok", "candidate_id": second, "total_files": 2,
                                  "files": [{"path": "core.py", "bytes": len(BAD), "lines": 2},
                                            {"path": "util.py", "bytes": len(UTIL), "lines": 2}],
                                  "total_bytes": len(BAD) + len(UTIL), "total_lines": 4})
        compared = self.call("compare_candidates", a=first, b=second)
        self.assertEqual(compared, {"outcome": "ok", "a": first, "b": second, "only_in_a": [], "only_in_b": ["util.py"],
                                    "changed": [{"path": "core.py", "added": 1, "removed": 1}], "identical": 0,
                                    "totals": {"only_in_a": 0, "only_in_b": 1, "changed": 1, "added": 1, "removed": 1}})
        same = self.call("compare_candidates", a=first, b=first)
        self.assertEqual((same["changed"], same["identical"]), ([], 1))
        for text in (GOOD, BAD, UTIL):  # neither shows code, nor journals it
            for line in text.splitlines():
                self.assertNotIn(line.strip(), json.dumps([listed, compared]))
                self.assertNotIn(line.strip(), (self.job_dir / "operations.jsonl").read_text())
        with patch.object(authoring, "LISTED_FILES", 1):
            short = self.call("list_candidate_files", candidate_id=second)
        self.assertEqual((len(short["files"]), short["total_files"], short["truncated"]), (1, 2, True))
        for params in ({"candidate_id": "candidate-9"}, {"candidate_id": "agent-1"}):
            self.assertEqual(self.call("list_candidate_files", **params)["outcome"], "blocked", params)
        self.assertEqual(self.call("compare_candidates", a=first, b="candidate-9")["outcome"], "blocked")
        # Queries: they change nothing, so they write no start line and leave the candidate's state alone.
        for name in ("list_candidate_files", "compare_candidates"):
            spec = lookup(name)
            self.assertEqual((spec.effects, spec.neutral), (("read_state",), True))
        self.assertFalse(any(line["kind"] == "start" and line["op"]["tool"] in {"list_candidate_files", "compare_candidates"}
                             for line in read_journal(self.job_dir)))

    def test_a_comparison_that_lists_some_changed_files_counts_the_lines_of_all_of_them(self):
        self.start(max_attempts=3)
        self.runner.write_text(TWO_FILES)  # an author that writes core.py and util.py, one line longer with "two"
        first, second = self.candidate("one"), self.candidate("two")
        whole = self.call("compare_candidates", a=first, b=second)
        self.assertEqual(whole["totals"], {"only_in_a": 0, "only_in_b": 0, "changed": 2, "added": 4, "removed": 2})
        with patch.object(authoring, "LISTED_FILES", 1):
            short = self.call("compare_candidates", a=first, b=second)
        self.assertEqual((short["changed"], short["truncated"]), (whole["changed"][:1], True))
        # The totals count every changed file, as LISTED_FILES says and list_candidate_files' totals do (before:
        # added 2 and removed 1, the listed file's lines alone, beside changed 2).
        self.assertEqual(short["totals"], whole["totals"])


class LineTests(unittest.TestCase):
    def test_both_queries_count_a_files_lines_alike(self):
        """Only a newline ends a line, for list_candidate_files' lines and compare_candidates' lines added and removed
        alike (before: compare_candidates split where str.splitlines does, at a form feed, a lone carriage return or a
        Unicode line separator, so an empty file "added" more lines than the listing counted in the new one)."""
        import tempfile
        from pathlib import Path
        texts = [b"", b"a", b"a\n", b"a\nb", b"x = 1\x0cy = 2\n", b"x = 1\n\x0c\ny = 2\r\n", b"a\rb\n",
                 "a\u2028b\u0085c\n".encode()]
        with tempfile.TemporaryDirectory() as name:
            empty, path = Path(name) / "empty", Path(name) / "file"
            empty.write_bytes(b"")
            for data in texts:
                path.write_bytes(data)
                listed = authoring._counted(data)["lines"]
                self.assertEqual(listed, data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0), data)
                self.assertEqual(authoring._changed(empty, path), {"added": listed, "removed": 0}, data)
                self.assertEqual(authoring._changed(path, empty), {"added": 0, "removed": listed}, data)
                self.assertEqual(authoring._changed(path, path), {"added": 0, "removed": 0}, data)


# An offline author for ListingTests: core.py and util.py hold one body, a line longer when the instructions say "two".
TWO_FILES = """from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
words = ((feedback.get('controller_request') or {}).get('instructions') or '').split()
body = ('def read(config, key, default):\\n    value = config.get(key, default)\\n    return value\\n' if 'two' in words
        else 'def read(config, key, default):\\n    return config.get(key, default)\\n')
for name in ('core.py', 'util.py'):
    (root / name).write_text(body)
"""


if __name__ == "__main__":
    unittest.main()
