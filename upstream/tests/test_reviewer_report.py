# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A reviewer's report (nanolize.reviewer_report): what the job takes from the one file a reviewer
writes, ``.nanolize-rewrite/review.json``, and hands to its controller.

A reviewer is an author's session: the file is whatever that session left. These tests write the
file by hand and read what ``take`` makes of it; tests/test_next_candidates.py and
tests/test_next_workspaces.py run reviewers through the job's tools.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from nanolize import records, reviewer_report, rewrite

FINDING = {"capabilities": ["core"], "path": "core.py", "statement": "read() returns the default for a stored false value."}


class ReportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.job, self.original = base / "state" / "jobs" / "job", base / "original"
        self.authoring = self.job / "authoring"
        self.control = self.authoring / rewrite.CONTROL
        self.control.mkdir(parents=True)
        self.original.mkdir()
        self.config = {"job_dir": str(self.job), "root": str(self.original)}
        self.file = self.control / reviewer_report.NAME

    def write(self, value):
        self.file.write_text(value if isinstance(value, str) else json.dumps(value))

    def take(self, drafts=("core.py", "pkg/util.py")):
        return reviewer_report.take(self.config, self.authoring, ["app", "core"], dict.fromkeys(drafts, "0" * 64))

    def test_the_report_lies_in_the_control_directory_which_holds_no_generated_file(self):
        self.assertEqual(reviewer_report.PLACE, ".nanolize-rewrite/review.json")
        self.assertTrue(rewrite._private_name(rewrite.CONTROL))  # so a reviewer that writes it changed no draft
        self.assertFalse(rewrite.is_control_input(reviewer_report.PLACE))  # and no frozen input either

    def test_the_reviewer_and_the_controller_are_told_the_limits_the_job_applies(self):
        # Review: a result named findings_total and an artifact with every finding, which no tool of a
        # controller reads, and a reviewer was not told that only the first findings are handed on.
        from nanolize import prompts
        author = " ".join(prompts.text("author.prompt.controller_job").split())
        for said in ("summary (at most %s characters)" % format(reviewer_report.SUMMARY, ","),
                     "findings (the first %d are handed on)" % reviewer_report.FINDINGS,
                     "statement (at most %d characters" % reviewer_report.STATEMENT, reviewer_report.PLACE):
            self.assertIn(said, author)
        guide = " ".join(prompts.text("controller.guide").split())
        self.assertIn("a summary and at most %d findings" % reviewer_report.FINDINGS, guide)
        self.assertIn("findings_total counts all a report held, and the artifact it names keeps them for the owner", guide)

    def test_a_report_in_its_form_comes_back_with_its_summary_and_findings_and_the_file_is_gone(self):
        self.write({"summary": "One defect in read().", "findings": [FINDING, {"statement": "Nothing else."}]})
        result, record = self.take()
        self.assertEqual(result, {"status": "reported", "summary": "One defect in read().", "findings_total": 2,
                                  "findings": [FINDING, {"capabilities": [], "path": None, "statement": "Nothing else."}]})
        self.assertEqual(record, {key: result[key] for key in ("status", "summary", "findings")})
        self.assertFalse(self.file.exists())
        self.assertEqual(self.take(), ({"status": "missing"}, None))  # the next call finds nothing of this one

    def test_a_reviewer_that_left_no_file_is_reported_as_missing(self):
        self.assertEqual(self.take(), ({"status": "missing"}, None))

    def test_capabilities_the_job_did_not_select_are_dropped_and_a_path_outside_the_drafts_becomes_null(self):
        self.write({"summary": "", "findings": [
            {"capabilities": ["core", "extra", "core", "no-such"], "path": "pkg/util.py", "statement": "a"},
            {"capabilities": None, "path": "../original/core.py", "statement": "b"},
            {"capabilities": ["app"], "path": str(self.original / "core.py"), "statement": "c"},
            {"path": ".nanolize-rewrite/contract.json", "statement": "d"}]})
        result, _ = self.take()
        self.assertEqual([(item["capabilities"], item["path"]) for item in result["findings"]],
                         [(["core"], "pkg/util.py"), ([], None), (["app"], None), ([], None)])

    def test_texts_become_one_line_without_paths_of_the_machine_and_are_cut_to_their_limits(self):
        statement = ("See " + str(self.original / "core.py") + " and " + str(self.job / "baseline.json")
                     + "\nand /etc/passwd,\tthen \x1b[31mred\x1b[0m\x07 text \ud800 " + "x" * 600)
        self.write({"summary": "s" * 1500 + "\nsecond line", "findings": [{"statement": statement}]})
        result, record = self.take()
        self.assertEqual(result["summary"], "s" * reviewer_report.SUMMARY)
        said = result["findings"][0]["statement"]
        self.assertTrue(said.startswith("See <private>/core.py and <private>/baseline.json and <path>, then red text ? xxx"), said)
        self.assertEqual(len(said), reviewer_report.STATEMENT)
        for private in (str(self.original), str(self.job), "/etc/passwd", "\n", "\x1b", "\x07"):
            self.assertNotIn(private, json.dumps(record))
        json.dumps(record, ensure_ascii=False).encode()  # nothing in it that no file takes

    def test_a_statement_that_is_empty_once_cleaned_is_no_finding(self):
        self.write({"summary": "Fine.", "findings": [{"statement": " \n\t "}, FINDING]})
        result, _ = self.take()
        self.assertEqual((result["findings"], result["findings_total"]), ([FINDING], 1))

    def test_a_text_with_a_code_fence_makes_the_whole_report_invalid(self):
        # A reviewer may quote the drafts; the controller never reads code, and what it reads reaches authors.
        fenced = "The loop is wrong:\n```python\nfor item in items:\n    total += item\n```"
        for report in ({"summary": "ok", "findings": [FINDING, {"statement": fenced}]},
                       {"summary": fenced, "findings": []},
                       {"summary": "ok", "findings": [{"statement": "Uses ~~~\nx = 1\n~~~ here."}]}):
            with self.subTest(report=report):
                self.write(report)
                result, record = self.take()
                self.assertEqual((result["status"], record), ("invalid", None))
                self.assertIn("code block", result["reason"])
                self.assertEqual(set(result), {"status", "reason"})  # nothing of the report is passed on
                self.assertFalse(self.file.exists())

    def test_a_fence_that_only_the_cleaning_puts_together_makes_the_report_invalid_too(self):
        # Review: the fence was looked for in the text as written. An escape sequence between the marks,
        # which the cleaning takes out, or a character without width hid it, and the block reached the controller.
        for report in ({"summary": "ok", "findings": [{"statement": "Do this: ``\x1b[0m`python\nimport os\n``\x1b[0m` end"}]},
                       {"summary": "~\x1b[m~~ code ~~\x1b[m~", "findings": []},
                       {"summary": "ok", "findings": [FINDING, {"statement": "`\u200b`\u200d` x = 1 `\u2060``"}]},
                       {"summary": "ok", "findings": [{"statement": "``\x9b0m` x = 1"}]}):
            with self.subTest(report=report):
                self.write(report)
                result, record = self.take()
                self.assertEqual((result["status"], record, set(result)), ("invalid", None, {"status", "reason"}))
                self.assertIn("code block", result["reason"])
        # Marks that only stand near each other are no fence: what separates them stays as a space.
        self.write({"summary": "ok", "findings": [{"statement": "Use ``x`` and `y`\n`z` here."}]})
        self.assertEqual(self.take()[0]["findings"][0]["statement"], "Use ``x`` and `y` `z` here.")

    def test_characters_that_are_not_seen_do_not_stay_in_a_text(self):
        # U+009B opens a terminal escape as ESC [ does; a direction override shows a text in another order
        # than it is; characters without width split a word nobody sees split.
        self.write({"summary": "a\x9b31mred\x9b0m \u202eevil\u202c zero\u200bwidth\ufeff \x85next", "findings": []})
        result, _ = self.take()
        self.assertEqual(result["summary"], "ared evil zerowidth next")

    def test_the_jobs_directory_and_the_original_are_hidden_however_a_path_spells_them(self):
        # Review: only the two paths as the job writes them were named <private>, and a path behind a dash or
        # a word character was not taken for one. A path that leads into either is hidden wherever it stands.
        job, original = str(self.job), str(self.original)
        aside = job.replace("/state/", "/state/./")
        statement = ("see -" + aside + "/baseline.json, x" + original + "//core.py, <" + job + "/../job/plan.json> and --dir="
                     + original + "/.")
        self.write({"summary": "In " + original + ".", "findings": [{"statement": statement}]})
        result, record = self.take()
        self.assertEqual(result["findings"][0]["statement"],
                         "see -<private>/baseline.json, x<private>/core.py, <<private>/plan.json> and --dir=<private>")
        self.assertEqual(result["summary"], "In <private>.")
        for private in (job, original, "state/", "jobs/job"):
            self.assertNotIn(private, json.dumps(record))
        # The real place behind a link in the job's own path is the job's directory as well.
        link = self.job.parents[2] / "link"
        link.symlink_to(self.job.parents[1])
        config = {"job_dir": str(link / "jobs" / "job"), "root": str(self.original)}
        self.write({"summary": "At " + job + "/x and " + config["job_dir"] + "/y", "findings": []})
        result, _ = reviewer_report.take(config, link / "jobs" / "job" / "authoring", ["core"], {})
        self.assertEqual(result["summary"], "At <private>/x and <private>/y")
        # A path of the drafts, a closing tag and a route are no paths into the job: they stay.
        self.write({"summary": "pkg/util.py writes </div> for GET-/items", "findings": []})
        self.assertEqual(self.take()[0]["summary"], "pkg/util.py writes </div> for GET-/items")
        # Second review: in another spelling the directory stayed when a mark followed it directly (the end
        # of a sentence). It is named as the same text is in the job's own spelling.
        self.write({"summary": "It lies in -" + aside + ". Also -" + aside + "` and x" + aside + "* and -" + aside + "!",
                    "findings": []})
        result, record = self.take()
        self.assertEqual(result["summary"], "It lies in -<private>. Also -<private>` and x<private>* and -<private>!")
        self.assertNotIn("jobs/job", json.dumps(record))

    def test_a_path_is_handed_on_when_it_names_a_draft_and_is_text_without_a_control_character(self):
        # A draft's name is its author's choice: with a line break or an escape in it the result carried
        # them, and a name that is no text made the save of the report raise. Second review: testing a
        # name as prose is tested took ordinary names for paths of the machine (a slash after a bracket,
        # a plus or a percent sign), so their findings lost the file. That the file is among the drafts
        # is the check; a name is handed on as it is.
        ordinary = ("core.py", "pkg/my util.py", "app/(shop)/page.tsx", "app/[slug]/page.tsx", "c++/main.cpp",
                    "data/100%/x.csv", "pkg/x!/y.py", "src/@scope/x.ts", "docs/\u8bf4\u660e.md", "caf\u00e9/x.py",
                    "tests/data/#1/x.txt", "pkg/$x/y.py", "a/b,c/d.py", "it's/x.py", "~/x.py", "C:/x.py", " lead.py",
                    "```x```.py", "d/" * 300 + "x.py")
        refused = ("```python\nimport os\n```.py", "a\x1b[0mb.py", "tab\there.py", "c1\x9bx.py", "bad\udcff.py")
        drafts = (*ordinary, *refused)
        self.file.write_bytes(json.dumps({"summary": "a", "findings": [
            {"statement": "s", "path": path} for path in (*drafts, "not/a/draft.py", "../core.py", "/core.py")]}).encode())
        result, record = self.take(drafts)  # (a name that is no text is written as its JSON escape)
        self.assertEqual([item["path"] for item in record["findings"]], [*ordinary, *[None] * (len(refused) + 3)])
        with tempfile.TemporaryDirectory() as directory:
            records.write_json(Path(directory) / "review.json", record)  # what a job does with it (it raised)
        # An original that is checked out under a short path: a draft whose path holds that text is no path into it.
        config = {**self.config, "root": "/app"}
        self.write({"summary": "a", "findings": [{"statement": "s", "path": path} for path in ("src/app/models.py", "x/app")]})
        result, _ = reviewer_report.take(config, self.authoring, ["core"], {"src/app/models.py": "0", "x/app": "0"})
        self.assertEqual([item["path"] for item in result["findings"]], ["src/app/models.py", "x/app"])

    def test_what_is_not_a_report_in_its_form_is_invalid_with_a_short_reason(self):
        for written, reason in (
                ("not json", "the file is not JSON"), ("", "the file is not JSON"),
                ('{"summary": "a", "summary": "b", "findings": []}', "the file is not JSON"),  # a key twice
                ('{"summary": "a", "findings": [NaN]}', "the file is not JSON"),
                ("[" * 20000, "the file is not JSON"),
                (["summary"], "it is not one JSON object"), ({"findings": []}, "summary is not a text"),
                ({"summary": 3, "findings": []}, "summary is not a text"),
                ({"summary": "a"}, "findings is not a list"), ({"summary": "a", "findings": {}}, "findings is not a list"),
                ({"summary": "a", "findings": ["text"]}, "finding 1 is not an object with a statement"),
                ({"summary": "a", "findings": [FINDING, {"path": "core.py"}]}, "finding 2 is not an object with a statement"),
                ({"summary": "a", "findings": [{"statement": "s", "capabilities": "core"}]},
                 "finding 1: capabilities is not a list of ids"),
                ({"summary": "a", "findings": [{"statement": "s", "capabilities": [1]}]},
                 "finding 1: capabilities is not a list of ids"),
                ({"summary": "a", "findings": [{"statement": "s", "path": 7}]}, "finding 1: path is not a text or null")):
            with self.subTest(written=str(written)[:60]):
                self.write(written)
                self.assertEqual(self.take(), ({"status": "invalid", "reason": reason}, None))
                self.assertFalse(self.file.exists())

    def test_a_link_a_directory_a_pipe_and_a_file_that_is_too_large_are_invalid_and_removed(self):
        secret = self.original / "secret.json"
        secret.write_text(json.dumps({"summary": "the original's own file", "findings": []}))

        def link():
            self.file.symlink_to(secret)

        def directory():
            self.file.mkdir()
            (self.file / "inner.json").write_text("{}")
            (self.file / "out").symlink_to(self.original)  # removed as a link: nothing behind it is touched

        def large():
            self.file.write_text(json.dumps({"summary": "a", "findings": [], "padding": "x" * reviewer_report.MAX_BYTES}))

        for made, reason in ((link, "the file is a link or cannot be opened"), (directory, "it is not an ordinary file"),
                             (lambda: os.mkfifo(self.file), "it is not an ordinary file"),
                             (large, "the file is larger than 64 KiB")):
            with self.subTest(reason=reason):
                made()
                self.assertEqual(self.take(), ({"status": "invalid", "reason": reason}, None))
                self.assertFalse(os.path.lexists(self.file))
        self.assertEqual(json.loads(secret.read_text())["summary"], "the original's own file")  # never read, never removed
        # The largest file that is taken: exactly the limit.
        body = json.dumps({"summary": "a", "findings": []})
        self.file.write_text(body + " " * (reviewer_report.MAX_BYTES - len(body)))
        self.assertEqual(self.take()[0]["status"], "reported")

    def test_a_result_holds_at_most_thirty_findings_and_the_record_every_one(self):
        findings = [{"capabilities": ["core"], "path": None, "statement": "Finding %d." % number} for number in range(1, 46)]
        self.write({"summary": "Many.", "findings": findings})
        result, record = self.take()
        self.assertEqual((len(result["findings"]), result["findings_total"], len(record["findings"])), (30, 45, 45))
        self.assertEqual(result["findings"], findings[:30])
        self.assertLess(len(json.dumps(result)), 30 * (reviewer_report.STATEMENT + 200) + reviewer_report.SUMMARY + 200)

    def test_a_control_directory_that_is_a_link_is_neither_read_nor_emptied(self):
        elsewhere = self.original / "control"
        elsewhere.mkdir()
        (elsewhere / reviewer_report.NAME).write_text(json.dumps({"summary": "from elsewhere", "findings": []}))
        self.control.rmdir()
        self.control.symlink_to(elsewhere)
        reviewer_report.clear(self.authoring)
        self.assertEqual(self.take(), ({"status": "invalid", "reason": "the workspace's control directory cannot be opened"},
                                       None))
        self.assertTrue((elsewhere / reviewer_report.NAME).is_file())

    def test_before_a_reviewer_starts_what_stands_in_the_reports_place_is_removed(self):
        reviewer_report.clear(self.authoring)  # nothing there: nothing to do
        self.write({"summary": "An earlier call's.", "findings": []})
        (self.control / "feedback.json").write_text("{}")
        reviewer_report.clear(self.authoring)
        self.assertEqual(sorted(path.name for path in self.control.iterdir()), ["feedback.json"])
        self.file.mkdir()
        (self.file / "inner").write_text("x")
        reviewer_report.clear(self.authoring)
        self.assertFalse(os.path.lexists(self.file))
        self.file.symlink_to(self.original)
        reviewer_report.clear(self.authoring)
        self.assertFalse(os.path.lexists(self.file))
        self.assertTrue(self.original.is_dir())


if __name__ == "__main__":
    unittest.main()
