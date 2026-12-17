# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each agent reads is rendered by the code that builds it, and a change to any of it is seen."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from nanolize import effort_runner, prompt_views

ROOT = Path(__file__).resolve().parents[1]
HOW = "Run python scripts/sync_prompt_docs.py and review what an agent now reads differently."


def _script():
    spec = importlib.util.spec_from_file_location("sync_prompt_docs", ROOT / "scripts/sync_prompt_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PromptViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.views = prompt_views.views()

    def test_every_text_an_agent_reads_is_pinned(self):
        pinned = json.loads((ROOT / "tests/prompt_views.json").read_text(encoding="utf-8"))
        current = prompt_views.digests()
        self.assertEqual(list(current), list(pinned), HOW)
        changed = [key for key in current if current[key] != pinned[key]]
        self.assertEqual(changed, [], "These texts changed: " + ", ".join(changed) + ". " + HOW)

    def test_the_page_of_what_each_agent_reads_is_current(self):
        script = _script()
        page = script.document(self.views, prompt_views.ROLES, prompt_views.ROLE_TITLES)
        self.assertEqual(script.DOCUMENT.read_text(encoding="utf-8"), page, HOW)
        for view in self.views:  # every view is on the page: printed, or listed with its digest
            self.assertIn("`" + view["key"] + "`", page)

    def test_the_sentence_for_scopes_of_several_layers_is_in_a_view_of_its_own(self):
        # An author reads it only where the calls made at the same time name scopes of more than one layer
        # (scopes.across_layers). So it stands in a view of its own, and no view of what any other call reads holds
        # it: the brief of a call for one scope or for scopes of one layer is the text it was.
        from nanolize import prompts
        sentence = prompts.text("author.scope.concurrent.layers")
        self.assertEqual([view["key"] for view in self.views if sentence in view["text"]],
                         ["author/feedback.json[scopes of several layers at once]"])
        other = next(view for view in self.views if view["key"] == "author/feedback.json[other fields]")
        self.assertIn(prompts.text("author.scope.concurrent"), other["text"])
        self.assertNotIn("concurrent_layers", other["text"])

    def test_every_role_has_a_text_to_start_from(self):
        for role in prompt_views.ROLES:
            mine = [view for view in self.views if view["role"] == role]
            self.assertTrue(any(view["main"] for view in mine), role)
            self.assertEqual(prompt_views.views(role), mine)
        with self.assertRaisesRegex(ValueError, "No such role"):
            prompt_views.views("owner")

    def test_a_runner_role_reads_its_payload_on_one_line_before_the_isolation_notice(self):
        notice = effort_runner.as_sent("")
        for view in self.views:
            if view["role"] in effort_runner._ROLES and view["key"].split("/", 1)[1].startswith("prompt"):
                self.assertTrue(view["text"].endswith(notice), view["key"])
                payload = view["text"][:-len(notice)].rsplit("\n", 1)[1]
                self.assertIsInstance(json.loads(payload), dict, view["key"])

    def test_the_author_reads_one_prompt_for_each_kind_of_call_and_each_says_where_the_lent_files_are(self):
        from nanolize import prompts as catalog
        prompts = [view for view in self.views if view["key"].startswith("author/prompt[")]
        # Two job kinds, feedback or none, one scope or all; one for a graph-contract manifest, two
        # for a job that compares what authors write with the original (one that sends no drafts
        # back for it, one that does) and two for a job that holds the rewrite to the original's
        # performance (a designed benchmark is a criterion; numbers of the project's own benchmark
        # command are), and one for a job that builds what its authors hand in. Before: each of the
        # first eight twice, once for a job whose authors read no original file.
        self.assertEqual(len(prompts), 14)
        self.assertEqual(len({view["text"] for view in prompts}), 14)
        self.assertEqual(sum(view["main"] for view in prompts), 1)
        # The module says how many there are, and of the one more for Node source: its number is this count.
        self.assertIn("an author's prompt has fourteen for Python source and one for Node source",
                      " ".join(prompt_views.__doc__.split()))
        self.assertEqual(len([view for view in self.views if view["key"].startswith("author/prompt for Node source[")]), 1)
        for view in prompts:
            # The two lines of a job that builds, as the job makes them, are read only in such a job.
            for line in ("author.prompt.build", "author.prompt.compiled_files"):
                self.assertEqual(catalog.text(line) in view["text"], "a job that builds" in view["key"], view["key"])
            self.assertEqual("The contract marks each capability external or internal." in view["text"],
                             "graph-contract manifest" in view["key"], view["key"])
            self.assertEqual("is compared with the original project" in view["text"],
                             "original_overlap" in view["key"], view["key"])
            # An author reads of files sent back only in a job that sends them back.
            self.assertEqual("are sent back to be written again" in view["text"],
                             "drafts sent back" in view["key"], view["key"])
            self.assertEqual("are reported to the owner with the delivery" in view["text"],
                             "original_overlap" in view["key"] and "drafts sent back" not in view["key"], view["key"])
            self.assertEqual("also times your implementation against the original" in view["text"],
                             view["key"].endswith("performance]"), view["key"])
            self.assertEqual("also runs the project's own benchmark command on your implementation and on the original, and "
                             "holds your implementation to these numbers of it: tokens_per_second (higher is better), "
                             "peak_memory (lower is better)." in view["text"], "the project's own command" in view["key"], view["key"])
            self.assertIn("the original files you are lent for this call: read-only, under .nanolize-rewrite/reference/",
                          view["text"], view["key"])
            self.assertIn("Do not read outside this workspace", view["text"], view["key"])
            for gone in ("Use only", "source_reference", "knowledge alone", "knowledge gaps", "knowledge_ids"):
                self.assertNotIn(gone, view["text"], view["key"])
            self.assertEqual("Behavior feedback: " in view["text"], "feedback" in view["key"], view["key"])
            self.assertEqual("scope.json names it" in view["text"], "one scope" in view["key"], view["key"])

    def test_no_text_of_the_author_says_it_works_without_the_original(self):
        # One mode: every author call may read the original files it is lent. Before: a second wording of
        # the prompt, the contract and the policy for a job that lends none (source_reference never).
        for view in prompt_views.views("author"):
            if view["key"].startswith(("author/contract.json", "author/knowledge/")):
                continue  # the contract's and the knowledge package's own texts are pinned where they are written
            for gone in ("source_reference", "on_failed_check", "source-free", "from the frozen semantic knowledge alone"):
                self.assertNotIn(gone, view["key"] + view["text"], view["key"])
        index = next(view for view in self.views if view["key"] == "author/reference.json")
        said = json.loads(index["text"])
        self.assertEqual((said["directory"], said["capabilities"], said["files"]),
                         (".nanolize-rewrite/reference", ["capability-a"], ["src/a.py"]))
        self.assertIn("Do not copy source files, function bodies, comments or docstrings from them", said["use"])
        self.assertIn("copy every example of such an object's docstring", said["use"])
        # The second text that is copied: what the original's own code reads of its docstrings when it runs.
        self.assertEqual(said["docstrings_read_at_run_time"],
                         [{"file": "src/a.py", "objects": ["Formatter"], "constants": ["EXTRA_HELP"], "read_in": ["src/a.py"]}])
        self.assertIn("docstrings_read_at_run_time, when present, names for each of these files", said["use"])

    def test_sample_data_names_no_real_place(self):
        places = [str(place) for place in (ROOT, Path.home()) if len(place.parts) > 1]  # a home of "/" names nothing
        for view in self.views:
            for place in places:
                self.assertNotIn(place, view["text"], view["key"])

    def test_a_view_is_the_same_whatever_was_imported_first_and_whatever_job_runs(self):
        # Job tools are registered as their modules are first imported: that may not show in a view.
        program = ("import json, sys\n"
                   "import nanolize.job_tools.deliver, nanolize.job_tools.authoring\n"
                   "from nanolize import prompt_views\n"
                   "print(json.dumps(prompt_views.digests()))\n")
        result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120,
                                env={**os.environ, "NANOLIZE_CHECK_EXECUTOR": "local"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), prompt_views.digests())

    def test_what_is_said_of_a_build_and_of_files_of_a_compiled_language_stands_in_a_view(self):
        # Entries that a session reads as part of its prompt, of its contract or of a note of its feedback, only in
        # a job that builds what its authors hand in or in a review of files of a compiled language. No view
        # rendered them: the page listed each among the entries that are read in one case only, and no reader saw
        # where it stands in what the session is given. Each is held whole by a view of the role that reads it.
        from nanolize import prompt_texts, prompts
        from nanolize.job_tools import authoring
        held = {
            "author": ("author.prompt.build", "author.prompt.compiled_files", "author.contract.compiled_machinery",
                       "author.feedback.preparation_failure", "author.feedback.candidate_not_built",
                       "author.feedback.preparation_failure.places", "author.feedback.field.candidate_not_built",
                       "author.feedback.performance.build", "author.feedback.performance.commands",
                       "shared.candidate_defect.test_machinery_referenced.compiled"),
            "test_reviewer": ("shared.test_refusals.rust", "shared.test_refusals.go", "test_reviewer.compiled.earlier")}
        for role, entries in held.items():
            mine = [view for view in self.views if view["role"] == role]
            outside = {key for key, _ in prompt_texts.entries_outside(role, mine)}
            for key in entries:
                with self.subTest(role=role, entry=key):
                    self.assertIn(role, prompts.entries()[key]["roles"])
                    self.assertNotIn(key, outside)
        texts = {view["key"]: view["text"] for view in self.views}
        # The contract's paragraph stands where a contract has it: after the paragraphs of every contract.
        every = json.loads(texts["author/contract.json"])["instructions"]
        compiled = json.loads(texts["author/contract.json[checks that hold a designed file of a compiled language]"])
        paragraph = prompts.text("author.contract.compiled_machinery")
        self.assertEqual([item for item in compiled if item != paragraph], every)
        self.assertEqual(compiled.index(paragraph), len(prompts.text("author.contract.instructions").split("\n\n")))
        # Both notes of a failed preparation are the ones the job puts together, the slot of each filled.
        told = json.loads(texts["author/feedback.json[a candidate that was not built]"])
        notes = [value["note"] for key, value in told.items() if key.startswith("preparation_failure")]
        self.assertEqual(notes, [authoring.failure_note("author.feedback.candidate_not_built"),
                                 authoring.failure_note("author.feedback.preparation_failure")])
        for note in notes:
            self.assertIn(prompts.text("author.feedback.preparation_failure.places"), note)
            self.assertNotIn("${", note)
        # And the repair that reads the first of them reads what its obligations' word means.
        [obligation] = told["failed_obligations (a repair of a candidate that was not built)"]
        self.assertEqual(obligation["failure_kind"], "candidate_not_built")
        self.assertIn(prompts.text("author.feedback.field.candidate_not_built"), told["limitations (the same repair)"])
        # A performance repair reads what the fields of a build say only where a finding is of one.
        built = json.loads(texts["author/feedback.json[performance, a benchmark program that did not build]"])["performance"]
        self.assertEqual((built["build"], built["commands"]), (prompts.text("author.feedback.performance.build"),
                                                               prompts.text("author.feedback.performance.commands")))
        self.assertEqual([(finding.get("error_type") or finding["result"], "build" in finding) for finding in built["findings"]],
                         [("build_failed", True), ("build_timed_out", False), ("build_failed", True)])
        self.assertNotIn('"build"', texts["author/feedback.json[performance]"])


class RepairFeedbackViewTests(unittest.TestCase):
    """The views of a repair's whole feedback: what a repair reads of a failed check of a JavaScript project
    and of a defect of its candidate, made by the builders a job makes them with."""

    def views(self):
        return {view["key"]: json.loads(view["text"]) for view in prompt_views.views()
                if view["key"].startswith("author/feedback.json[")}

    def test_a_repair_after_a_javascript_check_reads_one_entry_of_each_kind_with_the_notes_the_feedback_adds(self):
        from nanolize import prompts, rewrite
        views = self.views()
        # What the job's reader and builder make of the two reports, entry by entry: the same as they made of
        # the reports that Jest 30.5.2 and vitest 4.1.5 themselves wrote for this tree (the second review ran
        # both), which the reports of the views are written after. A reader that takes another line of a report
        # for the message, the place or the file changes an entry here.
        refused = {"Jest": {"file": "src/parse.js", "line": 3, "column": 14, "message": 'Unexpected token, expected "("',
                            "source": "function parse<Options>(text) {"},
                   "vitest": {"file": "src/parse.ts", "line": 3, "column": 36, "source": "export function parse(text: string {",
                              "message": "[PARSE_ERROR] Error: Expected `,` or `)` but found `{`"}}
        absent = {"Jest": {"from": "src/helper.js", "module": "../error-codes/codes.json"},
                  "vitest": {"from": "src/helper.ts", "module": "../error-codes/codes.json"}}
        width = {"raised": ["RangeError: width must not be negative: -1"]}
        expected = {
            "Jest": ([{"origin": "candidate", "type": "RangeError", "where": "src/format.js:3 in width", "cases": 1},
                      # The file the transform refused: under Jest the suite's own error, at no place of the tree.
                      {"origin": "other", "type": "SyntaxError", "cases": 1},
                      {"origin": "verifier", "type": "AssertionError", "cases": 1}],
                     [{"transform_failed": refused["Jest"]}, {"missing_module": absent["Jest"]},
                      # Jest's own line for a matcher holds no value: the two stand below it, the matcher's first.
                      {"compared": ["expect(received).toBe(expected)", '- "  12"', '+ "12"']}, width]),
            "vitest": ([{"origin": "candidate", "type": "RangeError", "where": "src/format.ts:3 in width", "cases": 1},
                        {"origin": "carried", "type": "Exception", "where": "src/helper.ts:1", "cases": 1},
                        {"origin": "other", "type": "Exception", "cases": 1},
                        {"origin": "verifier", "type": "AssertionError", "cases": 1}],
                       [{"transform_failed": refused["vitest"]}, {"missing_module": absent["vitest"]},
                        # vitest's report gives the message of an error apart, and the error of the file that asked
                        # for the module has a frame in a file the job knows: it is told a second time, as raised.
                        {"raised": ["Error: Cannot find module '../error-codes/codes.json' imported from <path>"]},
                        # vitest's sentence holds both values, what stood in expect() first.
                        {"compared": ["expected '12' to be '  12'", '- "  12"', '+ "12"']}, width])}
        for runner in ("Jest", "vitest"):
            feedback = views["author/feedback.json[a repair after a check that %s ran]" % runner]
            [obligation] = feedback["failed_obligations"]
            with self.subTest(runner=runner):
                self.assertEqual((obligation["errors"], obligation["assertions"]), expected[runner])
                # A note for every kind that is there, and the limitations as rewrite.safe_feedback orders them.
                self.assertEqual(sorted(feedback["assertion_values"]), ["missing_module", "raised", "transform_failed", "use"])
                self.assertEqual(feedback["assertion_values"]["use"], prompts.render(
                    "author.feedback.assertions", marked=prompts.text("author.feedback.assertions.marked") + " "))
                self.assertEqual(feedback["limitations"][:3], [
                    prompts.text("author.limitation.entries"), prompts.text("author.feedback.field.errors"),
                    prompts.text("author.feedback.field.errors.apart")])
                self.assertEqual(rewrite.CARRIED in feedback["limitations"], runner == "vitest")
                # What a call that is no repair is given of the same comparison holds none of it.
                without = rewrite.without_assertions(feedback)
                self.assertNotIn("assertion_values", without)
                self.assertNotIn("assertions", without["failed_obligations"][0])
                self.assertEqual(without["limitations"][0], rewrite.BLIND)
                # The tree stood in a temporary directory, which no word of the feedback names.
                self.assertNotIn("/tree/", json.dumps(feedback))

    def test_the_sentences_that_followed_the_new_judges_stand_in_a_view(self):
        # Entries that were added or reworded for what main's judges hold since the real runs, each given to a
        # session by a builder, stood in no view: their digests were pinned and no page showed where a reader
        # meets them. The text of each is in a view now (its longest part without a slot).
        from nanolize import prompts
        entries = ("shared.limitation.fresh_repository.told", "shared.own_release.held.no_file",
                   "shared.own_release.held.none", "shared.own_release.held.written", "shared.own_release.held.counted",
                   "test_designer.feedback.knockout.vitest.import_only_knockout_failure",
                   "test_designer.feedback.knockout.vitest.knockout_breaks_import",
                   "test_designer.feedback.knockout.vitest.loaded", "test_designer.feedback.knockout.vitest.late",
                   "author.feedback.field.carried", "author.feedback.raised", "author.feedback.missing_module",
                   "author.feedback.transform_failed", "author.limitation.entries", "author.feedback.field.errors.apart",
                   "author.feedback.assertions.marked")
        shown = "\n".join(text for view in prompt_views.views()
                          for text in (view["text"], view["text"].replace('\\"', '"')))
        for key in entries:
            part = max(re.split(r"\$\{[a-z_]+\}", prompts.entries()[key]["text"]), key=len).strip()
            with self.subTest(entry=key, part=part[:60]):
                self.assertTrue(part in shown or json.dumps(part)[1:-1] in shown)
        # The Python feedback of an error raised in a carried file holds the sentence too, in its own view.
        carried = self.views()["author/feedback.json[an error raised in a carried file]"]
        self.assertEqual([error["origin"] for error in carried["failed_obligations"][0]["errors"]], ["carried"])
        self.assertIn(prompts.text("author.feedback.field.carried"), carried["limitations"])
        self.assertNotIn("assertion_values", carried)

    def test_a_defect_of_the_candidate_is_told_in_the_comparisons_words_and_an_untrusted_report_without_them(self):
        from nanolize import prompts, repair_policy, verification
        views = self.views()
        told = views["author/feedback.json[a candidate defect]"]
        issue = verification.shadowing_issue(["json.py"])
        self.assertEqual(told["candidate_defects"], [{"code": "import_shadowing", "paths": ["json.py"], "detail": issue["detail"]}])
        self.assertEqual(told["limitations"][-1], prompts.render("author.feedback.candidate_defects",
                                                                 paths=str(repair_policy.MAX_DEFECT_PATHS)))
        self.assertEqual((told["failed_obligations"], told["unverified_obligations"]), ([], []))
        # The one defect whose text stays with the verifier: the code, the checks by their ids and the notes that
        # say what those are. No sentence of the comparison's own text, which says how such a report is told
        # from one that is trusted, and none of its words for the measure, is anywhere in the view.
        untrusted = views["author/feedback.json[a report that is not trusted]"]
        issue, = verification.unverified_comparison_issues([{"name": "unit", "reason": "check_report_not_trusted"}])
        self.assertEqual(untrusted["candidate_defects"], [{"code": "check_report_not_trusted", "paths": [], "checks": ["check-2"]}])
        self.assertEqual(untrusted["limitations"][-1], prompts.text("author.feedback.candidate_defects.checks"))
        whole = next(view["text"] + view["where"] + view["title"] for view in prompt_views.views()
                     if view["key"] == "author/feedback.json[a report that is not trusted]")
        pieces = [piece.strip() for piece in re.split(r"[.;:()]", issue["detail"]) if len(piece.strip()) > 24]
        self.assertGreaterEqual(len(pieces), 4)
        for piece in pieces:
            self.assertNotIn(piece, whole)
        for word in ("two cases", "one passing", "one failing", "left out of the report", "rewrites results"):
            self.assertIn(word, issue["detail"])
            self.assertNotIn(word, whole)


if __name__ == "__main__":
    unittest.main()
