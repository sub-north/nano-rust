# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The texts an agent reads that live in the code: each has a declared reader, each is found, and a change is seen."""

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import cli, prompt_text_readers, prompt_texts, prompts

ROOT = Path(__file__).resolve().parents[1]
HOW = "Run python scripts/sync_prompt_docs.py and review what an agent now reads differently."
SENTENCE = "Write what a test needs into a temporary directory, never into the working directory."


def run_cli(*arguments):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(arguments))
    return code, out.getvalue(), err.getvalue()


def _script():
    spec = importlib.util.spec_from_file_location("sync_prompt_docs", ROOT / "scripts/sync_prompt_docs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def classified(sources, readers=None):
    """What the list makes of these files: ``{file: source}`` and a table like prompt_text_readers.READERS."""
    return prompt_texts.classify(
        *prompt_texts.scan((file, textwrap.dedent(source)) for file, source in sources.items()), readers or {})


def rows(source, readers=None, file="sample.py"):
    return classified({file: source}, {file: readers} if readers else None)[0]


class FindingTests(unittest.TestCase):
    """How a file's texts are found and what decides who reads them, over small sources."""

    def test_a_text_is_the_whole_expression_the_code_joins_and_a_docstring_is_none(self):
        found = rows('''
            """A module's docstring of more than forty characters is documentation."""

            def refuse(name, late):
                """A function's docstring of more than forty characters is documentation too."""
                reason = ("The file " + name + " writes outside its temporary directory"
                          + (" after the run ended" if late else " while it ran") + ".")
                other = f"The case {name.title} left {len(name)} files behind in the working directory."
                third = "The benchmark %s took longer than the %d seconds a run may take." % (name, 5)
                return reason, other, third
            ''')
        self.assertEqual([(row["line"], row["name"], row["text"]) for row in found], [
            (6, "refuse", "The file {name} writes outside its temporary directory[ after the run ended |  while it ran]."),
            (8, "refuse", "The case {name.title} left {…} files behind in the working directory."),
            (9, "refuse", "The benchmark %s took longer than the %d seconds a run may take."),
        ])
        # The size that decides whether a text is looked at counts the literal characters alone.
        self.assertEqual(found[0]["characters"], len("The file  writes outside its temporary directory after the run ended"
                                                     " while it ran."))

    def test_what_a_text_is_decides_before_its_place(self):
        source = '''
            import re
            PATTERN = re.compile(r"^(?P<name>[a-z_]+) is not a name of the contract's list$")

            def check(parser, ex, job):
                parser.add_argument("--all", help="Also print the long texts that are otherwise only named")
                ex._event(job, "freeze", "The baseline of the retained checks was captured and frozen")
                if not job:
                    raise ValueError("A job directory is needed before anything can be frozen at all")
                return RuntimeError("The runner left without writing any of the files it was asked for")
            '''
        self.assertEqual([(row["kind"], row["roles"]) for row in rows(source)],
                         [("code", ()), ("people", ()), ("status", ()), ("error", ()), ("error", ())])
        # A place's declaration does not turn them into something else.
        self.assertEqual([row["kind"] for row in rows(source, {"check": "controller note", "PATTERN": "host note"})],
                         ["code", "people", "status", "error", "error"])

    def test_a_job_tool_and_an_mcp_tool_are_known_by_their_form(self):
        tool = '''
            @tool("measure", "verify", "Measure the current candidate against the original, once, on every benchmark.")
            def measure(ex, job):
                raise Refused("The candidate has not been verified yet: run verify before measuring it")
            '''
        self.assertEqual([(row["kind"], row["roles"]) for row in rows(tool, file="job_tools/measure.py")],
                         [("job-tool summary", ("host",)), ("refusal", ("controller", "host"))])
        # The same two forms outside the job tools are an exception's message and a text nothing decides.
        self.assertEqual([row["kind"] for row in rows(tool, file="measure.py")], [None, "error"])
        server = '''
            @server.tool(annotations=READ_ONLY, structured_output=True)
            def inspect_repository(path):
                """Inspect a repository without importing or running it.

                Returns what was found and nothing else."""
                return _invoke(path)

            def _invoke(path):
                """Call the operation behind a tool; a docstring of a helper is nobody's description."""
            '''
        found = rows(server, file="mcp_server.py")
        self.assertEqual([(row["name"], row["kind"], row["roles"], row["line"]) for row in found],
                         [("inspect_repository", "tool description", ("host",), 4)])
        self.assertEqual(found[0]["text"], "Inspect a repository without importing or running it.\n\n"
                                           "Returns what was found and nothing else.")

    def test_a_rule_of_form_names_exactly_the_calls_it_is_about(self):
        # Each of these looks like a form that is decided unseen and is not one: it must be declared.
        found = rows('''
            def describe(schema, journal, registry):
                schema.field("limit", description="How many records one answer may hold before it is cut off")
                journal._note("The owner asked for the delivery to be held until the review is over")
                registry.tool("name", "stage", "A summary of a tool that is no job tool and is registered elsewhere")
            ''')
        self.assertEqual([row["kind"] for row in found], [None, None, None])

    def test_a_text_in_a_place_nothing_declares_is_refused_until_somebody_says_who_reads_it(self):
        source = {"design.py": '''
            def feedback(file):
                return {"reason": "''' + SENTENCE + '''"}
            '''}
        found = prompt_texts.problems(classified(source))
        self.assertEqual(len(found), 1)
        self.assertIn("A text of " + str(len(SENTENCE)) + " characters has no declared reader: design.py line 3 in "
                      "feedback under the key reason", found[0])
        self.assertIn("Say in src/nanolize/prompt_text_readers.py who reads it", found[0])
        declared = classified(source, {"design.py": {"feedback": "test_designer refusal"}})
        self.assertEqual(prompt_texts.problems(declared), [])
        self.assertEqual([(row["kind"], row["roles"], row["rule"]) for row in declared[0]],
                         [("refusal", ("test_designer",), "declared: design.py feedback")])

    def test_the_most_specific_declaration_decides(self):
        source = '''
            class Gate:
                def reasons(self, late):
                    def inner():
                        return "An inner function's text takes the declaration of the function around it."
                    try:
                        raise ValueError("The draft names a file outside the workspace it was given to write in")
                    except ValueError as error:
                        refused = str(error)
                    return {"note": "A note on how the result is read, given beside the reasons of a refusal.",
                            "detail": "What happened, in a sentence that only reports and tells nobody what to do.",
                            "other": "A sentence under a key that has no declaration of its own in the table."}

            def elsewhere():
                return "A sentence of a function that only the declaration of the whole file covers."
            '''
        table = {"*": "status", "Gate": "people", "Gate.reasons": "test_designer feedback",
                 "Gate.reasons:note": "test_designer,test_reviewer note", "Gate.reasons:detail": "status",
                 "Gate.reasons|The draft names a file": "author refusal"}
        found, unused = classified({"gate.py": source}, {"gate.py": table})
        self.assertEqual([(row["kind"], row["roles"], row["rule"].rpartition(" gate.py ")[2]) for row in found], [
            ("feedback", ("test_designer",), "Gate.reasons"),  # the function around it
            ("refusal", ("author",), "Gate.reasons|The draft names a file"),  # first words, before "an exception"
            ("note", ("test_designer", "test_reviewer"), "Gate.reasons:note"),
            ("status", (), "Gate.reasons:detail"),
            ("feedback", ("test_designer",), "Gate.reasons"),
            ("status", (), "*"),
        ])
        self.assertEqual(unused, [("gate.py", "Gate", "people")])

    def test_a_declaration_that_matches_no_text_or_names_no_role_is_a_problem(self):
        source = {"gate.py": '''
            def reasons():
                return "A sentence that somebody is given, long enough to be looked at by the list."
            '''}
        for declaration in ("owner note", "author", "author advice", "author,owner note"):
            found = prompt_texts.problems(classified(source, {"gate.py": {"reasons": declaration}}))
            self.assertEqual(len(found), 1, declaration)
            self.assertIn("The declaration of gate.py reasons in src/nanolize/prompt_text_readers.py names no kind or "
                          "no role of the list (gate.py line 3)", found[0])
        found = prompt_texts.problems(classified(source, {"gate.py": {"reasons": "status", "gone": "status"},
                                                          "gone.py": {"*": "people"}}))
        self.assertEqual(found, [
            "The declaration of gate.py gone in src/nanolize/prompt_text_readers.py (status) matches no text any more: "
            "drop this row",
            "The declaration of gone.py * in src/nanolize/prompt_text_readers.py (people) matches no text any more: "
            "drop this row"])

    def test_a_row_that_listed_a_text_is_not_told_to_be_dropped_when_the_text_is_reworded(self):
        # Review finding 2. A caught message that is handed to a controller is declared by its first words. Before,
        # rewording it left one problem, "drop this row"; following it ended with no problem and the text, which
        # is still sent, in no list and no digest.
        source = '''
            def parse(answer):
                try:
                    if not answer:
                        raise ValueError("arguments_json must encode one JSON object, and nothing beside it")
                    if len(answer) > 9:
                        raise ValueError("The answer is longer than a round of this job may be, so it is not read")
                except ValueError as error:
                    return {"errors": [str(error)]}
            '''
        table = {"parse|arguments_json must encode": "controller refusal"}
        self.assertEqual(prompt_texts.problems(classified({"controller.py": source}, {"controller.py": table})), [])
        reworded = source.replace("arguments_json must encode", "The field arguments_json has to encode")
        found, unused = classified({"controller.py": reworded}, {"controller.py": table})
        self.assertEqual([row["kind"] for row in found], ["error", "error"])  # taken for what it looks like
        said = prompt_texts.problems((found, unused))
        self.assertEqual(len(said), 1)
        self.assertTrue(said[0].startswith(
            "The declaration of controller.py parse|arguments_json must encode in src/nanolize/prompt_text_readers.py "
            "(controller refusal) matches no text any more. If its text still stands in the code, under other words, "
            "another key or another name, it is still handed to its reader: line 5 reads \"The field arguments_json "
            "has to encode one JSON object, and…\" and is taken for error; change the row so that it matches the text "
            "again. Drop the row only if the text left the code"), said[0])
        self.assertNotIn("drop this row", said[0])
        self.assertNotIn("line 7", said[0])  # the other message of the function shares no word with the row
        # The row follows the text: then nothing is wrong and the text is listed again.
        followed = classified({"controller.py": reworded},
                              {"controller.py": {"parse|The field arguments_json": "controller refusal"}})
        self.assertEqual(([row["kind"] for row in followed[0]], prompt_texts.problems(followed)),
                         (["refusal", "error"], []))

    def test_a_renamed_key_or_variable_does_not_take_a_text_out_of_the_list_unseen(self):
        source = '''
            def answer(tools, found):
                try:
                    raise ValueError(tools + " lies in a folder other accounts can write to, so it is not used")
                except ValueError as error:
                    return {"limitations": ["The index was built without the calls of a method on an object."],
                            "detail": "What happened, in a sentence that only reports and tells nobody anything."}
            '''
        table = {"answer": "status", "answer:limitations": "host note", "answer|{tools} lies in ": "host next step"}
        kinds = lambda text, readers: [row["kind"] for row in classified({"tool.py": text}, {"tool.py": readers})[0]]
        self.assertEqual(kinds(source, table), ["next step", "note", "status"])
        # A value the code puts in is a value under any name: the row need not follow a renamed variable.
        renamed = source.replace("tools", "programs")
        self.assertEqual(kinds(renamed, table), ["next step", "note", "status"])
        self.assertEqual(prompt_texts.problems(classified({"tool.py": renamed}, {"tool.py": table})), [])
        # A renamed key leaves the text to the row of its function; the row of the key says where the text is now.
        rekeyed = source.replace('"limitations"', '"limits"')
        self.assertEqual(kinds(rekeyed, table), ["next step", "status", "status"])
        said = prompt_texts.problems(classified({"tool.py": rekeyed}, {"tool.py": table}))
        self.assertEqual(len(said), 1)
        self.assertIn("tool.py answer:limitations in src/nanolize/prompt_text_readers.py (host note) matches no text any "
                      "more.", said[0])
        self.assertIn("line 6 under the key limits reads \"The index was built without the calls of a method on an "
                      "obj…\" and is taken for status; ", said[0])
        self.assertIn("change the row so that it matches the text again", said[0])

    def test_a_text_declared_by_its_first_words_is_listed_however_short_and_a_row_that_lists_nothing_is_said(self):
        # Review finding 6: two rows named a reader for messages of 27 and 36 characters and listed nothing.
        source = '''
            def query(selected, limit):
                if selected is None:
                    raise ValueError("Unknown selected capability")
                if limit > 9:
                    raise ValueError("Unbounded")
            '''
        found, unused = classified({"knowledge.py": source}, {"knowledge.py": {
            "query|Unknown selected capability": "controller,host refusal", "query|Unbounded": "controller,host refusal"}})
        self.assertEqual([(row["text"], row["kind"], row["roles"]) for row in found],
                         [("Unknown selected capability", "refusal", ("controller", "host"))])
        self.assertEqual(unused, [("knowledge.py", "query|Unbounded", "controller,host refusal")])
        self.assertIn("(controller,host refusal) matches no text any more.", prompt_texts.problems((found, unused))[0])

    def test_a_reader_that_is_not_known_is_said_and_not_guessed(self):
        found = rows('''
            def limits():
                return ["Tell whoever asked that the figures of a stopped run are not comparable with a whole one."]
            ''', {"limits": "unknown note"})
        self.assertEqual([(row["kind"], row["roles"]) for row in found], [("note", ())])
        self.assertEqual(prompt_texts.problems((found, [])), [])

    def test_a_short_sentence_counts_where_a_rule_lists_it_for_a_reader(self):
        source = '''
            REASONS = {
                "no_assertion": "The file asserts nothing.",
                "private_name": "The file uses a name that begins with an underscore and is not on the contract's list.",
                "label": "no_assertion",
            }
            LABELS = {"queued": "Waiting for its turn."}

            def note():
                return "A short remark."
            '''
        found = rows(source, {"REASONS": "test_designer refusal", "LABELS": "status", "note": "test_designer note"})
        self.assertEqual([(row["key"], row["kind"], row["text"]) for row in found], [
            ("no_assertion", "refusal", "The file asserts nothing."),
            ("private_name", "refusal", "The file uses a name that begins with an underscore and is not on the "
                                        "contract's list."),
            (None, "note", "A short remark.")])  # in a function too: review finding 5 (145 such sentences were dropped)
        # A word without a space is a name, and a short sentence that is listed for nobody is not looked at; so
        # a row for it alone matches nothing.
        self.assertEqual([item[:2] for item in classified({"sample.py": source}, {"sample.py": {
            "REASONS": "test_designer refusal", "LABELS": "status", "note": "test_designer note"}})[1]],
            [("sample.py", "LABELS")])
        self.assertEqual([row["text"][:9] for row in rows(source, {"*": "test_designer refusal"})],
                         ["The file ", "The file ", "Waiting f", "A short r"])
        # Not declared at all, only the text of forty characters is asked for a reader.
        self.assertEqual([(row["key"], row["kind"]) for row in rows(source)], [("private_name", None)])
        # A job tool's refusal is listed by its form however short it is.
        self.assertEqual([(row["text"], row["kind"]) for row in rows(
            'def measure():\n    raise Refused("Run capture_baseline first")\n', file="job_tools/measure.py")],
            [("Run capture_baseline first", "refusal")])

    def test_a_module_handed_over_whole_is_listed_as_a_program_beside_its_texts(self):
        source = '''
            """Check a design file without running it."""

            def main():
                print("The file has no test function: write at least one function whose name begins with test_.")
            '''
        found = rows(source, {"<source>": "test_designer program", "main": "test_designer refusal"}, file="check.py")
        self.assertEqual([(row["name"], row["kind"], row["line"]) for row in found],
                         [("<source>", "program", 1), ("main", "refusal", 5)])
        self.assertEqual(found[0]["text"], textwrap.dedent(source))

    def test_the_strings_of_a_json_file_are_texts_under_the_path_of_their_keys(self):
        source = json.dumps({"stages": [{"id": "freeze", "condition": "Only after the owner chose what is kept and "
                                                                      "what is left out."}],
                             "title": "Short."}, indent=1)
        found = classified({"assets/stages.json": source}, {"assets/stages.json": {"stages:condition": "host prompt part"}})[0]
        self.assertEqual([(row["name"], row["key"], row["kind"], row["roles"], row["line"]) for row in found],
                         [("stages", "condition", "prompt part", ("host",), 5)])

    def test_first_sentence(self):
        self.assertEqual(prompt_texts.first_sentence("Run it again.\n\nThen read   what it wrote. And more."),
                         "Run it again. Then read what it wrote.")
        self.assertEqual(prompt_texts.first_sentence("A sentence that is long enough to stand alone. Another."),
                         "A sentence that is long enough to stand alone.")
        self.assertEqual(prompt_texts.first_sentence("word " * 50, 30), "word word word word word word…")


class SampleListTests(unittest.TestCase):
    """The list, its digests, the search and the command over a small package in the installed one's place."""

    SOURCES = {
        "gate.py": '''
            REASONS = {"outside": "''' + SENTENCE + '''"}

            def explain(name):
                return {"next_step": "Move the file " + name + " into the directory of its leaf and run the design again.",
                        "detail": "The gate looked at every file of the design and refused the ones it names."}
            ''',
        "judge_notes.py": '''
            def notes():
                return ["A check that left before its end did not pass; say so in the grade you give."]

            def lost():
                raise ValueError("The submission holds no file the checks of this task could be run on")
            ''',
    }
    READERS = {"gate.py": {"REASONS": "test_designer,test_reviewer refusal", "explain:next_step": "test_designer next step",
                           "explain": "status"},
               "judge_notes.py": {"notes": "unknown note"}}

    def package(self, sources=None, readers=None):
        scanned = prompt_texts.scan((file, textwrap.dedent(source)) for file, source in (sources or self.SOURCES).items())
        for patcher in (patch.object(prompt_texts, "_SCANNED", scanned),
                        patch.dict(prompt_text_readers.READERS, readers or self.READERS, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_role_is_listed_its_texts_with_file_and_line(self):
        self.package()
        self.assertEqual([(row["file"], row["line"], row["name"], row["key"], row["kind"], row["roles"])
                          for row in prompt_texts.texts("test_designer")],
                         [("gate.py", 2, "REASONS", "outside", "refusal", ("test_designer", "test_reviewer")),
                          ("gate.py", 5, "explain", "next_step", "next step", ("test_designer",))])
        self.assertEqual([row["text"] for row in prompt_texts.texts("test_reviewer")], [SENTENCE])
        self.assertEqual([row["file"] for row in prompt_texts.texts(prompt_texts.UNKNOWN)], ["judge_notes.py"])
        self.assertEqual(prompt_texts.texts("author"), [])
        self.assertEqual(len(prompt_texts.texts()), 3)  # every listed text; the status and the error are not
        self.assertEqual([row["kind"] for row in prompt_texts.every()], ["refusal", "next step", "status", "note", "error"])
        with self.assertRaisesRegex(ValueError, "No such role: owner"):
            prompt_texts.texts("owner")

    def test_a_digest_sees_every_byte_and_new_text_of_a_role_and_not_where_a_text_stands(self):
        self.package()
        pinned = prompt_texts.digests()
        self.assertEqual({role: item["texts"] for role, item in pinned.items()},
                         {"test_designer": 2, "test_reviewer": 1, "unknown": 1})
        moved = {file: "\n\n# A comment above.\n" + textwrap.dedent(source) for file, source in self.SOURCES.items()}
        moved["gate.py"] = moved["gate.py"].replace("\ndef explain", "\ndef other():\n    return 1\n\n\ndef explain")
        self.package(moved)
        self.assertNotEqual(prompt_texts.texts("test_designer")[0]["line"], 2)
        self.assertEqual(prompt_texts.digests(), pinned)
        self.package({**self.SOURCES, "gate.py": self.SOURCES["gate.py"].replace("never into", "not into")})
        changed = prompt_texts.digests()
        self.assertEqual([role for role in pinned if changed[role] != pinned[role]], ["test_designer", "test_reviewer"])
        self.package({**self.SOURCES, "gate.py": self.SOURCES["gate.py"] + '''
            def more():
                return "One more sentence that the declaration of the whole file gives to the designer."
            '''}, {**self.READERS, "gate.py": {**self.READERS["gate.py"], "more": "test_designer note"}})
        self.assertEqual(prompt_texts.digests()["test_designer"]["texts"], 3)
        self.assertNotEqual(prompt_texts.digests()["test_designer"]["sha256"], pinned["test_designer"]["sha256"])

    def test_a_text_that_left_the_code_is_listed_no_more_and_its_declaration_is_to_be_dropped(self):
        # A text that moves into the catalog is an entry from then on. The list is made from the source, so it
        # cannot show the text a second time; the row that declared it is refused until somebody drops it.
        moved = {**self.SOURCES, "gate.py": '''
            REASONS = {"outside": prompts.text("test_designer.refusal.writes_outside_its_directory")}
            '''}
        self.package(moved)
        self.assertEqual(prompt_texts.texts("test_designer"), [])
        self.assertEqual(prompt_texts.texts("test_reviewer"), [])
        said = prompt_texts.problems()
        self.assertEqual([item.partition(" in src/nanolize/prompt_text_readers.py ")[0] for item in said],
                         ["The declaration of gate.py " + place for place in ("REASONS", "explain", "explain:next_step")])
        # A row that listed nothing for a reader is dropped; one that did says when it may be.
        self.assertTrue(said[1].endswith("(status) matches no text any more: drop this row"), said[1])
        for item in (said[0], said[2]):
            self.assertTrue(item.endswith("change the row so that it matches the text again. Drop the row only if the "
                                          "text left the code (it is an entry of the catalog now, or nothing says it "
                                          "any more)"), item)
        code, out, _ = run_cli("prompts", "check")
        self.assertEqual((code, out.count("matches no text any more")), (1, 3))
        # The id the code now names is no text: nobody has to declare it.
        self.assertEqual([row["kind"] for row in prompt_texts.every() if row["file"] == "gate.py"], ["code"])

    def test_check_names_a_text_nobody_declared(self):
        self.package(readers={"gate.py": self.READERS["gate.py"]})
        code, out, _ = run_cli("prompts", "check")
        self.assertEqual(code, 1)
        self.assertIn("has no declared reader: judge_notes.py line 3 in notes", out)
        code, out, _ = run_cli("prompts", "check", "--json")
        self.assertEqual((code, json.loads(out)["status"], len(json.loads(out)["problems"])), (1, "failed", 1))
        self.package()
        code, out, _ = run_cli("prompts", "check")
        self.assertEqual(code, 0, out)
        self.assertIn("Every text in the code has a declared reader: 3 are listed for a role.", out)

    def test_show_lists_after_a_roles_views_the_texts_the_code_gives_it(self):
        self.package()
        code, out, _ = run_cli("prompts", "show", "test_reviewer")
        self.assertEqual(code, 0)
        views, _, listed = out.partition("=== test_reviewer: texts in code ===\n")
        self.assertIn("=== test_reviewer/prompt ===", views)
        self.assertTrue(listed.startswith("1 texts that stand in the code"), listed)
        self.assertIn("refusal (1): why a file, a draft, a call or an action was refused\n\n"
                      "  gate.py:2  REASONS[outside]  (" + str(len(SENTENCE)) + " characters, also read by test_designer)\n"
                      "      " + SENTENCE + "\n", listed)
        code, out, _ = run_cli("prompts", "show", "test_designer")
        listed = out.partition("=== test_designer: texts in code ===\n")[2]
        step = "Move the file {name} into the directory of its leaf and run the design again."
        self.assertIn("  gate.py:5  explain[next_step]  (" + str(len(step)) + " characters)\n      " + step + "\n", listed)
        self.assertNotIn("The gate looked at every file", listed)  # a status is listed for nobody
        code, out, _ = run_cli("prompts", "show", "unknown")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("=== texts in code whose reader is not known ===\n1 texts"), out)
        self.assertIn("  judge_notes.py:3  notes  (", out)
        code, out, _ = run_cli("prompts", "show", "solver")
        self.assertIn("=== solver: texts in code ===\n0 texts that stand in the code", out)

    def test_an_entry_no_view_holds_is_listed_for_the_role_that_reads_it(self):
        mine = {key: entry for key, entry in prompts.entries().items() if "solver" in entry["roles"]}
        self.assertGreater(len(mine), 1)
        self.assertEqual([key for key, _ in prompt_texts.entries_outside("solver", [])], list(mine))
        # Held as written, with its slots filled, or as a JSON string holds it; and only whole.
        key, entry = next((key, entry) for key, entry in mine.items() if "\n" in entry["text"])
        others = [name for name in mine if name != key]
        filled = re.sub(r"\$\{[A-Za-z0-9_]+\}", "a value", entry["text"])
        for held in (filled, "Before.\n" + json.dumps({"prompt": filled}) + "\nAfter."):
            self.assertEqual([name for name, _ in prompt_texts.entries_outside("solver", [{"text": held}])], others)
        self.assertEqual([name for name, _ in prompt_texts.entries_outside("solver", [{"text": filled.split("\n")[0]}])],
                         list(mine))
        from nanolize import prompt_views
        for role in prompts.ROLES:
            outside = prompt_texts.entries_outside(role, prompt_views.views(role))
            code, out, _ = run_cli("prompts", "show", role)
            section = out.partition("=== " + role + ": entries of the catalog no view above holds ===\n")[2]
            section = section.partition("=== " + role + ": texts in code ===")[0]
            self.assertEqual(bool(section), bool(outside), role)
            for key, entry in outside:
                self.assertIn("  " + key + "  (" + str(len(entry["text"])) + " characters)  " + entry["title"] + "\n      "
                              + prompt_texts.first_sentence(entry["text"]) + "\n", section)
                self.assertNotIn(entry["text"], "".join(view["text"] for view in prompt_views.views(role)))
            if outside:
                self.assertTrue(section.startswith(str(len(outside)) + " entries this role reads in a case"), role)
                code, out, _ = run_cli("prompts", "show", "--all", role)
                self.assertIn("\n      " + "\n      ".join(outside[0][1]["text"].split("\n")) + "\n", out)

    def test_a_role_that_does_not_exist_is_answered_with_the_roles(self):
        # Review finding 10: before, "No entry has the id test-designer; nanolize prompts list names the entries".
        for target in ("test-designer", "nosuchrole"):
            code, _, err = run_cli("prompts", "show", target)
            self.assertEqual(code, 2)
            self.assertIn("No role is called " + target + ": the roles are author, controller,", err)
            self.assertIn("test_designer, test_reviewer, review_chat, host (and unknown, for the texts of the code whose "
                          "reader is not known)", err)
        code, _, err = run_cli("prompts", "show", "judge.none")
        self.assertIn("No entry has the id judge.none", err)

    def test_show_all_prints_a_text_in_full_and_a_program_by_its_file(self):
        long = "The first sentence of a long note. " + "A further sentence of the same note. " * 6
        program = '"""A program."""\nprint("ok")\n'
        self.package({"notes.py": 'NOTE = (\n    "' + long + '")\n', "check.py": program},
                     {"notes.py": {"NOTE": "solver note"}, "check.py": {"<source>": "solver program"}})
        code, out, _ = run_cli("prompts", "show", "solver")
        listed = out.partition("=== solver: texts in code ===\n")[2]
        self.assertIn("Each with its first sentence; --all prints them in full.", listed)
        self.assertIn("  notes.py:2  NOTE  (" + str(len(long)) + " characters)\n      The first sentence of a long note.\n", listed)
        self.assertNotIn("A further sentence", listed)
        self.assertIn("  check.py:1  <source>  (" + str(len(program)) + " characters)\n"
                      "      The file's whole source, as the package holds it.\n", listed)
        code, out, _ = run_cli("prompts", "show", "--all", "solver")
        listed = out.partition("=== solver: texts in code ===\n")[2]
        self.assertIn("      " + long + "\n", listed)
        self.assertNotIn('print("ok")', listed)

    def test_find_prints_reader_place_and_sentence_from_the_catalog_the_code_and_the_skills(self):
        self.package()
        with tempfile.TemporaryDirectory() as directory:
            skill = Path(directory) / "run" / "SKILL.md"
            skill.parent.mkdir()
            skill.write_text("# Run\n\nFirst line.\nKeep the Temporary Directory of a design until its review is over. "
                             "Then remove it.\n", encoding="utf-8")
            code, out, _ = run_cli("prompts", "find", "temporary directory", "--skills", directory)
            self.assertEqual(code, 0)
            self.assertIn("test_designer, test_reviewer | gate.py:2 REASONS[outside] (refusal)\n    " + SENTENCE + "\n", out)
            self.assertIn("host | skills/run/SKILL.md:4\n    Keep the Temporary Directory of a design until its review "
                          "is over.\n", out)
            self.assertNotIn("Then remove it", out)  # the sentence that holds the word, not its line
            self.assertTrue(out.rstrip("\n").endswith(" places in the catalog, the texts in code, the skills."), out[-200:])
            self.assertNotIn(directory, out)
            code, out, _ = run_cli("prompts", "find", "--json", "temporary directory", "--skills", directory)
            answer = json.loads(out)
            self.assertEqual((code, answer["word"], answer["searched"]),
                             (0, "temporary directory", ["the catalog", "the texts in code", "the skills"]))
            self.assertIn({"reader": "host", "place": "skills/run/SKILL.md:4",
                           "sentence": "Keep the Temporary Directory of a design until its review is over."}, answer["found"])
        code, _, err = run_cli("prompts", "find", "word", "--skills", directory)
        self.assertEqual(code, 2)
        self.assertIn("No such skills folder", err)
        # An entry of the catalog is found under its id, with the roles that read it; a requirement of the policy too.
        key, entry = next(iter(prompts.entries().items()))
        words = entry["text"].split("\n")[0][:40]
        code, out, _ = run_cli("prompts", "find", words)
        self.assertEqual(code, 0)
        self.assertIn(", ".join(entry["roles"]) + " | prompts.json " + key + "\n    " + words, out)
        requirement = prompts.policy()["requirements"][0]
        code, out, _ = run_cli("prompts", "find", requirement["requirement"][:40])
        self.assertIn("author | prompts.json policy " + requirement["id"] + "\n", out)

    def test_find_looks_at_what_is_listed_for_no_role_only_when_asked(self):
        self.package()
        with patch.object(prompt_texts, "skills_directory", lambda: None):
            code, out, _ = run_cli("prompts", "find", "refused the ones it names")
            self.assertEqual(code, 1)
            self.assertEqual(out, "0 places in the catalog, the texts in code. The skills were not searched: this "
                                  "installation has no skills folder beside it (--skills DIR names one).\n")
            code, out, _ = run_cli("prompts", "find", "--all", "refused the ones it names")
            self.assertEqual(code, 0)
            self.assertIn("not listed | gate.py:6 explain[detail] (status)\n", out)
            code, out, _ = run_cli("prompts", "find", "--all", "no file the checks")
            self.assertIn("not listed | judge_notes.py:6 lost (error)\n", out)
            code, out, _ = run_cli("prompts", "find", "left before its end")
            self.assertIn("reader unknown | judge_notes.py:3 notes (note)\n", out)
            code, _, err = run_cli("prompts", "find", "  ")
            self.assertEqual(code, 2)
            self.assertIn("Give a word or a phrase", err)

    def test_find_names_the_line_of_a_sentence_in_a_program_and_in_a_tools_description(self):
        program = '"""A program."""\n\n\ndef main():\n    # Say why the needle was refused.\n    return 1\n'
        server = ('@server.tool(structured_output=True)\ndef inspect(path):\n    """Inspect a repository.\n\n'
                  '    The needle is on the third line of this description."""\n')
        self.package({"check.py": program, "mcp_server.py": server}, {"check.py": {"<source>": "solver program"}})
        found = {item["place"]: item["sentence"] for item in prompt_texts.search("needle")
                 if not item["place"].startswith("prompts.json")}
        self.assertEqual(found, {"check.py:5 <source> (program)": "def main(): Say why the needle was refused.",
                                 "mcp_server.py:5 inspect (tool description)":
                                     "The needle is on the third line of this description."})

    def test_find_sees_a_phrase_through_the_line_breaks_of_its_source(self):
        # A tool's description, a skill and the comments of a program are wrapped: a reader sees the words in a
        # row. Before, a phrase with a line break of the source inside it was found nowhere ("0 places").
        server = ('@server.tool(structured_output=True)\ndef capture(path):\n    """Capture a baseline.\n\n'
                  '    Commands may modify files or reach the network as the\n    current user of this machine. '
                  'Nothing else\n    is said here."""\n')
        program = ('"""A program."""\n\ndef main():\n    # The harness applies these rules to a file before\n'
                   '    # it runs it, and to nothing else.\n    return 1  # before it runs\n')
        self.package({"mcp_server.py": server, "check.py": program}, {"check.py": {"<source>": "solver program"}})
        with tempfile.TemporaryDirectory() as directory:
            skill = Path(directory) / "run"
            (skill / "agents").mkdir(parents=True)
            (skill / "SKILL.md").write_text("# Run\n\nThis skill starts a run. It\norchestrates the same tools as the\n"
                                            "other skill.\n\nA new paragraph of this machine.\n", encoding="utf-8")
            (skill / "agents" / "openai.yaml").write_text('interface:\n  default_prompt: "Start the run as the current '
                                                          'user asks."\n', encoding="utf-8")
            def found(*words):
                code, out, _ = run_cli("prompts", "find", "--json", *words, "--skills", directory)
                return code, [(item["reader"], item["place"], item["sentence"]) for item in json.loads(out)["found"]
                              if not item["place"].startswith("prompts.json")]
            self.assertEqual(found("as the current user"), (0, [
                ("host", "mcp_server.py:5 capture (tool description)",
                 "Commands may modify files or reach the network as the current user of this machine."),
                ("host", "skills/run/agents/openai.yaml:2", 'interface: default_prompt: "Start the run as the current user asks."'),
            ]))
            # The words of the phrase may be given with any white space between them, and in any letter case.
            self.assertEqual(found("It  ORCHESTRATES\nthe same")[1], [
                ("host", "skills/run/SKILL.md:3", "It orchestrates the same tools as the other skill.")])
            # A phrase that runs over the end of a sentence is shown with both; the line is where it begins.
            self.assertEqual(found("other skill. A new paragraph")[1], [
                ("host", "skills/run/SKILL.md:5",
                 "It orchestrates the same tools as the other skill. A new paragraph of this machine.")])
            self.assertEqual(found("else is said")[1], [("host", "mcp_server.py:6 capture (tool description)",
                                                         "Nothing else is said here.")])
            # A program's comment signs are no words; each line that holds the phrase is named.
            self.assertEqual([place for _, place, _ in found("before it runs")[1]],
                             ["check.py:4 <source> (program)", "check.py:6 <source> (program)"])

    def test_a_long_sentence_is_shown_around_the_word(self):
        self.package({"notes.py": 'NOTE = "' + "before " * 80 + "the needle " + "after " * 80 + '"\n'},
                     {"notes.py": {"NOTE": "solver note"}})
        found = [item for item in prompt_texts.search("needle") if item["place"].startswith("notes.py")]
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["sentence"].startswith("…") and found[0]["sentence"].endswith("…"))
        self.assertIn("before the needle after", found[0]["sentence"])
        self.assertLess(len(found[0]["sentence"]), 340)


class InstalledTextsTests(unittest.TestCase):
    """The package's own texts."""

    @classmethod
    def setUpClass(cls):
        cls.every = prompt_texts.every()
        cls.listed = prompt_texts.texts()

    def test_every_text_of_the_code_has_a_declared_reader(self):
        # What this can and cannot notice is said on the page docs/prompts.md, in its last section (HOW of
        # scripts/sync_prompt_docs.py).
        self.assertEqual(prompt_texts.problems(), [])
        for row in self.every:
            self.assertIn(row["kind"], prompt_texts.LISTED + prompt_texts.UNLISTED, row["file"])
            self.assertLessEqual(set(row["roles"]), set(prompts.ROLES), row["file"])

    def test_the_texts_of_every_role_and_every_entry_of_the_catalog_are_pinned(self):
        pinned = json.loads((ROOT / "tests/prompt_texts.json").read_text(encoding="utf-8"))
        current = prompt_texts.digests()
        self.assertEqual(list(current), list(pinned["texts"]), HOW)
        changed = [role for role in current if current[role] != pinned["texts"][role]]
        self.assertEqual(changed, [], "The texts in code of these roles changed: " + ", ".join(changed) + ". " + HOW)
        entries = prompt_texts.entry_digests()
        self.assertEqual(list(entries), list(pinned["entries"]), HOW)
        # Every entry, whether a view renders it or not.
        self.assertEqual(entries["all"]["entries"], len(prompts.entries()))
        changed = [role for role in entries if entries[role] != pinned["entries"][role]]
        self.assertEqual(changed, [], "Entries of the catalog changed that these roles read (all: any entry, or the "
                         "order of two): " + ", ".join(changed) + ". Where the catalog's text changed, the difference "
                         "of src/nanolize/prompts/prompts.json names the entries (a line written in another form shows "
                         "there too and changes no entry); where that difference shows no changed text, "
                         "tests/prompt_texts.json itself is stale, as after a merge that kept one side of it. " + HOW)
        self.assertEqual(_script().pins(), (ROOT / "tests/prompt_texts.json").read_text(encoding="utf-8"), HOW)

    def test_the_pin_of_the_entries_sees_a_byte_a_name_an_entry_more_or_less_and_the_order_of_two(self):
        entries, pinned, keys = prompts.entries(), prompt_texts.entry_digests(), list(prompts.entries())
        readers = lambda key: [role for role in pinned if role in (*entries[key]["roles"], "all")]
        shared = next((key for key in keys if len(entries[key]["roles"]) > 1), None)
        # Two neighbors no role reads both of: when they change places, each role's own list is as it was.
        at = next((at for at in range(len(keys) - 1)
                   if not set(entries[keys[at]]["roles"]) & set(entries[keys[at + 1]]["roles"])), None)
        self.assertIsNotNone(shared, "This test needs an entry of the catalog that two roles read, and there is none")
        self.assertIsNotNone(at, "This test needs two neighbors of the catalog that no role reads both of, and there "
                             "are none")
        one = keys[at]
        for mutated, seen in (
                ({**entries, shared: {**entries[shared], "text": entries[shared]["text"] + "."}}, readers(shared)),
                ({("renamed" if key == one else key): entry for key, entry in entries.items()}, readers(one)),
                ({**entries, "one.more": entries[one]}, readers(one)),
                ({key: entry for key, entry in entries.items() if key != one}, readers(one)),
                ({key: entries[key] for key in [*keys[:at], keys[at + 1], one, *keys[at + 2:]]}, ["all"]),
                ({**entries, "nobodys": {**entries[one], "roles": ["a_role_that_is_none"]}}, ["all"])):
            with patch.object(prompts, "entries", lambda: mutated):
                now = prompt_texts.entry_digests()
            self.assertEqual([role for role in pinned if pinned[role] != now.get(role)], seen)

    def test_each_kind_of_text_the_code_holds_is_listed_for_its_reader(self):
        kinds = {role: {row["kind"] for row in self.listed if role in row["roles"]} for role in prompts.ROLES}
        self.assertLessEqual({"tool description", "job-tool summary", "next step", "note"}, kinds["host"])
        self.assertLessEqual({"refusal", "note"}, kinds["controller"])
        self.assertLessEqual({"feedback", "refusal", "program"}, kinds["author"])
        self.assertLessEqual({"feedback", "refusal", "program"}, kinds["test_designer"])
        # Every job tool's summary is in the list; a failure names the tool and says what to do (review finding 8:
        # before, two numbers that differ).
        from nanolize import job_tools
        heads = [row["text"].partition("{")[0] for row in self.listed if row["kind"] == "job-tool summary"]
        for tool in job_tools.catalog():
            self.assertTrue(
                any(head and tool["summary"].startswith(head) for head in heads),
                "The summary of the job tool " + tool["name"] + " is not in the list of the texts in code. A summary is "
                "found by its form where it is written out as the third argument of tool(...), with "
                + str(prompt_texts.SHORT) + " characters or more; one that a constant holds or that code builds needs a "
                "row in src/nanolize/prompt_text_readers.py that declares it as: host job-tool summary")
        # And every MCP tool's description, under the tool's name, as the server gives it to a host.
        import inspect
        from nanolize.operations import operation_catalog
        described = {row["name"]: row["text"] for row in self.listed if row["kind"] == "tool description"}
        self.assertEqual(described, {tool["name"]: inspect.cleandoc(tool["description"] or "") for tool in operation_catalog()})

    def roles_of(self, file, begins, name=None):
        """The (kind, roles) of the texts of ``file`` that begin with these words, in ``name`` where one is given."""
        return [(row["kind"], row["roles"]) for row in self.every if row["file"] == file
                and row["text"].startswith(begins) and name in (None, row["name"])]

    def reworded(self, file, begins):
        """The roles whose digest changes when the text of ``file`` that begins with these words is changed."""
        found, whole = prompt_texts._scanned()
        self.assertIn(begins, whole[file])
        source = whole[file].replace(begins, "It is no longer so that " + begins, 1)
        changed = ([unit for unit in found if unit["file"] != file] + list(prompt_texts._python(file, source)),
                   {**whole, file: source})
        before = prompt_texts.digests()
        with patch.object(prompt_texts, "_SCANNED", changed):
            after = prompt_texts.digests()
        return {role for role in before if before[role] != after.get(role)}

    def test_a_sentence_a_conversion_writes_into_a_contract_is_listed_for_every_role_that_is_handed_it(self):
        # Review finding 3: listed for the author and the designer alone, so that the reviewer, who is given the
        # statements a file names (leaf_test_design._stated), was shown two adapter lines and nothing else.
        handed = {"author", "controller", "test_designer", "test_reviewer", "host"}
        sentences = [row for row in self.listed if row["kind"] == "contract sentence"
                     and row["file"] in ("es_contract.py", "graph_contract.py")]
        self.assertGreaterEqual(len(sentences), 8)
        for row in sentences:
            self.assertEqual(set(row["roles"]), handed, prompt_texts.place(row))
        self.assertEqual(self.reworded("es_contract.py", "The export %s of the file %r, under that name"), handed)
        self.assertLessEqual({prompt_texts.place(row) for row in sentences},
                             {prompt_texts.place(row) for row in prompt_texts.texts("test_reviewer")})

    def test_what_an_answer_tells_its_host_and_a_refusal_tells_whoever_reads_it_is_listed(self):
        # Review finding 4, and the rows it led to: each was in no list, so that changing it changed no digest.
        self.assertEqual(self.roles_of("doctor.py", "Review inventory warnings before freezing"),
                         [("next step", ("host",))] * 2)
        limitations = [row for row in self.every if row["file"] == "doctor.py" and row["key"] == "limitations"]
        self.assertEqual({(row["kind"], row["roles"]) for row in limitations}, {("note", ("host",))})
        self.assertEqual(self.reworded("doctor.py", limitations[0]["text"][:50]), {"host"})
        # Why an answer did not do what was asked is a refusal its host reads (the index is not bound, the tool
        # is unavailable); what a report found stays a status.
        for file, name in (("understanding.py", "_refused_by_sqlite"), ("codegraph_tool.py", "prepare_codegraph"),
                           ("codegraph_tool.py", "build_code_index")):
            kinds = {(row["kind"], row["roles"]) for row in self.every if row["file"] == file and row["name"] == name
                     and row["kind"] not in ("error", "code")}
            self.assertLessEqual({("refusal", ("host",))}, kinds, name)
            self.assertNotIn(("status", ()), kinds, name)
        # What a controller's answer or call is refused with stands in the decision's record and in the journal,
        # which a host reads (job_state): no refusal is the controller's alone.
        refused = [row for row in self.listed if row["kind"] == "refusal" and "controller" in row["roles"]]
        self.assertGreater(len(refused), 100)
        self.assertEqual([prompt_texts.place(row) for row in refused if "host" not in row["roles"]], [])
        self.assertEqual(self.reworded("strategies/controller.py", "arguments_json must encode"), {"controller", "host"})
        # A text nobody is given is in no list: the worker answers this class with a literal of its own.
        self.assertEqual(self.roles_of("execution.py", "the job's progress changed outside its steps", "ProgressChanged"),
                         [("status", ())])

    def test_a_short_message_and_a_message_that_is_passed_on_change_the_digest_of_who_reads_them(self):
        # Review finding 5: each of these reached its reader and stood in no list and no digest.
        self.assertEqual(self.reworded("leaf_test_design.py", "not in the external contract: "), {"test_designer"})
        self.assertEqual(self.roles_of("leaf_test_design.py", "the sentence names a test"), [("refusal", ("test_designer",))])
        self.assertEqual(self.roles_of("knowledge.py", "{name} contains an absolute location"),
                         [("refusal", ("test_designer",))])
        for begins in ("Cannot evaluate the candidate's ignore rules", "Cannot include generated files"):
            self.assertEqual(self.roles_of("rewrite.py", begins), [("refusal", ("author",))])
            self.assertEqual(self.reworded("rewrite.py", begins), {"author"})
        # Every refusal of a job tool is listed, the ones of a few words too, and every finding of the check
        # of an answer's form.
        short = [row for row in self.listed if row["file"].startswith("job_tools/") and row["rule"] == "what it is"
                 and row["kind"] == "refusal" and row["characters"] < prompt_texts.MIN]
        self.assertGreater(len(short), 10)
        self.assertEqual({row["roles"] for row in short}, {("controller", "host")})
        self.assertEqual(self.reworded("job_tools/freeze.py", "Run capture_baseline first"), {"controller", "host"})
        validated = [row for row in self.every if row["file"] == "effort_runner.py" and row["name"] == "_validate"
                     and row["text"].startswith("Result ")]
        self.assertGreaterEqual(len(validated), 10)
        self.assertEqual({(row["kind"], row["roles"]) for row in validated}, {("refusal", ("controller", "host"))})

    def test_an_event_that_tells_its_reader_what_to_do_is_listed_for_the_host(self):
        # Review finding 11: an event of a job's record is a status by its form; the few that tell what to do
        # are declared by their first words.
        told = [row for row in prompt_texts.texts("host") if "|" in row["rule"] and row["kind"] == "next step"
                and row["file"] in ("execution.py", "job_tools/pair.py", "job_tools/decide.py", "job_tools/suggest.py",
                                    "job_tools/freeze.py", "job_tools/deliver.py")]
        self.assertGreaterEqual(len(told), 9)
        self.assertTrue(any("cancel it by its id" in row["text"] for row in told))
        self.assertTrue(any("Give check_validation test_template in that form" in row["text"] for row in told))
        events = [row for row in self.every if row["kind"] == "status" and row["rule"] == "what it is"]
        self.assertGreater(len(events), 100)  # the rule of form stands: an event only reports

    def test_what_a_pause_begins_with_is_listed_for_the_host_as_the_rest_of_it_is(self):
        # A job whose Codex sessions cannot be confined waits with one message, and its first words are the
        # exception's own (codex_boundary.pause begins with them). They were an exception's message by their form,
        # so a host was listed the message from its second sentence on, a reason that was added to the table took
        # that kind unseen, and rewording one changed no digest.
        from nanolize import codex_boundary, execution
        error = execution.RunnerUnconfined("The proof found this.", ["not_run"])
        for said in (execution._trial_pause(error), codex_boundary.pause(error, by_hand=True)):
            self.assertTrue(said.startswith("The proof found this. "), said)
        raised = {(unit["file"], unit["line"], unit["column"]) for unit in prompt_texts._scanned()[0]
                  if any(item.startswith("arg0:") and item.endswith("RunnerUnconfined") for item in unit["context"])}
        self.assertGreaterEqual(len(raised), 2)  # a proof that failed, and one that could not be made
        opening = [row for row in self.every if (row["file"], row["line"], row["column"]) in raised
                   or row["file"] == "codex_boundary.py" and row["name"] == "REASONS"]
        self.assertEqual(sorted(row["key"] for row in opening if row["name"] == "REASONS"), sorted(codex_boundary.REASONS))
        self.assertEqual(len(opening), len(raised) + len(codex_boundary.REASONS))
        for row in opening:
            self.assertEqual((row["kind"], row["roles"]), ("refusal", ("host",)),
                             prompt_texts.place(row) + " line " + str(row["line"]))
        self.assertEqual(self.reworded("codex_boundary.py", codex_boundary.REASONS["program_closed"][:60]), {"host"})
        self.assertEqual(self.reworded("codex_boundary.py", "The job's Codex sessions cannot be started"), {"host"})

    def test_a_new_event_of_the_proof_of_a_jobs_codex_sessions_has_no_reader_until_one_is_said(self):
        # The proof writes its events through a function of its own, which the rule of form does not know. One row
        # declared the whole function, so its next event, a warning as likely as a report, would have been a
        # status unseen. Its events are declared one by one, by their first words.
        file, known = "codex_boundary.py", '            tell("The job\'s Codex sessions are kept out of its state'
        found, whole = prompt_texts._scanned()
        self.assertEqual(whole[file].count(known), 1)
        added = whole[file].replace(known, '            tell("Stop the job now and move its state out of the directory '
                                           'that every account of this machine reads.")\n' + known, 1)
        rows, _ = prompt_texts.classify([unit for unit in found if unit["file"] != file]
                                        + list(prompt_texts._python(file, added)), {**whole, file: added},
                                        prompt_text_readers.READERS)
        self.assertEqual([(row["name"], row["kind"]) for row in rows if row["text"].startswith("Stop the job now")],
                         [("at_job_start", None)])
        refused = [problem for problem in prompt_texts.problems((rows, [])) if "Stop the job now" in problem]
        self.assertEqual(len(refused), 1)
        self.assertIn("has no declared reader: codex_boundary.py line", refused[0])

    def test_a_phrase_that_is_wrapped_in_a_tools_description_is_found_on_its_line(self):
        wrapped = 0
        for row in self.listed:
            if row["kind"] != "tool description":
                continue
            lines = row["text"].split("\n")
            for number, (line, following) in enumerate(zip(lines, lines[1:]), 1):
                before, after = line.split()[-2:], following.split()[:2]
                if len(before) == 2 and len(after) == 2:  # two words, the line break, two words
                    wrapped += 1
                    phrase = " ".join(before + after).casefold()
                    found = [at for at, _ in prompt_texts._hits(row["text"], phrase)]
                    self.assertIn(number, found, row["name"] + ": " + phrase)
        self.assertGreater(wrapped, 300)

    def test_each_listed_text_stands_at_the_line_the_list_names(self):
        sources = dict(prompt_texts._sources())
        checked = 0
        for row in self.listed:
            lines = sources[row["file"]].split("\n")
            self.assertLessEqual(row["line"], len(lines), prompt_texts.place(row))
            start = re.match(r"[A-Za-z][A-Za-z ,]{11}", row["text"])
            if row["name"] == "<source>" or start is None:
                continue  # a text that begins with a value the code puts in, or with a character a source escapes
            checked += 1
            self.assertIn(start.group(0), "\n".join(lines[row["line"] - 1:row["line"] + 1]),
                          prompt_texts.place(row) + " line " + str(row["line"]))
        self.assertGreater(checked, len(self.listed) // 2)

    def test_what_is_listed_and_found_names_no_place_of_this_machine(self):
        places = [str(place) for place in (ROOT, Path.home()) if len(place.parts) > 1]
        for row in self.every:
            self.assertFalse(row["file"].startswith(("/", "..")), row["file"])
        code, out, _ = run_cli("prompts", "find", "--all", "the")
        self.assertEqual(code, 0)
        if (ROOT / "skills").is_dir():
            self.assertIn("\nhost | skills/", out)
        code, shown, _ = run_cli("prompts", "show", "--all", "host")
        for place in places:
            self.assertNotIn(place, out)
            self.assertNotIn(place, shown)

    def test_the_page_lists_each_roles_texts_by_place_and_digest_and_names_no_line(self):
        page = (ROOT / "docs/prompts.md").read_text(encoding="utf-8")
        for role in (*prompts.ROLES, prompt_texts.UNKNOWN):
            mine = prompt_texts.texts(role)
            if role in prompts.ROLES:
                section = page.partition('<a id="' + role.replace("_", "-") + '"></a>')[2].partition('\n<a id="')[0]
                section = section.partition("\n## Texts in code whose reader is not known\n")[0]
            else:
                section = page.partition("\n## Texts in code whose reader is not known\n")[2].partition('\n<a id="')[0]
            self.assertEqual("\n### Texts in code\n" in section, bool(mine) and role in prompts.ROLES, role)
            if role in prompts.ROLES:
                from nanolize import prompt_views
                outside = prompt_texts.entries_outside(role, prompt_views.views(role))
                self.assertEqual("\n### Entries of the catalog no view shows\n" in section, bool(outside), role)
                for key, entry in outside:
                    self.assertIn("\n" + key + " (" + str(len(entry["text"])) + " characters, "
                                  + prompt_texts.digest(entry["text"])[:12] + "): " + entry["title"], section, role)
            for row in mine:
                self.assertIn("\n" + prompt_texts.place(row) + " (" + str(len(row["text"])) + " characters, "
                              + prompt_texts.digest(row["text"])[:12], section, role)
            listed = section.partition("\n### Texts in code\n")[2] if role in prompts.ROLES else section
            lines = re.findall(r"(?m)^\S+\.(?:py|json) .* \(\d+ characters, [0-9a-f]{12}[,)]", listed)
            self.assertEqual(len(lines), len(mine), role)
            # A line number would make the page stale after every edit above a text: the command gives it.
            self.assertIsNone(re.search(r"(?m)^\S+\.(?:py|json):\d", listed), role)
            # What an agent is told stands in blocks of text: as a code span, a text that speaks of a program read
            # as a command shown to the reader of the page (tests/test_plugin_run.py refuses that for one tool).
            self.assertEqual(re.findall(r"(?m)^- `", listed), [], role)
            blocks = re.findall(r"(?ms)^(`{4,})text\n(.*?)\n\1$", listed)
            self.assertEqual(sum(len(body.split("\n")) for _, body in blocks), len(mine), role)
        self.assertIn("## How the texts in code are found", page)

    def test_the_list_needs_no_catalog_and_no_other_module_until_it_is_asked(self):
        # The broken catalog is the one the list would read: the module that is patched is the one in use
        # (review finding 7: before, the test took the patched module away and the list read the real catalog).
        program = (
            "import sys, pathlib\n"
            "import nanolize.prompt_texts, nanolize.prompt_text_readers\n"
            "print(sorted(name for name in sys.modules if name.startswith('nanolize.')))\n"
            "import nanolize.prompts as prompts\n"
            "prompts._resource = lambda: pathlib.Path(sys.argv[1])\n"
            "print(len(nanolize.prompt_texts.problems()), len(nanolize.prompt_texts.digests()) > 3)\n"
            "print(sys.modules['nanolize.prompts'] is prompts)\n"
            "try:\n"
            "    prompts.entries()\n"
            "    print('the catalog was read')\n"
            "except prompts.PromptCatalogError:\n"
            "    print('the catalog is broken')\n")
        with tempfile.TemporaryDirectory() as directory:
            broken = Path(directory) / "prompts.json"
            broken.write_text("{")
            result = subprocess.run([sys.executable, "-c", program, str(broken)], capture_output=True, text=True, timeout=120,
                                    env={**os.environ, "NANOLIZE_CHECK_EXECUTOR": "local"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(),
                         ["['nanolize.prompt_text_readers', 'nanolize.prompt_texts']", "0 True", "True",
                          "the catalog is broken"])


if __name__ == "__main__":
    unittest.main()
