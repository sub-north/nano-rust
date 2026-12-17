# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""original_overlap: how much of what an author wrote is the original line for line, function by
function (code_quality.original_overlap), what the controller and the author are told of it, and
the save that is refused above the limits where a job's owner asks for that. A job whose owner
sets nothing tells its authors from the first call, measures every call and every save, and
refuses none; under "auto" nothing is said until drafts are over a limit."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_job_tools as tools
import test_next_candidates as candidates
from nanolize import code_quality, docstring_examples, execution, mcp_server, original_overlap, prompts, verification
from nanolize.code_size import _tokenizer
from nanolize.job_tools import ledger

READ = "def read(config, key, default):\n    if key in config:\n        return config[key]\n    return default\n"


def _function(name, lines):
    return "def " + name + "(values, scale):\n" + "".join("    " + line + "\n" for line in lines) + "\n\n"


# An original with enough code to judge: read() as the fixture's check needs it, and five functions.
BODIES = {name: ["collected_%s_%d = [value * scale + %d for value in values]" % (name, index, index) for index in range(9)]
          + ["return sum(collected_%s_0) + len(values)" % name] for name in ("alpha", "beta", "gamma", "delta", "epsilon")}
ORIGINAL = READ + "\n\n" + "".join(_function(name, lines) for name, lines in BODIES.items())
OWN = READ.replace("    if key in config:\n        return config[key]\n    return default\n",
                   "    return config[key] if key in config else default\n") + "\n\n" + "".join(
    _function(name, ["if not values:", "    return 0 * scale", "total, limit = len(values), 9 if scale else 0",
                     "for position, value in enumerate(values):",
                     "    wanted = value * scale + position", "    total += wanted if position < limit else 0",
                     "return total"])
    for name in BODIES)
# The fixture's author with two more words: "copy" writes the original down, "own" its own code.
AUTHOR = (candidates.RUNNER + "if 'copy' in actions: (root / 'core.py').write_text(" + repr(ORIGINAL) + ")\n"
          + "if 'own' in actions: (root / 'core.py').write_text(" + repr(OWN) + ")\n")
MODULE = ("import collections\n\n\ndef total_of_values(values):\n    result = collections.Counter()\n"
          "    for name, value in values:\n        result[name] += value\n    return dict(result)\n\n\n"
          "def largest_entry(values):\n    return max(values, key=lambda entry: entry[1])\n")
REWRITTEN = ("def total_of_values(values):\n    totals = {}\n    for key, amount in values:\n"
             "        totals[key] = totals.get(key, 0) + amount\n    return totals\n\n\n"
             "def largest_entry(values):\n    best = None\n    for entry in values:\n"
             "        if best is None or entry[1] > best[1]:\n            best = entry\n    return best\n")

# What a program reads of itself when it runs (a command line's help), which its author is told to copy
# unchanged: a module-level string constant of twelve long lines, and a function of the author's own.
HELP_LINES = ["  --%s=<%s>  : what the %s of the progress bar is, optional" % (name, name, name) for name in (
    "delim", "buf_size", "bytes", "tee", "update", "update_to", "null", "manpath", "comppath", "log", "unit", "total")]
HELP = 'CLI_EXTRA_DOC = """\n' + "".join(line + "\n" for line in HELP_LINES) + '"""\n'
SHOW = _function("show", ["shown = [format(value * scale, 'g') for value in values]",
                          "return ' '.join(shown) or 'nothing to show'"])
HELP_TEXT = "\n" + "".join(line + "\n" for line in HELP_LINES)  # the value of that constant
COPIED = {docstring_examples.value_digest(HELP_TEXT)}  # what the comparison knows the copy by: the digest of its value
READ_AT_RUN_TIME = {"objects": {"pkg/cli.py::show": ["pkg/cli.py"]}, "constants": {"pkg/cli.py::CLI_EXTRA_DOC": ["pkg/cli.py"]},
                    "constant_values": {"pkg/cli.py::CLI_EXTRA_DOC": docstring_examples.value_digest(HELP_TEXT)}}


# What a job ran under before a job's default became "told and measured, never refused": nothing said
# until drafts as a whole are over a limit, and each file over a limit sent back once.
AUTO = {"mode": "auto", "max_rewrites": 1}
REFUSING = {"max_rewrites": 1}  # told from the first call, and each file over a limit sent back once


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-overlap-")
        self.addCleanup(directory.cleanup)
        self.original, self.drafts = Path(directory.name, "original"), Path(directory.name, "drafts")
        self.counted = {}
        code_quality._POOLS.clear()
        original_overlap._COPIED.clear()

    def write(self, name, text, original=None, category="source"):
        """A generated file and, unless ``original`` is False, the original's file at the same path
        (``text`` again unless given); ``text`` False writes the original's alone."""
        for root, body in ((self.drafts, text), (self.original, text if original is None else original)):
            if body is not False:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(body)
        if original is not False and category:
            self.counted[name] = {"category": category, "sha256": str(len(self.counted))}

    def measure(self, **options):
        code_quality._POOLS.clear()
        names = [path.relative_to(self.drafts).as_posix() for path in self.drafts.rglob("*") if path.is_file()]
        return code_quality.original_overlap(self.drafts, names, self.original, self.counted, _tokenizer(), **options)

    def share(self, found, names=None):
        total = code_quality.overlap_summary(found, names)
        return None if total["share"] is None else round(100 * total["share"])

    def job(self, kept=("cli",), **recorded):
        """The configuration of a job whose directory names a sealed baseline of the original: one
        that holds what every baseline holds, and ``recorded``. Its plan keeps the capabilities
        ``kept`` of two: cli, whose file is pkg/cli.py, and docs, whose file is tools/make_docs.py."""
        job = self.original.parent / "job"
        job.mkdir(exist_ok=True)
        (job / "plan.json").write_text(json.dumps({
            "selection": {"kept": list(kept)},
            "capabilities": [{"id": "cli", "files": ["pkg/cli.py"]}, {"id": "docs", "files": ["tools/make_docs.py"]}]}))
        baseline = {"schema_version": verification.SCHEMA_VERSION, "baseline_id": "baseline", "snapshot": {},
                    "checks": [{"name": "unit", "argv": ["true"]}], "verification_inputs": {}, "results": [{"name": "unit"}],
                    "environment": {}, "issues": [], **recorded}
        (job / "original-baseline.json").write_text(json.dumps(verification.seal(baseline)))
        (job / "baseline-result.json").write_text(json.dumps({"original_baseline_path": str(job / "original-baseline.json")}))
        original_overlap._COPIED.clear()  # the file is another now, whatever its time and size say
        return {"root": str(self.original), "size_measurement": {"inventory": self.counted}, "job_dir": str(job)}

    def test_a_function_is_compared_with_the_original_s_function_of_its_name(self):
        self.write("pkg/a.py", MODULE)
        found = self.measure()
        self.assertEqual((self.share(found), found["units"]),
                         (100, {"pkg/a.py": {"total_of_values": [4, 4], "largest_entry": [1, 1]}}))
        self.write("pkg/a.py", REWRITTEN, original=MODULE)
        found = self.measure()
        self.assertEqual((self.share(found), found["units"]["pkg/a.py"]["total_of_values"]), (0, [4, 0]))

    def test_signatures_imports_comments_docstrings_and_spacing_are_not_compared(self):
        self.write("pkg/a.py", MODULE)
        dressed = ('"""A module introduction."""\nimport collections\nimport os\n\n\n'
                   'def total_of_values(values, strict=False):  # one more parameter\n    """What it does."""\n'
                   "    result=collections.Counter()   # no spaces around the sign\n"
                   "    for name,value in values:\n            result[name]+=value\n    return dict(result)\n\n\n"
                   "def largest_entry(values):\n    return max(values, key=lambda entry: entry[1])\n")
        self.write("pkg/a.py", dressed, original=MODULE)
        found = self.measure()
        self.assertEqual((self.share(found), found["units"]["pkg/a.py"]["total_of_values"]), (100, [4, 4]))

    def test_a_file_that_is_not_python_is_compared_as_one_whole_with_its_signatures_and_block_comments(self):
        # What the author's note, the controller's guide and the tool's description say of such a file
        # (SettingTests reads the sentences): one unit, every line of eight characters or more but the
        # ones that begin with import, from, #include, class, def, @ or //. They said of every file what
        # holds for Python alone: function by function, signatures and comments not compared.
        comment = "/**\n * Counts the words of a text: a word is a run of letters,\n * digits and apostrophes.\n */\n"
        head = ('import { helper } from "./helper";\n// a line comment of the original\n' + comment
                + "export function countWords(text: string): number {\n")
        self.write("src/words.ts", head + "  return (text.match(/[A-Za-z0-9']+/g) ?? []).length;\n}\n",
                   original=head + "  const matches = text.match(/[A-Za-z0-9']+/g);\n  return matches ? matches.length : 0;\n}\n")
        found = self.measure()
        # Compared: the two text lines of the block comment and the signature, which are the original's, and the
        # author's own line of the body. Left out: the import, the // comment and the lines that are too short.
        self.assertEqual(found["units"], {"src/words.ts": {code_quality.FILE: [4, 3]}})
        self.assertEqual(code_quality.overlap_summary(found, None, 60, 1)["functions"], [])  # no function is counted or listed
        # The same file in Python: the comment and the signature take no part, and the function has its name.
        head = ("# Counts the words of a text: a word is a run of letters,\n# digits and apostrophes.\n"
                "def count_words(text: str) -> int:\n")
        self.write("pkg/words.py", head + "    return len(WORD.findall(text))\n",
                   original=head + "    matches = WORD.findall(text)\n    return len(matches) if matches else 0\n")
        self.assertEqual(self.measure()["units"]["pkg/words.py"], {"count_words": [1, 0]})

    def test_code_that_was_renamed_or_moved_is_found_among_all_lines_of_the_original(self):
        self.write("pkg/a.py", False, original=MODULE)
        moved = MODULE.replace("total_of_values", "sum_by_name").replace("largest_entry", "top_entry")
        self.write("pkg/other/b.py", moved, original=False)
        found = self.measure()
        # Lines of POOL_LINE characters or more are the original's wherever they stand; shorter ones are idioms.
        self.assertEqual(found["units"]["pkg/other/b.py"], {"sum_by_name": [4, 2], "top_entry": [1, 1]})
        self.write("pkg/other/b.py", REWRITTEN, original=False)
        self.assertEqual(self.share(self.measure()), 0)

    def test_a_copy_under_other_names_in_another_file_is_still_a_copy(self):
        self.write("pkg/a.py", False, original=ORIGINAL)
        moved = ORIGINAL
        for name in BODIES:
            moved = moved.replace("def " + name + "(", "def renamed_" + name + "(")
        self.write("lib/everything.py", moved, original=False)
        found = self.measure()
        self.assertEqual((self.share(found), found["units"]["lib/everything.py"]["renamed_alpha"]), (94, [10, 10]))

    def test_code_inlined_into_a_function_of_the_original_s_name_is_found(self):
        helper = _function("helper", BODIES["alpha"])
        self.write("pkg/a.py", _function("public", ["return helper(values, scale)"]) + helper, original=None)
        self.write("pkg/a.py", _function("public", BODIES["alpha"]), original=_function("public", ["return helper(values, scale)"]) + helper)
        self.assertEqual(self.measure()["units"]["pkg/a.py"]["public"], [10, 10])

    def test_a_semicolon_or_a_trailing_comment_hides_nothing(self):
        self.write("pkg/a.py", MODULE)
        dressed = "".join(line + (";  # same" if line.startswith("    ") and not line.endswith(":") else "") + "\n"
                          for line in MODULE.splitlines())
        self.write("pkg/a.py", dressed, original=MODULE)
        self.assertEqual(self.share(self.measure()), 100)

    def test_lines_a_constructor_s_signature_dictates_are_not_compared(self):
        constructor = ("class Box:\n    def __init__(self, width, height, depth, color, weight, label, owner, tags):\n"
                       "        super().__init__()\n"
                       + "".join("        self.%s = %s\n" % (name, name) for name in
                                 ("width", "height", "depth", "color", "weight", "label", "owner", "tags")))
        self.write("pkg/box.py", constructor)
        self.assertEqual(self.measure()["units"], {})

    def test_the_functions_of_a_data_table_are_compared(self):
        table = "NAMES = [\n" + "".join("    {'id': %d, 'name': 'category number %d'},\n" % (n, n) for n in range(400)) + "]\n"
        self.write("pkg/table.py", table + "\n\n" + _function("lookup", BODIES["beta"]))
        found = self.measure()
        self.assertEqual((found["units"], found["exempt_files"]), ({"pkg/table.py": {"lookup": [10, 10]}}, 0))

    def test_configuration_data_tables_and_exempt_files_are_not_compared(self):
        self.write("pkg/a.py", MODULE)
        self.write("settings.yaml", "threshold_for_things: 0.5\nanother_setting_name: 12\n", category="configuration")
        table = "NAMES = [\n" + "".join("    {'id': %d, 'name': 'category number %d'},\n" % (n, n) for n in range(400)) + "]\n"
        self.write("pkg/table.py", table)
        self.write("pkg/defaults.py", MODULE)
        found = self.measure(exempt=["pkg/defaults.py"])
        self.assertEqual((sorted(found["units"]), found["exempt_files"]), (["pkg/a.py"], 2))
        self.assertEqual((self.measure(exempt=["pkg/*"])["units"], self.measure(exempt=["pkg/*"])["exempt_files"]), ({}, 3))

    def test_documentation_is_the_share_of_comments_and_docstrings(self):
        self.write("pkg/a.py", REWRITTEN, original=MODULE)
        self.assertEqual(code_quality.overlap_summary(self.measure())["documentation_percent"], 0)
        documented = ('"""A module introduction that says what the code below already says."""\n'
                      + REWRITTEN.replace("    totals = {}\n", "    # start with an empty dictionary of totals\n    totals = {}\n"))
        self.write("pkg/a.py", documented, original=MODULE)
        self.assertGreater(code_quality.overlap_summary(self.measure())["documentation_percent"], 15)

    def test_a_file_no_parser_gets_through_does_not_stop_the_others(self):
        self.write("pkg/a.py", MODULE)
        self.write("pkg/deep.py", "X = [" + "-" * 6000 + "1]\n")       # too deep for the parser
        self.write("pkg/broken.py", "def broken(:\n    return 1  # not Python at all\n")
        found = self.measure()
        self.assertEqual(found["units"]["pkg/a.py"]["total_of_values"], [4, 4])
        self.assertEqual(self.share(found, ["pkg/a.py"]), 100)

    def test_only_counts_and_the_author_s_own_names_are_in_the_result(self):
        self.write("pkg/a.py", MODULE)
        text = json.dumps(self.measure())
        for line in ("collections.Counter", "result[name] += value", "lambda entry"):
            self.assertNotIn(line, text)
        self.assertEqual(json.loads(text)["units"]["pkg/a.py"]["largest_entry"], [1, 1])

    def test_a_workers_stop_while_drafts_are_measured_is_no_failure_of_the_measurement(self):
        # Decision 85, the rule of decisions 77 and 83 (execution.WORKER_STOPS). A measurement that fails refuses
        # nothing (UNAVAILABLE), and every save, author call and parallel group request's save measures drafts in the
        # job worker's main thread, where its stop is raised once wherever that thread is. measure took every
        # Exception for a failure of its own: a cancellation, the deadline, the watchdog's stop or a hold became
        # UNAVAILABLE, the tool went on, and the worker ran on without the stop (its watchdog had ended).
        self.write("pkg/a.py", MODULE)
        config = {"root": str(self.original), "size_measurement": {"inventory": self.counted}}  # under auto
        self.assertEqual(original_overlap.measure(config, self.drafts, ["pkg/a.py"])["units"]["pkg/a.py"],
                         {"total_of_values": [4, 4], "largest_entry": [1, 1]})
        for stop in (execution.JobCancelled("Owner requested cancellation"),
                     execution.JobBudgetExceeded("The total job time budget was exhausted"),
                     execution.OperationCancelled("The operation was cancelled"),
                     execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded"),
                     execution.JobHeld("The owner held the job"), execution.JobAlreadyTerminal("The job is terminal")):
            with self.subTest(stop=type(stop).__name__), \
                    patch.object(code_quality, "original_overlap", side_effect=stop), self.assertRaises(type(stop)):
                original_overlap.measure(config, self.drafts, ["pkg/a.py"])
        # Its own failures, a RuntimeError among them, are what they were: nothing could be measured.
        for failure in (RuntimeError("The tokenizer could not be loaded"), RecursionError("too deep"), KeyError("root")):
            with self.subTest(failure=type(failure).__name__), \
                    patch.object(code_quality, "original_overlap", side_effect=failure):
                self.assertEqual(original_overlap.measure(config, self.drafts, ["pkg/a.py"]), original_overlap.UNAVAILABLE)

    def test_a_string_constant_the_author_was_told_to_copy_is_not_compared(self):
        # Before: an author told to copy the text its program reads when it runs (the baseline's
        # docstrings_read_at_run_time) had every line of that text counted as a line of the original.
        copy = _function("beta", BODIES["beta"])
        self.write("pkg/cli.py", HELP + "\n\n" + SHOW + copy, original=HELP + "\n\n" + _function("show", BODIES["alpha"]) + copy)
        found = self.measure()
        self.assertEqual((self.share(found), found["units"]["pkg/cli.py"]),
                         (92, {"<module>": [13, 13], "show": [2, 0], "beta": [10, 10]}))
        # Named, its lines are neither compared nor the original's, and the file's other lines are what they were.
        found = self.measure(constants=COPIED)
        self.assertEqual((self.share(found), found["units"]["pkg/cli.py"]), (83, {"show": [2, 0], "beta": [10, 10]}))
        self.assertEqual(found["python"], self.measure()["python"])  # what the file's tokens are is no other
        for unnamed in ((), {docstring_examples.value_digest("another text")}, {"CLI_EXTRA_DOC"}):
            self.assertEqual(self.measure(constants=unnamed), self.measure())

    def test_a_copied_constant_is_left_out_in_whichever_generated_file_holds_it(self):
        # A rewrite need not keep the original's files, so the constant is known by its name alone.
        self.write("pkg/cli.py", False, original=HELP + "\n\n" + _function("show", BODIES["alpha"]))
        self.write("lib/texts.py", HELP + "\n\n" + SHOW, original=False)
        self.assertEqual(self.measure()["units"], {"lib/texts.py": {"<module>": [13, 12], "show": [2, 0]}})
        self.assertEqual(self.measure(constants=COPIED)["units"], {"lib/texts.py": {"show": [2, 0]}})

    def test_only_a_plain_top_level_assignment_of_the_copied_text_itself_is_left_out(self):
        # By the value, not by the name: a literal is the copy when its text is the original constant's.
        # Before: any string literal under a listed name was left out, so that original code kept in such
        # a string (and run from it) was not compared: 41 lines of an original function measured as none.
        own = code_quality._python_units(SHOW)
        left_out = {
            "a triple-quoted literal": HELP,
            "an annotated assignment": HELP.replace("CLI_EXTRA_DOC =", "CLI_EXTRA_DOC: str ="),
            "literals side by side": "CLI_EXTRA_DOC = (\n    '\\n'\n" + "".join("    %r\n" % (line + "\n") for line in HELP_LINES) + ")\n",
            "another name for the same text": HELP.replace("CLI_EXTRA_DOC", "USAGE_TAIL"),
        }
        for case, constant in left_out.items():
            with self.subTest(case=case):
                self.assertNotEqual(code_quality._python_units(constant + "\n\n" + SHOW), own)
                self.assertEqual(code_quality._python_units(constant + "\n\n" + SHOW, COPIED), own)
                self.assertEqual(code_quality._python_units(SHOW + constant, COPIED), own)  # wherever it stands
        compared = {
            "another text under the name": HELP.replace(HELP_LINES[3], HELP_LINES[3] + " (changed)"),
            "the text and a line more": HELP.replace('"""\n', '"""\n  --also=<also>  : one more line than the original has\n', 1),
            "under a condition": "import sys\nif sys.argv:\n    " + HELP,
            "inside a function": "def usage():\n    " + HELP + "    return CLI_EXTRA_DOC\n",
            "inside a class": "class Texts:\n    " + HELP,
            "joined with a name": HELP[:-1] + " + SUFFIX\n",
            "an f-string": HELP.replace('= """', '= f"""'),
            "the result of a call": HELP[:-1] + ".rstrip()\n",
            "added to": HELP.replace('= """', '+= """'),
            "two names for one literal": "CLI_DOC = " + HELP,
            "an attribute": HELP.replace("CLI_EXTRA_DOC", "texts.CLI_EXTRA_DOC"),
        }
        for case, statement in compared.items():
            with self.subTest(case=case):
                units = code_quality._python_units(statement + "\n\n" + SHOW)
                self.assertGreaterEqual(sum(sum(lines.values()) for lines in units.values()), 12 + 2)  # the text's lines
                self.assertEqual(code_quality._python_units(statement + "\n\n" + SHOW, COPIED), units)  # compared as they were
        self.assertIsNone(code_quality._python_units("def broken(:\n", COPIED))

    def test_a_line_of_a_copied_constant_that_stands_elsewhere_is_still_the_original_s(self):
        # Only the generated constant's own lines are left out. The original still holds them: for its
        # file of the same path (the short line too) and among all its lines (the long one alone).
        text = HELP.replace('"""\n', '"""\n  -h, --help\n', 1)
        epilog = 'EPILOG = """\n  -h, --help\n' + HELP_LINES[0] + '\n"""\n'
        self.write("pkg/cli.py", text + epilog, original=text)
        self.write("lib/texts.py", epilog, original=False)
        self.assertEqual(self.measure()["units"], {"pkg/cli.py": {"<module>": [17, 14]}, "lib/texts.py": {"<module>": [3, 1]}})
        copied = {docstring_examples.value_digest("\n  -h, --help\n" + HELP_TEXT[1:])}
        self.assertEqual(self.measure(constants=copied)["units"],
                         {"pkg/cli.py": {"<module>": [3, 2]}, "lib/texts.py": {"<module>": [3, 1]}})

    def test_a_job_leaves_out_the_constants_its_baseline_says_are_read_at_run_time(self):
        self.write("pkg/cli.py", HELP + "\n\n" + SHOW, original=HELP + "\n\n" + _function("show", BODIES["alpha"]))
        self.write("lib/texts.py", HELP, original=False)  # by its name: in another file of the candidate as well
        names = ["pkg/cli.py", "lib/texts.py"]
        config = self.job(docstrings_read_at_run_time=READ_AT_RUN_TIME)
        self.assertEqual(original_overlap.copied_constants(config), COPIED)
        found = original_overlap.measure(config, self.drafts, names)
        self.assertEqual((found["units"], found["exempt_files"]), ({"pkg/cli.py": {"show": [2, 0]}}, 0))
        self.assertEqual(original_overlap.numbers(config, found)["compared_lines"], 2)
        # Only where code the job keeps reads the constant: one that a file outside the selection reads alone (a
        # script that builds the documentation, a capability left out) is no text the author was told to copy.
        for outside in (self.job(kept=["docs"], docstrings_read_at_run_time=READ_AT_RUN_TIME),
                        self.job(docstrings_read_at_run_time={
                            **READ_AT_RUN_TIME, "constants": {"pkg/cli.py::CLI_EXTRA_DOC": ["tools/make_docs.py"]}})):
            self.assertEqual(original_overlap.copied_constants(outside), set())
            self.assertEqual(original_overlap.measure(outside, self.drafts, names)["units"],
                             {"pkg/cli.py": {"<module>": [13, 13], "show": [2, 0]}, "lib/texts.py": {"<module>": [13, 12]}})
        # A constant whose list of readers the baseline had to cut is taken as read by kept code, as the index
        # takes it: nothing says who reads it.
        behind = self.job(docstrings_read_at_run_time={
            **READ_AT_RUN_TIME, "constants": {"pkg/cli.py::CLI_EXTRA_DOC": ["tools/make_docs.py"]}, "cut": ["pkg/cli.py::CLI_EXTRA_DOC"]})
        self.assertEqual(original_overlap.copied_constants(behind), COPIED)
        # Before, and still without the baseline's word for it: 25 of the 28 compared lines were the original's.
        del config["job_dir"]
        found = original_overlap.measure(config, self.drafts, names)
        self.assertEqual(found["units"], {"pkg/cli.py": {"<module>": [13, 13], "show": [2, 0]}, "lib/texts.py": {"<module>": [13, 12]}})
        self.assertEqual(original_overlap.numbers(config, found)["compared_lines"], 28)

    def test_a_job_whose_baseline_names_no_constant_or_cannot_be_read_is_measured_as_it_was(self):
        self.write("pkg/cli.py", HELP + "\n\n" + SHOW, original=HELP + "\n\n" + _function("show", BODIES["alpha"]))
        before = original_overlap.measure({"root": str(self.original), "size_measurement": {"inventory": self.counted}},
                                          self.drafts, ["pkg/cli.py"])  # no job directory: nothing says what was copied
        self.assertEqual(before["units"], {"pkg/cli.py": {"<module>": [13, 13], "show": [2, 0]}})

        def measured(config):
            self.assertEqual(original_overlap.copied_constants(config), set())
            return original_overlap.measure(config, self.drafts, ["pkg/cli.py"])
        # A baseline from before it recorded such reads, or of a project that has none; and what is no such record.
        self.assertEqual(measured(self.job()), before)
        named = READ_AT_RUN_TIME["constants"]
        for recorded in ({"objects": READ_AT_RUN_TIME["objects"]}, {"objects": {}, "constants": {}}, {"constants": None},
                         {"constants": sorted(named)}, {"constants": "pkg/cli.py::CLI_EXTRA_DOC"},
                         sorted(named), "pkg/cli.py::CLI_EXTRA_DOC", None, 3,
                         # The names without the values: a baseline from before the values were kept.
                         {"constants": named}, {"constants": named, "constant_values": None},
                         {"constants": named, "constant_values": {"pkg/cli.py::CLI_EXTRA_DOC": 7}},
                         {"constants": {"pkg/cli.py::CLI_EXTRA_DOC": "pkg/cli.py"}, "constant_values": READ_AT_RUN_TIME["constant_values"]},
                         {"unread": "RuntimeError"}):
            with self.subTest(recorded=recorded):
                self.assertEqual(measured(self.job(docstrings_read_at_run_time=recorded)), before)
        # Nothing that cannot be read stops the measurement or makes it UNAVAILABLE: nothing is left out, that is all.
        job = Path(self.job(docstrings_read_at_run_time=READ_AT_RUN_TIME)["job_dir"])
        sealed, record = (job / "original-baseline.json").read_text(), (job / "baseline-result.json").read_text()
        changed = sealed.replace('"baseline_id": "baseline"', '"baseline_id": "another"')
        self.assertNotEqual(changed, sealed)
        unreadable = {
            "a job directory that is not there": (None, None, str(job / "missing")),
            "no baseline-result.json": (None, False, str(job)),
            "a baseline-result.json that is not JSON": (None, "{not JSON", str(job)),
            "one that is no object": (None, json.dumps([str(job / "original-baseline.json")]), str(job)),
            "one that names no baseline": (None, "{}", str(job)),
            "one whose baseline is no path": (None, json.dumps({"original_baseline_path": None}), str(job)),
            "a baseline that is not there": (False, None, str(job)),
            "a baseline that is not JSON": ("{not JSON", None, str(job)),
            "a baseline changed after it was sealed": (changed, None, str(job)),
        }
        for case, (baseline, result, directory) in unreadable.items():
            with self.subTest(case=case):
                for path, content, kept in ((job / "original-baseline.json", baseline, sealed),
                                            (job / "baseline-result.json", result, record)):
                    path.unlink(missing_ok=True)
                    if content is not False:
                        path.write_text(kept if content is None else content)
                original_overlap._COPIED.clear()
                self.assertEqual(measured({"root": str(self.original), "size_measurement": {"inventory": self.counted},
                                           "job_dir": directory}), before)
        # Nor a plan that cannot be read: nothing then says which files the job keeps.
        plan = job / "plan.json"
        for content in (None, "{not JSON", "[]", json.dumps({"selection": None, "capabilities": 3})):
            with self.subTest(plan=content):
                config = self.job(docstrings_read_at_run_time=READ_AT_RUN_TIME)
                plan.unlink()
                if content is not None:
                    plan.write_text(content)
                original_overlap._COPIED.clear()
                self.assertEqual(measured(config), before)

    def test_a_job_s_baseline_is_read_once_for_as_long_as_it_stays_what_it_is(self):
        # measure is called after every author call and before every save, and a baseline can be megabytes.
        self.write("pkg/cli.py", HELP + "\n\n" + SHOW, original=HELP + "\n\n" + _function("show", BODIES["alpha"]))
        config = self.job(docstrings_read_at_run_time=READ_AT_RUN_TIME)
        with patch.object(verification, "_load_baseline", wraps=verification._load_baseline) as load:
            for _ in range(3):
                found = original_overlap.measure(config, self.drafts, ["pkg/cli.py"])
                self.assertEqual(found["units"], {"pkg/cli.py": {"show": [2, 0]}})
            self.assertEqual(load.call_count, 1)
            # Another baseline in its place (of another size) is read: what it names is what holds.
            baseline = Path(config["job_dir"]) / "original-baseline.json"
            other = {key: value for key, value in json.loads(baseline.read_text()).items() if key != "integrity"}
            other["docstrings_read_at_run_time"] = {
                "constants": {"pkg/cli.py::CLI_EXTRA_DOC": ["pkg/cli.py"], "pkg/cli.py::EPILOG": ["pkg/cli.py"]},
                "constant_values": {"pkg/cli.py::CLI_EXTRA_DOC": "one digest", "pkg/cli.py::EPILOG": "another digest"}}
            baseline.write_text(json.dumps(verification.seal(other)))
            self.assertEqual(original_overlap.copied_constants(config), {"one digest", "another digest"})
            self.assertEqual(load.call_count, 2)
            # A baseline that names none is read once as well.
            config = self.job()
            for _ in range(3):
                self.assertEqual(original_overlap.copied_constants(config), set())
            self.assertEqual((load.call_count, len(original_overlap._COPIED)), (3, 1))
            # And what is kept of the baselines a process has read stays small.
            for size in range(6):
                baseline.write_text(json.dumps(verification.seal({**other, "baseline_id": "baseline" + "-" * size})))
                self.assertEqual(original_overlap.copied_constants(config), {"one digest", "another digest"})
            self.assertEqual((load.call_count, len(original_overlap._COPIED)), (9, 3))

    def test_a_workers_stop_while_the_job_s_baseline_is_read_is_not_taken_for_a_baseline_that_cannot_be_read(self):
        # The rule of execution.WORKER_STOPS again: the stop is raised once, wherever the worker's main thread
        # is, and reading the baseline for what was copied is one more such place.
        self.write("pkg/cli.py", HELP + "\n\n" + SHOW, original=HELP)
        config = self.job(docstrings_read_at_run_time=READ_AT_RUN_TIME)
        for stop in (execution.JobCancelled("Owner requested cancellation"), execution.JobHeld("The owner held the job"),
                     execution.ResourceTrackingFailed("Owned resource tracking failed: [Errno 122] Disk quota exceeded")):
            with self.subTest(stop=type(stop).__name__), \
                    patch.object(verification, "_load_baseline", side_effect=stop), self.assertRaises(type(stop)):
                original_overlap.measure(config, self.drafts, ["pkg/cli.py"])
        self.assertEqual(original_overlap._COPIED, {})  # nothing is kept of a read that did not end
        self.assertEqual(original_overlap.measure(config, self.drafts, ["pkg/cli.py"])["units"], {"pkg/cli.py": {"show": [2, 0]}})


class SettingTests(unittest.TestCase):
    FOUND = {"units": {"a.py": {"<module>": [10, 2], "load": [30, 27], "Reader.read": [9, 8], "tiny": [3, 3]},
                       "b.py": {"<module>": [6, 0], "save": [22, 5]}},
             "python": {"a.py": [900, 110], "b.py": [400, 20]}, "exempt_files": 0}

    QUIET = {"original_overlap": original_overlap.normalize(AUTO)}  # says nothing until drafts are over a limit

    def config(self, **setting):
        """A job that sends files over a limit back once, unless ``setting`` says how often."""
        return {"original_overlap": original_overlap.normalize({**REFUSING, **setting})}

    def test_a_job_tells_and_measures_from_the_first_call_and_refuses_no_save_unless_its_owner_says_so(self):
        # Before: a job ran under "auto" with one refusal: its first author was told nothing, drafts
        # over a limit were sent back, and their rewrite cost an author call and a controller round.
        self.assertIsNone(original_overlap.normalize(None))
        self.assertEqual(original_overlap.setting({}), original_overlap.DEFAULT)
        self.assertEqual((original_overlap.DEFAULT["mode"], original_overlap.DEFAULT["max_rewrites"]), ("on", 0))
        self.assertEqual((original_overlap.DEFAULT["max_percent"], original_overlap.DEFAULT["max_function_percent"]), (40, 60))
        self.assertEqual(original_overlap.normalize("on"), original_overlap.DEFAULT)
        self.assertEqual(original_overlap.normalize({}), original_overlap.DEFAULT)  # an object names what differs
        self.assertEqual(original_overlap.normalize("auto"), {**original_overlap.DEFAULT, "mode": "auto"})
        drafts = {"a.py": "a-1", "b.py": "b-1"}
        for config in ({}, {"original_overlap": original_overlap.normalize("on")}):
            progress = {}
            self.assertTrue(original_overlap.active(config, progress))  # told from the first call
            self.assertIn("40 percent", original_overlap.prompt_note(config, progress))
            self.assertEqual(original_overlap.feedback(config, progress, self.FOUND)["percent"], 56)  # measured and told
            self.assertEqual(original_overlap.exceeded(config, self.FOUND), ["total", "functions"])  # over both limits
            self.assertTrue(original_overlap.observe(config, progress, self.FOUND))
            self.assertIsNone(original_overlap.gate(config, progress, self.FOUND, drafts))  # and saved all the same
            self.assertEqual((progress, original_overlap.held(progress), original_overlap.waiting(progress)), ({}, False, False))
            self.assertEqual(original_overlap.owner_record(config, self.FOUND)["percent"], 56)  # the owner's to read
        # The refusal is one setting away.
        self.assertIsNotNone(original_overlap.gate({"original_overlap": original_overlap.normalize(REFUSING)}, {}, self.FOUND, drafts))
        for off in (False, "off", {"mode": "off"}):
            self.assertIsNone(original_overlap.setting({"original_overlap": original_overlap.normalize(off)}))
        self.assertEqual(original_overlap.normalize({"max_percent": 25, "max_function_percent": None, "function_lines": 5,
                                                     "max_rewrites": 2, "exempt": ["b/*.py", "a.py", "a.py"]}),
                         {"mode": "on", "max_percent": 25, "max_function_percent": None, "function_lines": 5,
                          "max_rewrites": 2, "exempt": ["a.py", "b/*.py"]})
        for value in ([], "sometimes", True, {"limit": 60}, {"mode": "maybe"}, {"max_percent": 0}, {"max_percent": 101},
                      {"max_percent": True}, {"max_percent": "60"}, {"max_function_percent": float("nan")},
                      {"function_lines": 0}, {"function_lines": 2.5}, {"max_rewrites": -1}, {"max_rewrites": True},
                      {"exempt": "a.py"}, {"exempt": [""]}, {"exempt": ["/abs.py"]}, {"exempt": ["./a.py"]},
                      {"exempt": ["pkg/"]}, {"exempt": ["a/../b.py"]}, {"exempt": [3]}):
            with self.assertRaises(ValueError, msg=repr(value)):
                original_overlap.normalize(value)

    def test_drafts_are_over_by_the_whole_or_by_one_function(self):
        self.assertEqual(original_overlap.exceeded(self.config(), self.FOUND), ["total", "functions"])  # 45 of 80 lines
        self.assertEqual(original_overlap.exceeded(self.config(max_percent=60), self.FOUND), ["functions"])
        self.assertEqual(original_overlap.exceeded(self.config(max_percent=60, max_function_percent=95), self.FOUND), [])
        self.assertEqual(original_overlap.exceeded(self.config(max_percent=None, max_function_percent=None), self.FOUND), [])
        self.assertEqual(original_overlap.exceeded(self.config(function_lines=40, max_percent=60), self.FOUND), [])
        few = {"units": {"a.py": {"load": [12, 12]}}, "python": {}, "exempt_files": 0}
        self.assertEqual(original_overlap.exceeded(self.config(), few), [])  # too little to say
        for unmeasured in (None, {"status": "unavailable"}):
            self.assertEqual(original_overlap.exceeded(self.config(), unmeasured), [])
        self.assertEqual(original_overlap.exceeded({"original_overlap": original_overlap.normalize("off")}, self.FOUND), [])

    def test_auto_says_nothing_until_drafts_are_over_a_limit(self):
        within = {"units": {"a.py": {"load": [40, 4]}}, "python": {}, "exempt_files": 0}
        progress = {}
        self.assertFalse(original_overlap.observe(self.QUIET, progress, within))
        self.assertEqual((progress, original_overlap.feedback(self.QUIET, progress, within)), ({}, None))
        self.assertTrue(original_overlap.observe(self.QUIET, progress, self.FOUND))
        self.assertEqual(progress, {"original_overlap": {"active": True}})
        self.assertTrue(original_overlap.observe(self.QUIET, progress, within))  # and stays told for the rest of the job
        self.assertTrue(original_overlap.active(self.config(), {}))  # "on": from the first call
        self.assertFalse(original_overlap.observe({"original_overlap": original_overlap.normalize("off")}, {}, self.FOUND))
        # One function alone turns nothing on (a few dictated lines repeat the original in any project),
        # though it is over the limit for one function.
        one = {"units": {"a.py": {"<module>": [60, 0], "configure": [12, 12]}}, "python": {}, "exempt_files": 0}
        progress = {}
        self.assertEqual((original_overlap.exceeded(self.QUIET, one), original_overlap.triggers(self.QUIET, one),
                          original_overlap.observe(self.QUIET, progress, one), progress), (["functions"], False, False, {}))
        self.assertIsNone(original_overlap.gate(self.QUIET, progress, one, {"a.py"}))
        self.assertIsNone(original_overlap.prompt_note(self.QUIET, progress))
        self.assertIn("40 percent", original_overlap.prompt_note(self.config(), {}))

    def test_each_file_is_sent_back_once_and_only_while_a_rewrite_can_follow(self):
        config, progress, drafts = self.config(), {}, {"a.py": "a-1", "b.py": "b-1"}
        self.assertIsNone(original_overlap.gate(config, progress, self.FOUND, drafts, possible=False))  # no author call is left
        self.assertEqual(progress, {})
        refused = original_overlap.gate(config, progress, self.FOUND, drafts)
        self.assertEqual((refused["reason"], refused["percent"]), ("reproduces_original", 56))
        # The refusal is about a.py: b.py, saved with it, is within the limits by itself and is not sent back.
        self.assertEqual(progress["original_overlap"], {"written": ["a.py", "b.py"], "last": ["a.py"],
                                                        "judged": ["a.py", "b.py"], "pending": {"a.py": "a-1"},
                                                        "refused": {"a.py": 1}})
        # Saved again without an author call, by an author or by a restore or merge that still holds
        # the refused file as it was: refused again, and counted no further.
        self.assertIsNotNone(original_overlap.gate(config, progress, self.FOUND, drafts))
        self.assertIsNotNone(original_overlap.gate(config, progress, self.FOUND, drafts, fresh=False))
        self.assertEqual(progress["original_overlap"]["refused"], {"a.py": 1})
        self.assertIsNone(original_overlap.gate(config, progress, self.FOUND, {"b.py": "b-1"}, fresh=False))  # it is gone
        self.assertTrue(original_overlap.waiting(progress))
        # The author was called: what it was sent back for is not judged a second time.
        original_overlap.wrote(config, progress, ["a.py"])
        self.assertFalse(original_overlap.waiting(progress))
        self.assertIsNone(original_overlap.gate(config, progress, self.FOUND, {"a.py": "a-2", "b.py": "b-1"}))
        original_overlap.saved(config, progress)
        self.assertEqual(progress["original_overlap"], {"refused": {"a.py": 1}, "written": []})
        # A file written after that is judged by itself, and its numbers are its own.
        later = {**self.FOUND, "units": {**self.FOUND["units"], "c.py": {"<module>": [10, 0], "copy": [30, 30]}}}
        files = {"a.py": "a-2", "b.py": "b-1", "c.py": "c-1"}
        self.assertIsNone(original_overlap.gate(config, progress, later, files))  # nothing was written since the save
        original_overlap.wrote(config, progress, ["c.py", "a.py"])
        refused = original_overlap.gate(config, progress, later, files)
        self.assertEqual((refused["percent"], refused["compared_lines"], [item["path"] for item in refused["listed_functions"]]),
                         (75, 40, ["c.py"]))
        self.assertEqual(progress["original_overlap"]["refused"], {"a.py": 1, "c.py": 1})
        # Its rewrite was thrown away with a save refused for another reason: it is judged again.
        original_overlap.wrote(config, progress, ["c.py"])
        original_overlap.undone(progress)
        self.assertEqual(progress["original_overlap"]["refused"], {"a.py": 1})
        self.assertIsNotNone(original_overlap.gate(config, progress, later, files))

    def test_a_small_copied_file_is_refused_again_until_an_author_call(self):
        # The refusal is about util.py alone, which is too small to be judged by itself: what was judged
        # with it is judged again as a whole, so the same drafts cannot be saved by asking twice.
        config, progress, drafts = self.config(), {}, {"core.py": "1", "util.py": "1"}
        found = {"units": {"core.py": {"own": [40, 0]}, "util.py": {"copied": [10, 10]}}, "python": {}, "exempt_files": 0}
        for _ in range(3):
            refused = original_overlap.gate(config, progress, found, drafts)
            self.assertEqual([item["path"] for item in refused["listed_functions"]], ["util.py"])
        self.assertEqual(progress["original_overlap"]["refused"], {"util.py": 1})
        self.assertIsNotNone(original_overlap.gate(config, progress, found, drafts, fresh=False))
        original_overlap.wrote(config, progress, [])
        self.assertIsNone(original_overlap.gate(config, progress, found, drafts))

    def test_a_copy_moved_into_a_file_that_was_saved_with_it_is_still_refused(self):
        config, progress = self.config(), {}
        first = {"units": {"core.py": {"copied": [40, 40]}, "util.py": {"stub": [3, 0]}}, "python": {}, "exempt_files": 0}
        self.assertIsNotNone(original_overlap.gate(config, progress, first, {"core.py": "1", "util.py": "1"}))
        self.assertEqual(progress["original_overlap"]["refused"], {"core.py": 1})
        original_overlap.wrote(config, progress, ["core.py", "util.py"])
        moved = {"units": {"core.py": {"own": [40, 0]}, "util.py": {"copied": [40, 40]}}, "python": {}, "exempt_files": 0}
        refused = original_overlap.gate(config, progress, moved, {"core.py": "2", "util.py": "2"})
        self.assertEqual([item["path"] for item in refused["listed_functions"]], ["util.py"])

    def test_more_rewrites_are_asked_of_a_file_its_author_leaves_as_it_is(self):
        twice, progress, drafts = self.config(max_rewrites=2), {}, {"a.py": "a-1", "b.py": "b-1"}
        for expected in (True, True, False):
            self.assertEqual(original_overlap.gate(twice, progress, self.FOUND, drafts) is not None, expected)
            original_overlap.wrote(twice, progress, ["b.py"])  # the author was called, and left a.py alone
        self.assertEqual(progress["original_overlap"]["refused"], {"a.py": 2})
        self.assertIsNone(original_overlap.gate(self.config(max_rewrites=0), {}, self.FOUND, drafts))
        self.assertIsNone(original_overlap.gate({"original_overlap": original_overlap.normalize("off")}, {}, self.FOUND, drafts))
        self.assertIsNone(original_overlap.gate(config := self.config(), {}, {"status": "unavailable"}, drafts))

    def test_only_a_job_that_sent_drafts_back_holds_any(self):
        self.assertFalse(original_overlap.held({}))
        self.assertFalse(original_overlap.held({"original_overlap": {"active": True, "written": []}}))
        progress = {}
        original_overlap.gate(self.config(), progress, self.FOUND, {"a.py": "1", "b.py": "1"})
        self.assertTrue(original_overlap.held(progress))
        original_overlap.wrote(self.config(), progress, ["a.py"])
        self.assertTrue(original_overlap.held(progress))  # sent back before: a rewrite that fails must not lose them
        original_overlap.released(progress)
        self.assertEqual((original_overlap.held(progress), original_overlap.waiting(progress)), (False, False))

    def test_a_refusal_names_the_share_the_limits_and_the_functions_to_write_again(self):
        refused = original_overlap.rejection(self.config(), self.FOUND)
        self.assertEqual((refused["reason"], execution._rejection_codes(refused)), ("reproduces_original", ["reproduces_original"]))
        for words in ("56 percent", "40 percent", "60 percent", ": 2."):
            self.assertIn(words, refused["message"])
        self.assertEqual({key: refused[key] for key in ("limit_percent", "function_limit_percent", "function_lines",
                                                        "percent", "compared_lines", "functions")},
                         {"limit_percent": 40, "function_limit_percent": 60, "function_lines": 8, "percent": 56,
                          "compared_lines": 80, "functions": 2})
        # The functions over their own limit first, then, the whole being over its limit, the others that repeat lines.
        self.assertEqual([(item["function"], item["percent"]) for item in refused["listed_functions"]],
                         [("load", 90), ("Reader.read", 89), ("save", 23)])
        self.assertIsNone(original_overlap.rejection(self.config(max_percent=60, max_function_percent=95), self.FOUND))

    def test_a_refusal_names_its_files_and_says_where_lines_stand_that_no_listed_function_holds(self):
        # Before: a refusal named functions alone and said that, where it names none, the repeated lines stand
        # outside functions. A file that is not Python is compared as one whole and none of its functions is
        # ever listed (code_quality._units), so the author of TypeScript was sent back without a file or a
        # function, by a sentence that was false of its files: their repeated lines stand in functions,
        # signatures and block comments alike.
        whole = {"units": {"src/stats.ts": {code_quality.FILE: [61, 30]}, "src/slug.ts": {code_quality.FILE: [15, 5]}},
                 "python": {}, "exempt_files": 0}
        progress, drafts = {}, {"src/slug.ts": "1", "src/stats.ts": "1"}
        refused = original_overlap.gate(self.config(), progress, whole, drafts)
        self.assertEqual((refused["percent"], refused["functions"], "listed_functions" in refused), (46, 0, False))
        # It is about the file that by itself is over the limit, as the job counts it sent back: not the one saved with it.
        self.assertEqual((refused["files"], progress["original_overlap"]["last"]), (["src/stats.ts"], ["src/stats.ts"]))
        self.assertIn("files names the files this is about, those that hold the most repeated lines first (src/stats.ts), "
                      "and listed_functions the functions that repeat "
                      "it most (0 of them; where it names none, the repeated lines stand outside functions, in functions "
                      "of fewer than function_lines compared lines, or in a file that is not Python, which is compared as "
                      "one whole: feedback.original_overlap says which of its lines count)", refused["message"])
        self.assertNotIn("the repeated lines stand outside functions)", refused["message"])
        # Of Python files too: the file with the functions over their limit, and a function too short to be listed
        # (tiny: three compared lines, all of them the original's) is where repeated lines stand that no name tells.
        refused = original_overlap.rejection(self.config(), self.FOUND)
        self.assertEqual(refused["files"], ["a.py"])
        self.assertIn("lines first (a.py), and", refused["message"])
        self.assertNotIn("tiny", [item["function"] for item in refused["listed_functions"]])
        # Many files: the message names the first twenty and counts the rest; the record holds them all.
        many = {"units": {"src/%02d.ts" % index: {code_quality.FILE: [10, 9]} for index in range(23)},
                "python": {}, "exempt_files": 0}
        refused = original_overlap.rejection(self.config(), many)
        self.assertEqual(refused["files"], ["src/%02d.ts" % index for index in range(23)])
        self.assertIn("src/19.ts and 3 more), and listed_functions", refused["message"])
        self.assertNotIn("src/20.ts", refused["message"])
        # The names stand with the most repeated lines first. Before, they stood in the order of their paths: of
        # 25 modules of two dictated lines and three files that hold the copied code, the message named twenty of
        # the small ones and none of the three.
        barrels = {"units": {**{"src/pkg%02d/index.ts" % index: {code_quality.FILE: [2, 2]} for index in range(25)},
                             **{"src/zz/%s.ts" % name: {code_quality.FILE: [62, 62]} for name in "abc"}},
                   "python": {}, "exempt_files": 0}
        refused = original_overlap.rejection(self.config(), barrels)
        self.assertEqual(refused["files"][:3], ["src/zz/a.ts", "src/zz/b.ts", "src/zz/c.ts"])
        self.assertIn("(src/zz/a.ts, src/zz/b.ts, src/zz/c.ts, src/pkg00/index.ts,", refused["message"])
        self.assertIn(" and 8 more), and listed_functions", refused["message"])
        # A small file that alone is over the limit does not stand for the whole: the files that hold the larger
        # part of the repeated lines are named with it (both of them: they hold the same). Before, the refusal
        # named src/tiny.ts alone, and the two files with 80 of the 83 repeated lines were named nowhere.
        small = {"units": {"src/big1.ts": {code_quality.FILE: [100, 40]}, "src/big2.ts": {code_quality.FILE: [100, 40]},
                           "src/tiny.ts": {code_quality.FILE: [3, 3]}, "src/own.ts": {code_quality.FILE: [3, 0]}},
                 "python": {}, "exempt_files": 0}
        progress, drafts = {}, {name: "1" for name in small["units"]}
        refused = original_overlap.gate(self.config(), progress, small, drafts)
        self.assertEqual(refused["files"], ["src/big1.ts", "src/big2.ts", "src/tiny.ts"])
        # What is counted as sent back stays the file over the limit by itself.
        self.assertEqual(progress["original_overlap"]["last"], ["src/tiny.ts"])
        # A refusal for one function, with the files as a whole within their limit, names the file with that
        # function and none of the files that are within every limit: they hold more repeated lines, and naming them
        # first pushed the file the refusal is about to the end of the list, and out of it among many files.
        one = {"units": {**{"src/%02d.ts" % index: {code_quality.FILE: [100, 15]} for index in range(12)},
                         "pkg/core.py": {"lookup": [10, 9]}}, "python": {}, "exempt_files": 0}
        refused = original_overlap.rejection(self.config(), one)
        self.assertEqual((refused["percent"], refused["functions"], refused["files"]), (16, 1, ["pkg/core.py"]))
        # What the author's note, the controller's guide and the tool an owner sets this with say of such a file
        # is what the comparison does with it (MeasurementTests: a file that is not Python is one unit).
        told = "every line of eight characters or more"
        for text in (prompts.text("author.feedback.original_overlap"), prompts.text("controller.guide"),
                     " ".join(mcp_server.start_execution_review.__doc__.split())):
            self.assertIn("is compared as one whole", text)
            self.assertIn(told, text)
            self.assertIn("begin with import, from, #include, class, def, async def, @ or //", text)
            self.assertIn("block comments among them", text)
        self.assertIn("none of its functions is counted in functions or named in listed_functions",
                      prompts.text("author.feedback.original_overlap"))

    def test_the_author_s_feedback_has_the_limits_the_numbers_and_what_they_mean(self):
        self.assertIsNone(original_overlap.feedback(self.QUIET, {}, self.FOUND))  # "auto", and nothing was over yet
        told = original_overlap.feedback(self.config(), {}, self.FOUND)
        self.assertEqual((told["limit_percent"], told["function_limit_percent"], told["function_lines"], told["percent"],
                          told["listed_functions"][0]["function"]), (40, 60, 8, 56, "load"))
        self.assertEqual(told["note"], prompts.text("author.feedback.original_overlap") + " "
                         + prompts.text("author.feedback.original_overlap_refused"))
        first = original_overlap.feedback(self.config(), {}, None)  # the first call: nothing written yet
        self.assertEqual(set(first), {"limit_percent", "function_limit_percent", "function_lines", "note"})

    def test_an_author_is_told_what_its_job_does_with_files_over_a_limit(self):
        # Before: every author read that files over a limit "are sent back", also in a job that sends
        # nothing back (which a job is unless its owner says otherwise). A first call then measured
        # its own drafts and went over code that worked, to get under limits no save was refused for.
        reported = "are reported to the owner with the delivery"
        for config in ({}, self.config(max_rewrites=0), {"original_overlap": original_overlap.normalize("on")}):
            prompt = original_overlap.prompt_note(config, {})
            note = original_overlap.feedback(config, {}, self.FOUND)["note"]
            for text in (prompt, note):
                self.assertIn(reported, text)
                self.assertNotIn("sent back", text)
            self.assertIn("40 percent for the files as a whole and 60 percent for a function of 8 compared lines", prompt)
            self.assertIn("Do not measure the share yourself, and do not go over code that works to lower it.", prompt)
            self.assertIn("Do not rewrite code that works to lower a number.", note)
            self.assertNotIn("write those functions", note)  # the functions it lists are no task of the call
        for rewrites in (1, 3):  # an owner who has such drafts sent back: its authors read what they always read
            config = self.config(max_rewrites=rewrites)
            prompt = original_overlap.prompt_note(config, {})
            note = original_overlap.feedback(config, {}, self.FOUND)["note"]
            self.assertTrue(prompt.endswith(
                "Files that as a whole repeat the original by more than 40 percent, or hold a function of 8 compared "
                "lines or more that repeats it by more than 60 percent, are sent back to be written again."), prompt)
            self.assertIn("are sent back when they are saved, and the numbers are reported to the owner.", note)
            self.assertTrue(note.endswith("Renaming or reformatting to lower a number is not a rewrite."), note)
            self.assertNotIn(reported, prompt + note)
        # What such a job's authors read is, character for character, what every author read before
        # (the digests are of the two texts as they were), but for one clause of the note: what is not
        # compared now includes the texts an author is told to copy unchanged; and but for two sentences
        # of it: that all of this is said of a Python file, and how any other source file is compared.
        config = self.config()
        self.assertEqual(hashlib.sha256(original_overlap.prompt_note(config, {}).encode()).hexdigest(),
                         "a2beac005a81606fd9975b14e2f2a708e0bbbdb06c0b5abb598ac6c44ab4c353")
        note, copied = original_overlap.feedback(config, {}, None)["note"], (
            " and the texts it has you copy unchanged; nor is a string literal that is, character for character, the "
            "value of a constant reference.json names under docstrings_read_at_run_time, where a plain assignment at "
            "the top level of your file binds a name to it")
        other = (" That is how a Python file that parses is compared. Any other source file (TypeScript, JavaScript, C, "
                 "C++ or shell, for example, and a Python file that does not parse) is compared as one whole: every line "
                 "of eight characters or more, white space not counted, counts, the lines of signatures, type "
                 "declarations and block comments "
                 "among them, and only lines that begin with import, from, #include, class, def, async def, @ or // are "
                 "left out; none of its functions is counted in functions or named in listed_functions.")
        self.assertEqual((note.count(copied), note.count(other)), (1, 1))
        self.assertEqual(hashlib.sha256(note.replace(copied, "").replace(other, "").encode()).hexdigest(),
                         "b31967d19c0eb75cfa4d6067bf85492fb858f42072695d4e68b63111540a71fd")
        # Under "auto" the same holds from the call on that is told at all, whichever the owner has.
        for quiet, said, unsaid in (({"original_overlap": original_overlap.normalize({"mode": "auto"})}, reported, "sent back"),
                                    (self.QUIET, "are sent back", reported)):
            progress = {}
            self.assertIsNone(original_overlap.prompt_note(quiet, progress))
            self.assertTrue(original_overlap.observe(quiet, progress, self.FOUND))
            for text in (original_overlap.prompt_note(quiet, progress),
                         original_overlap.feedback(quiet, progress, self.FOUND)["note"]):
                self.assertIn(said, text)
                self.assertNotIn(unsaid, text)
        # A limit the owner set to none is stated as none.
        whole = {"original_overlap": original_overlap.normalize({"max_percent": None})}
        self.assertIn("The owner's limits are none for the files as a whole and 60 percent for a function of 8 compared "
                      "lines or more.", original_overlap.prompt_note(whole, {}))
        # Either way both texts start alike: that the files are compared, how, and what the numbers are.
        for config in ({}, self.config()):
            self.assertTrue(original_overlap.prompt_note(config, {}).startswith(
                prompts.text("author.prompt.original_overlap") + " "))
            self.assertTrue(original_overlap.feedback(config, {}, None)["note"].startswith(
                prompts.text("author.feedback.original_overlap") + " "))


class OverlapJob(candidates.NextJob):
    """A frozen controller job on an original with enough code to judge, whose author can also copy it."""

    def start(self, **options):
        (self.root / "core.py").write_text(ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.original_head, self.original_source = self.git("rev-parse", "HEAD"), ORIGINAL.encode()
        with patch.object(candidates, "RUNNER", AUTHOR):
            super().start(**options)

    def core(self):
        return (self.job_dir / "authoring" / "core.py").read_text()


class JobTests(OverlapJob, unittest.TestCase):
    def test_by_default_a_copy_is_told_measured_and_saved(self):
        # Before: the first call was told nothing, and the save of drafts over a limit was refused.
        self.start(max_attempts=3)
        self.assertNotIn("original_overlap", self.config)  # nothing set: told and measured, no save refused
        called = self.call("run_agent", instructions="copy")
        self.assertEqual(set(self.seen(1)["original_overlap"]), {"limit_percent", "function_limit_percent",
                                                                 "function_lines", "note"})  # told from the first call
        # And told what this job does with files over a limit: it reports them and sends nothing back.
        for read in ((self.job_dir / "authoring/.nanolize-rewrite/prompt-1").read_text(), self.seen(1)["original_overlap"]["note"]):
            self.assertIn("are reported to the owner with the delivery", read)
            self.assertNotIn("sent back", read)
        told = called["original_overlap"]
        self.assertEqual((told["drafts"]["percent"], told["drafts"]["functions"], told["limit_percent"]), (100, 5, 40))
        saved = self.call("save_candidate", reason="A copy")
        self.assertEqual((saved["outcome"], saved["candidate_id"]), ("done", "candidate-1"))  # over 40 percent, and saved
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), ORIGINAL)
        self.assertNotIn("refused", self.progress().get("original_overlap", {}))
        # The next call reads its numbers, and what each call's drafts measured is on record with what it was lent.
        self.call("run_agent", instructions="own")
        self.assertEqual((self.seen(2)["original_overlap"]["percent"], "rejected_output" in self.seen(2)), (100, False))
        from nanolize import source_reference
        self.assertEqual([call["overlap_percent"] for call in source_reference.granted(self.job_dir)["calls"]], [100, 0])
        # A workspace's drafts are saved the same way.
        workspace = self.call("create_implementation_workspace", reason="Another try")["workspace_id"]
        self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "copy"}])
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=workspace, reason="A copy")["outcome"], "saved")

    def test_a_job_whose_author_writes_its_own_code_reads_as_it_always_did(self):
        self.start(max_attempts=3, original_overlap=AUTO)
        called = self.call("run_agent", instructions="own")
        self.assertNotIn("original_overlap", called)
        self.assertEqual(self.call("save_candidate", reason="Its own code")["outcome"], "done")
        self.call("run_agent", instructions="own util")
        self.assertNotIn("original_overlap", self.seen(2))
        self.assertNotIn("original_overlap", self.progress())

    def test_a_copy_is_noticed_told_and_refused_once(self):
        self.start(max_attempts=5, original_overlap=AUTO)
        base = self.head()
        called = self.call("run_agent", instructions="copy")
        told = called["original_overlap"]  # the drafts are over the limits: from here on the job says so
        self.assertEqual((told["drafts"]["percent"], told["drafts"]["functions"], told["limit_percent"],
                          told["function_limit_percent"]), (100, 5, 40, 60))
        self.assertEqual(sorted(item["function"] for item in told["call"]["listed_functions"]), sorted(BODIES))
        self.assertNotIn("original_overlap", self.seen(1))  # the first call was not told: nothing was known
        refused = self.call("save_candidate", reason="A copy")
        self.assertEqual((refused["outcome"], refused["reason"], refused["codes"]),
                         ("rejected", "reproduces_original", ["reproduces_original"]))
        self.assertEqual((refused["original_overlap"]["percent"], len(refused["original_overlap"]["listed_functions"])), (100, 5))
        self.assertEqual((self.core(), self.head()), (ORIGINAL, base))  # the drafts stay, and nothing was integrated
        self.assertIsNone(ledger.candidate(self.job_state()))
        self.call("run_agent", instructions="own")
        seen = self.seen(2)
        self.assertEqual((seen["rejected_output"]["reason"], seen["rejected_output"]["percent"]), ("reproduces_original", 100))
        self.assertEqual((seen["original_overlap"]["percent"], seen["original_overlap"]["limit_percent"]), (100, 40))
        self.assertNotIn("collected_alpha_3", json.dumps(seen))  # numbers and its own names: never a line of the original
        saved = self.call("save_candidate", reason="Its own code")
        self.assertEqual((saved["outcome"], saved["candidate_id"]), ("done", "candidate-2"))
        self.assertEqual((self.job_dir / "worktree" / "core.py").read_text(), OWN)
        self.assert_original_unchanged()

    def test_the_save_after_the_refused_one_goes_through_whatever_the_drafts_measure(self):
        self.start(max_attempts=5, original_overlap=AUTO)
        self.call("run_agent", instructions="copy")
        self.assertEqual(self.call("save_candidate", reason="A copy")["outcome"], "rejected")
        # Saved again without an author call: the refusal stands.
        self.assertEqual(self.call("save_candidate", reason="The same copy")["outcome"], "rejected")
        self.call("run_agent", instructions="copy util")  # the author did not write it anew
        self.assertEqual(self.call("save_candidate", reason="Still a copy")["outcome"], "done")
        self.assertEqual(self.progress()["original_overlap"], {"active": True, "refused": {"core.py": 1}, "written": []})
        # The file was sent back once: a later call that leaves it a copy is not refused for it again.
        self.call("run_agent", instructions="copy util again")
        self.assertEqual(self.call("save_candidate", reason="A copy again")["outcome"], "done")

    def test_on_tells_the_first_call_and_off_measures_nothing(self):
        self.start(max_attempts=3, original_overlap={"max_percent": 50})
        self.assertEqual(self.config["original_overlap"]["mode"], "on")
        called = self.call("run_agent", instructions="own")
        self.assertEqual(set(self.seen(1)["original_overlap"]), {"limit_percent", "function_limit_percent",
                                                                 "function_lines", "note"})
        self.assertEqual((called["original_overlap"]["drafts"]["percent"], called["original_overlap"]["limit_percent"]), (0, 50))
        self.assertEqual(self.call("save_candidate", reason="Its own code")["outcome"], "done")

    def test_a_job_that_sends_copies_back_says_so_to_its_authors(self):
        self.start(max_attempts=3, original_overlap=REFUSING)
        self.call("run_agent", instructions="own")
        self.assertIn("are sent back to be written again", (self.job_dir / "authoring/.nanolize-rewrite/prompt-1").read_text())
        note = self.seen(1)["original_overlap"]["note"]
        self.assertIn("are sent back when they are saved", note)
        self.assertNotIn("with the delivery", note)

    def test_off_measures_nothing(self):
        self.start(max_attempts=3, original_overlap=False)
        self.assertNotIn("original_overlap", self.call("run_agent", instructions="copy"))
        self.assertEqual(self.call("save_candidate", reason="A copy")["outcome"], "done")
        self.assertNotIn("original_overlap", self.progress())

    def test_an_exempt_file_is_not_compared(self):
        self.start(max_attempts=3, original_overlap={"exempt": ["core.py"]})
        called = self.call("run_agent", instructions="copy")
        self.assertEqual(called["original_overlap"]["drafts"], {"percent": None, "compared_lines": 0,
                                                                "documentation_percent": None, "functions": 0})
        self.assertEqual(self.call("save_candidate", reason="A copy of an exempt file")["outcome"], "done")

    def test_a_workspace_s_copy_is_refused_once_when_it_is_saved(self):
        self.start(max_attempts=6, original_overlap=REFUSING)
        workspace = self.call("create_implementation_workspace", reason="Another try")["workspace_id"]
        ran = self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "copy"}])
        self.assertEqual(ran["calls"][0]["original_overlap"]["drafts"]["percent"], 100)
        refused = self.call("save_workspace_candidate", workspace_id=workspace, reason="A copy")
        self.assertEqual(refused["outcome"], "blocked")
        self.assertIn("100 percent", json.dumps(refused))
        # Saved again as it is: the refusal waits for an author call in the workspace.
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=workspace, reason="A copy")["outcome"], "blocked")
        # The author is called and leaves the drafts as they are: it had its one rewrite.
        self.call("run_workspace_agents", requests=[{"workspace_id": workspace, "instructions": "copy"}])
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=workspace, reason="A copy")["outcome"], "saved")

    def test_a_workspace_is_judged_by_itself_under_auto(self):
        self.start(max_attempts=6, original_overlap=AUTO)  # the job's own drafts never triggered it
        copied = self.call("create_implementation_workspace", reason="A copy")["workspace_id"]
        own = self.call("create_implementation_workspace", reason="Its own code")["workspace_id"]
        ran = self.call("run_workspace_agents", requests=[{"workspace_id": copied, "instructions": "copy"},
                                                          {"workspace_id": own, "instructions": "own"}])
        told = {call["workspace_id"]: call.get("original_overlap") for call in ran["calls"]}
        self.assertEqual((told[copied]["drafts"]["percent"], told[own]), (100, None))
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=own, reason="Its own code")["outcome"], "saved")
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=copied, reason="A copy")["outcome"], "blocked")
        self.call("run_workspace_agents", requests=[{"workspace_id": copied, "instructions": "copy util"}])
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=copied, reason="A copy")["outcome"], "saved")
        self.assertNotIn("original_overlap", self.progress())  # the job itself tells its authors nothing yet


class FixedJobTests(unittest.TestCase):
    """The fixed pipeline: a refused copy puts the earlier drafts back and the author is called again."""
    setUp = tools.JobToolTests.setUp
    git = tools.JobToolTests.git
    write_runner = tools.JobToolTests.write_runner
    controller = tools.JobToolTests.controller
    selection = tools.JobToolTests.selection
    private = tools.JobToolTests.private
    direct_job = tools.JobToolTests.direct_job
    parts_contract = tools.JobToolTests.parts_contract
    body_runner = tools.JobToolTests.body_runner

    def run_job(self, bodies, max_attempts=3, original_overlap=AUTO):
        (self.root / "core.py").write_text(ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.parts_contract()
        self.body_runner(bodies)
        job, config = self.direct_job(self.controller(max_attempts=max_attempts, original_overlap=original_overlap))
        execution._pipeline(config)
        return self.private(job, "")

    def test_by_default_a_fixed_job_delivers_a_copy_and_says_how_much_of_it_is_the_original(self):
        # Before: the copy was refused once and its author called again to write it anew.
        job_dir = self.run_job([ORIGINAL, OWN], original_overlap=None)
        self.assertFalse((job_dir / "attempts" / "1" / "rejection.json").is_file())
        self.assertEqual((job_dir / "worktree" / "core.py").read_text(), ORIGINAL)
        self.assertEqual((job_dir / "authoring" / ".nanolize-rewrite" / "count").read_text(), "1")  # one author call
        record = json.loads((job_dir / "code-quality.json").read_text())["original_overlap"]
        self.assertEqual((record["mode"], record["percent"], record["functions"], record["limit_percent"]), ("on", 100, 5, 40))
        # Its author read what this job does with a file over a limit (a fixed job's first call has no feedback).
        read = (job_dir / "authoring" / ".nanolize-rewrite" / "prompt-1").read_text()
        self.assertIn("are reported to the owner with the delivery", read)
        self.assertNotIn("sent back", read)

    def test_a_fixed_job_refuses_a_copy_once_and_takes_the_rewrite(self):
        job_dir = self.run_job([ORIGINAL, OWN])
        refused = json.loads((job_dir / "attempts" / "1" / "rejection.json").read_text())
        self.assertEqual((refused["reason"], refused["percent"], refused["functions"]), ("reproduces_original", 100, 5))
        seen = json.loads((job_dir / "authoring" / ".nanolize-rewrite" / "seen-2.json").read_text())
        self.assertEqual(seen["rejected_output"]["reason"], "reproduces_original")
        self.assertIn("are sent back when they are saved", seen["original_overlap"]["note"])  # as this job does
        self.assertIn("are sent back to be written again", (job_dir / "authoring" / ".nanolize-rewrite" / "prompt-2").read_text())
        self.assertEqual((job_dir / "worktree" / "core.py").read_text(), OWN)
        record = json.loads((job_dir / "code-quality.json").read_text())["original_overlap"]
        self.assertEqual((record["mode"], record["percent"], record["functions"]), ("auto", 0, 0))

    def test_a_fixed_job_delivers_what_it_has_after_the_one_refusal(self):
        job_dir = self.run_job([ORIGINAL, ORIGINAL])
        self.assertTrue((job_dir / "attempts" / "1" / "rejection.json").is_file())
        self.assertFalse((job_dir / "attempts" / "2" / "rejection.json").is_file())
        self.assertEqual((job_dir / "worktree" / "core.py").read_text(), ORIGINAL)
        record = json.loads((job_dir / "code-quality.json").read_text())["original_overlap"]
        self.assertEqual((record["percent"], record["functions"]), (100, 5))  # the owner's to read

    def test_a_refusal_never_leaves_a_job_with_less_than_it_had(self):
        # The copy is sent back, and the call that was to rewrite it fails with no other to follow:
        # the job takes the drafts as they are and delivers them, as it would have without the comparison.
        (self.root / "core.py").write_text(ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.parts_contract()
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "if n > 1: sys.exit(1)\n"
            f"(root / 'core.py').write_text({ORIGINAL!r})\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        job, config = self.direct_job(self.controller(max_attempts=2, original_overlap=AUTO))
        execution._pipeline(config)
        job_dir = self.private(job, "")
        self.assertEqual(json.loads((job_dir / "attempts" / "1" / "rejection.json").read_text())["reason"], "reproduces_original")
        self.assertEqual((job_dir / "worktree" / "core.py").read_text(), ORIGINAL)
        record = json.loads((job_dir / "code-quality.json").read_text())["original_overlap"]
        self.assertEqual((record["percent"], record["functions"]), (100, 5))
        public = json.loads((job_dir / "public.json").read_text())
        self.assertEqual((public["status"], sorted(item.name for item in (job_dir / "attempts").iterdir())),
                         ("completed_with_gaps", ["1", "2", "3"]))  # the third attempt is the save of the drafts
        self.assertTrue(any("are taken as they are" in event.get("message", "") for event in public["events"]))
        self.assertTrue(any("Behavior acceptance passed" in event.get("message", "") for event in public["events"]))

    def test_with_a_verified_candidate_a_refused_repair_ends_as_any_refused_output(self):
        # The first candidate is the author's own code and fails a check. Its repair is a copy, which is
        # sent back; the call that was to rewrite it fails, and it was the last attempt. The job has a
        # verified candidate, so it delivers that one, as it does after any refused output.
        (self.root / "core.py").write_text(ORIGINAL)
        self.git("commit", "--quiet", "-am", "More code")
        self.parts_contract()
        broken = OWN.replace("return config[key] if key in config else default", "return default")
        self.assertNotEqual(broken, OWN)
        self.runner.write_text(
            "from pathlib import Path\nimport sys\n"
            "root, control = map(Path, sys.argv[1:3]); sys.stdin.read()\n"
            "counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1\n"
            "counter.write_text(str(n))\n"
            "if n > 2: sys.exit(1)\n"
            f"(root / 'core.py').write_text([{broken!r}, {ORIGINAL!r}][n - 1])\n"
            "(root / 'extra.py').unlink(missing_ok=True)\n")
        job, config = self.direct_job(self.controller(max_attempts=3, original_overlap=AUTO))
        execution._pipeline(config)
        job_dir = self.private(job, "")
        self.assertEqual(json.loads((job_dir / "attempts" / "2" / "rejection.json").read_text())["reason"], "reproduces_original")
        public = json.loads((job_dir / "public.json").read_text())
        self.assertEqual((public["status"], (job_dir / "worktree" / "core.py").read_text()), ("delivered_with_failures", broken))

    def test_a_job_without_a_refusal_still_ends_when_its_author_fails(self):
        # Nothing was sent back, so there is nothing to take: the job ends as it always did.
        self.parts_contract()
        self.runner.write_text("import sys\nsys.stdin.read()\nsys.exit(1)\n")
        job, config = self.direct_job(self.controller(max_attempts=2))
        with self.assertRaises(execution.RejectedOutputLimit):
            execution._pipeline(config)

    def test_a_refused_copy_stays_for_its_author_to_rewrite(self):
        job_dir = self.run_job([ORIGINAL, OWN])
        self.assertFalse((job_dir / "attempts" / "1" / "rejected-output").exists())  # nothing was put back

    def test_a_fixed_job_with_one_attempt_delivers_as_it_always_did(self):
        # No author call could follow a refusal, so none is made: the job is not left without a delivery.
        job_dir = self.run_job([ORIGINAL], max_attempts=1)
        self.assertFalse((job_dir / "attempts" / "1" / "rejection.json").is_file())
        self.assertEqual((job_dir / "worktree" / "core.py").read_text(), ORIGINAL)
        record = json.loads((job_dir / "code-quality.json").read_text())["original_overlap"]
        self.assertEqual((record["mode"], record["percent"]), ("auto", 100))


if __name__ == "__main__":
    unittest.main()
