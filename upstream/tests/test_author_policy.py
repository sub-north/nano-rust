# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the author's policy says of size and of documentation, and what the designers and reviewers
of tests are told of docstrings."""
import unittest

from nanolize import prompts, rewrite
from nanolize.rewrite_policy import rewrite_policy


class PolicyWordingTests(unittest.TestCase):
    def requirement(self, name, **options):
        return next(item["requirement"] for item in rewrite_policy(**options)["requirements"] if item["id"] == name)

    def test_the_size_goal_and_the_default_of_no_docstring_are_what_they_were(self):
        # For a while the policy ended the size goal at the target, asked for a docstring of every public
        # name in the author's own words and put clear code before short code (the consistency review's
        # seventh improvement). On python-dotenv that gave 66.7 percent where 49.9 had been reached, changed
        # the help text a command line prints (a click command's docstring is its help) and kept no more
        # of the original's behaviour in 627 recorded cases; the owner took it back.
        policy = rewrite_policy()
        self.assertNotIn("clarity_before_size", [item["id"] for item in policy["requirements"]])
        self.assertNotIn("below_target_is_not_a_goal", policy["objective"])
        self.assertIn("then minimize SOURCE + CONFIGURATION total tokens", prompts.text("author.policy.objective"))
        self.assertNotIn("not below it", prompts.text("author.policy.advisory"))
        rule = self.requirement("minimal_explanation")
        self.assertTrue(rule.startswith("Write comments and docstrings only for the next agent that has to use or change "
                                        "this code, and the default is none."))
        self.assertIn("a name whose signature already tells a caller what it needs gets no docstring", rule)
        self.assertIn("Keep text that is behavior (messages, help and format strings the contract requires)", rule)
        self.assertNotIn("Give every public function", rule)
        self.assertIn("with the least code and structure that satisfies them", self.requirement("own_implementation"))
        self.assertNotIn("author.feedback.undocumented", prompts.catalog()["prompts"])

    def test_the_examples_a_check_runs_from_a_docstring_are_text_of_the_original_it_carries_over(self):
        # Before: the policy forbade examples and the original's words without exception, while a failed
        # doctest of a production docstring told the repair to restore the original's examples.
        rule = self.requirement("minimal_explanation")
        self.assertIn("Two texts of the original are such behavior and are carried over unchanged. The first is the "
                      "examples of a docstring that a retained check runs as a doctest", rule)
        # Every call is lent the file and its index names the objects, so every author copies them.
        # Before: only a repair after such a check had failed, and under a setting that lent nothing the
        # policy said "Without a lent file, do not invent examples for it".
        self.assertIn("where .nanolize-rewrite/reference.json or a failed obligation names an object under "
                      "docstring_examples, copy every example of that object's docstring (each call and the output it "
                      "expects) unchanged from the original file you are lent, and keep the rest of the docstring in your "
                      "own words. Never invent examples for it.", rule)
        self.assertNotIn("Without a lent file", rule)
        self.assertIn(rule, rewrite.contract_wording()["instructions"])

    def test_a_docstring_the_program_itself_reads_is_the_second_text_of_the_original_that_is_copied(self):
        # Before: the examples were "the one exception". The rule said to keep text that is behavior and, five
        # times over, not to carry over the original's docstrings; authors of a command line that parses its
        # options out of a class docstring kept the options and reworded their help, which checks compare.
        rule = self.requirement("minimal_explanation")
        self.assertIn("The second is a docstring that the program itself reads when it runs, to print it as help or to "
                      "parse its options out of it, with the string constants it joins to one", rule)
        self.assertIn("where .nanolize-rewrite/reference.json names an object or a constant under "
                      "docstrings_read_at_run_time, copy that object's whole docstring (also where docstring_examples "
                      "names it) and that constant's whole value from the original file, character for character", rule)
        self.assertTrue(rule.endswith("These are the two exceptions to the rules above against examples and against the "
                                      "original's words."))
        self.assertNotIn("one exception", rule)
        # Every other text that forbids copying a docstring names both, so none contradicts the rule, and each
        # names the second by the list an author is given: no other docstring and no other string constant "the
        # program reads" is meant.
        listed = ("the docstrings and string constants that .nanolize-rewrite/reference.json lists as read by the "
                  "program itself")
        for graph in (False, True):
            self.assertIn("(the docstring examples a check runs, and " + listed + ") are the exception",
                          self.requirement("own_implementation", graph=graph))
        instructions = "\n".join(rewrite.contract_wording()["instructions"])
        self.assertIn("(the policy names the two exceptions: the docstring examples that a check runs, and " + listed + ")",
                      instructions)
        self.assertIn("(the policy names the two texts that are copied unchanged: the docstring examples a check runs, and "
                      + listed + ")", prompts.text("author.prompt.conduct"))
        self.assertIn("do not copy their source beyond the two texts named above, do not import or execute them",
                      self.requirement("source_separation"))
        # The list is what an author copies, and nothing beside it. A docstring that the reading of the source
        # does not see (one read under a name only known when the program runs, one a library reads) is not
        # named and stays under the older rule for text that is behavior. For a while the policy went on: such a
        # docstring's "wording is behavior all the same, and you keep it as the original has it". On a project
        # whose developer script reads the docstring of every member of a class through getattr, the author
        # then copied 27 more docstrings of that class, which nobody had asked for.
        self.assertIn("Keep text that is behavior (messages, help and format strings the contract requires)", rule)
        told = [prompts.text(name) for name in prompts.entries() if name.startswith("author.")]
        told += [item["requirement"] for graph in (False, True) for item in rewrite_policy(graph=graph)["requirements"]]
        told += [instructions, rewrite.DOCSTRING_EXAMPLES]
        for text in told:
            for back in ("as the original has it", "need not be all", "need not be every such text",
                         "behavior all the same", "the policy says what holds for one it missed"):
                self.assertNotIn(back, text)
        # What the list holds is said where the list is, with what the index counts beside it.
        use = prompts.text("author.source_reference.use")
        self.assertIn("The list holds what a reading of the source found that code of the capabilities you are asked to "
                      "keep reads, and omitted_docstrings_read_at_run_time, when present, counts the objects and "
                      "constants of these files that it leaves out for its length. That text is behavior: copy each "
                      "such docstring whole", use)
        self.assertIn("docstrings_read_at_run_time the docstrings and string constants that, as a reading of the source "
                      "found, code of the capabilities you are asked to keep reads when it runs: of the source, those "
                      "examples, docstrings and constants alone are copied unchanged.",
                      prompts.text("author.source_reference.use.performance"))
        # The copied constant is known by its text, in a plain assignment at a file's top level: what an author
        # is promised there is what the comparison with the original does (code_quality._python_units).
        self.assertIn("and the value into a constant that a plain assignment at the top level of one of your files binds "
                      "to that string literal: such a literal, unchanged, is not compared with the original either",
                      prompts.text("author.source_reference.use"))
        self.assertIn("nor is a string literal that is, character for character, the value of a constant reference.json "
                      "names under docstrings_read_at_run_time, where a plain assignment at the top level of your file "
                      "binds a name to it", prompts.text("author.feedback.original_overlap"))
        for name in ("author.source_reference.use", "author.source_reference.use.performance",
                     "author.feedback.original_overlap"):
            self.assertIn("docstrings_read_at_run_time", prompts.text(name), name)
        self.assertIn("Of the source, two things are copied.", prompts.text("author.source_reference.use"))
        self.assertIn("unless .nanolize-rewrite/reference.json names the object under docstrings_read_at_run_time as "
                      "well, whose whole docstring is copied", rewrite.DOCSTRING_EXAMPLES)
        for text in (*(entry["text"] for name, entry in prompts.entries().items() if name.startswith("author.")),
                     rewrite.DOCSTRING_EXAMPLES):
            for gone in ("one exception", "One thing is copied", "the one text", "their examples alone"):
                self.assertNotIn(gone, text)

    def test_the_policy_has_one_wording_in_which_the_author_may_read_the_lent_original_and_copies_nothing(self):
        # Before: a second wording for a job that lends no file ("Use only frozen semantic knowledge ..."), and
        # under the first one the first implementation was written "from the frozen semantic knowledge alone".
        with self.assertRaises(TypeError):
            rewrite_policy(reference=False)
        self.assertNotIn("author.policy.source_separation.never", prompts.catalog()["prompts"])
        rule = self.requirement("source_separation")
        self.assertIn("The original production files that the verifier lends a call are under "
                      ".nanolize-rewrite/reference/, read-only", rule)
        # A repair outside a job (standalone_repair) is lent none, and the policy is its author's too.
        self.assertIn("(a call that is lent none finds no such directory)", rule)
        self.assertIn("do not copy their source beyond the two texts named above, do not import or execute them, and "
                      "change nothing there", rule)
        self.assertIn("Original tests, legacy fixtures, history and raw verification evidence remain verifier-owned.", rule)
        self.assertNotIn("alone", rule)
        for graph in (False, True):
            own = self.requirement("own_implementation", graph=graph)
            self.assertIn("do not write its files, function bodies, comments or docstrings down, from the lent files or "
                          "from memory", own)
            self.assertIn("with the least code and structure that", own)

    def test_a_lent_resource_file_is_delivered_as_the_original_has_it_and_every_text_on_copying_says_so(self):
        # Before: the index of the lent files said of a resource (a manual page, a template, a data file beside a
        # capability's source) that "a check may compare" it as it is, and in the same note "Do not copy files"
        # and "Two things are copied"; the prompt, the contract and the policy closed their exceptions at the two
        # texts. No text said what to do with such a file: an author that held to the ban wrote it anew or left
        # it out, and one that delivered it acted against four texts.
        import tempfile
        from pathlib import Path
        from nanolize import code_quality
        from nanolize.code_size import _tokenizer
        use = prompts.text("author.source_reference.use")
        self.assertIn("which a check may compare as they are. Where the project does no more with one of them than "
                      "read, print or install it as it is (a manual page, a template, a data file, a script for another "
                      "program such as a shell completion), and your implementation, a file the job keeps "
                      "(carried_files) or a check (a failed one names it as missing_file) does that, it is data: put "
                      "it into your workspace at its path with "
                      "the original's content, unchanged, because a candidate holds it only when an author delivers "
                      "it.", use)
        # "No more" is said of the file and of the project, not of one reader: a build file or a module in
        # another language that a test opens is read by that test and built or compiled by the project, so it
        # is none of these and falls under the next sentence alone; a completion script that the user's shell
        # runs is no more than installed by the project. For a while the sentence read "Where your implementation, a
        # file the job keeps or a check only reads ... one of them", which by its letter held for such a file
        # as soon as a check read it, beside the next sentence that has the author write it.
        self.assertNotIn("only reads, prints or installs one of them", use)
        # The author's own code is one reader of three, and the same condition holds for each: only read,
        # printed or installed as it is. A table beside the source of a capability an author writes and of
        # one the job keeps whole is lent to that author, and nothing else brings it into a candidate (no call
        # writes the kept capability, and scope_baseline counts on what an author is lent); a check that opens
        # a file by its path is told as missing_file. For a while the condition was "your implementation"
        # alone, by which such a file stayed under the ban on copying. A listed file that is compiled,
        # imported or run stays the author's to write whoever else opens it: "only" keeps it out, and the next
        # sentence says what is done with it. An author that is not lent the kept file cannot see what that
        # file reads: it learns of it when a check names the file.
        from nanolize import scope_baseline, source_reference
        kept = {"selection": {"kept": ["written", "kept"]},
                "manifest": {"carry": ["pkg/vendor.py"], "capabilities": [{"id": "written"}, {"id": "kept"}]},
                "capabilities": [{"id": "written", "files": ["pkg/api.py"]}, {"id": "kept", "files": ["pkg/vendor.py"]}],
                "inventory": {"pkg/api.py": {"lines": 3}},
                "size_measurement": {"inventory": {"pkg/api.py": {"category": "source", "tokens": 10},
                                                   "pkg/vendor_table.json": {"category": "configuration", "tokens": 50}},
                                     "excluded_files": {"pkg/vendor.py": {"category": "carried", "sha256": "x", "bytes": 1}}}}
        seal = {"protected_files": ["pkg/vendor.py"], "frozen_test_modules": []}
        self.assertEqual(source_reference.listing(kept, ["written"], sealed=seal)[2], ["pkg/vendor_table.json"])
        self.assertEqual(scope_baseline.kept_alone(kept, seal["protected_files"]), {})
        # The list holds every file beside the source that is not counted as source: code in another language and
        # build files too (a Cython module, a component, CMakeLists.txt), which the overlap comparison never reads.
        # Before, every file of the list was called data to deliver unchanged; such a file is the author's to write.
        # What decides is what the program does with the file, not its language: a script that the program only
        # installs for another program (a shell completion) is data, one that it runs is part of the implementation.
        # Before, such a script fell under both sentences. The examples are files the list really holds.
        self.assertIn("Where one of them is compiled, imported or run as part of your implementation, in a language "
                      "the job does not count as source (a Cython module, a web component, an awk or Lua script that "
                      "your code runs), or builds the project (CMakeLists.txt, meson.build), it is no data: write it "
                      "yourself like the rest of your implementation, and do not copy it.", use)
        self.assertNotIn("Such a file is data, not code", use)
        self.assertNotIn("the comparison with the original does not read it", use)
        # The ban is on the source, and the two texts are the exceptions among the source.
        self.assertIn("Do not copy source files, function bodies, comments or docstrings from them", use)
        self.assertNotIn("Do not copy files", use)
        fast = prompts.text("author.source_reference.use.performance")
        # A call for performance reads this wording in place of use, and its feedback is where a count finding's
        # missing_file is told: it names the same three readers, the examples of what is data (a script for
        # another program among them, the one kind that looks like code), "unchanged", and that the other kind
        # is not copied: the policy no longer says any of it a second time. "belongs in", not "stays in": a
        # file a test could not open is not there yet.
        self.assertIn("one that the project does no more with than read, print or install it as it is (a manual page, a "
                      "template, a data file, a script for another program), where your implementation, a file the job "
                      "keeps or a test (a finding names it as missing_file) does that, belongs in your workspace at its "
                      "path with the original's content, unchanged, and one that is compiled, imported or run as part of "
                      "your implementation, or builds the project, is yours to write like the rest, not to copy", fast)
        self.assertIn("missing_file, where such a finding has it, is a file the test could not open",
                      prompts.text("author.feedback.performance.guidance"))
        self.assertIn("do not copy the source: take from it only what makes that work as fast", fast)
        self.assertNotIn("do not copy them", fast)
        # The three texts that forbid copying forbid it of the source, as use does, and count the two texts of
        # the source: the index says what is done with a listed file, once, beside the list, and the ban does
        # not reach a data file. For a while each of the three named the data files as a third exception and
        # the policy said what the list holds and what is done with each kind, in about ninety-five words that
        # an author read in its prompt, twice in contract.json (the policy and the tail of the instructions),
        # in its feedback and in the knowledge package, and once more in the index. A repair outside a job
        # reads the same policy and has no such list.
        conduct, instructions = prompts.text("author.prompt.conduct"), "\n".join(rewrite.contract_wording()["instructions"])
        self.assertIn("Do not copy source files, function bodies, comments or docstrings from", conduct)
        self.assertIn("Do not copy a source file, a function body, a comment or a docstring from them", instructions)
        for graph in (False, True):
            self.assertNotIn("resource", self.requirement("source_separation", graph=graph))
        # The contract's first instruction names no text as the one that has an author copy: the two texts are
        # the policy's, a data file is the index's.
        self.assertIn("Apart from what you are told to copy unchanged, everything you deliver is your own generated code.",
                      rewrite.contract_wording()["instructions"][0])
        for text in (use, fast, conduct, instructions, self.requirement("source_separation")):
            for gone in ("Two things are copied.", "under resources where your code reads", "Do not copy files",
                         "Do not copy a file,", "do not copy them"):
                self.assertNotIn(gone, text)
        # What the note promises is what the comparison does: of drafts that hold a resource and a source file
        # with the original's bytes, it counts the source file's lines as the original's and reads no resource.
        with tempfile.TemporaryDirectory(prefix="resource-copy-") as base:
            files = {"pkg/tool.py": "def render(page):\n    title = page.strip().upper()\n    lines = title.splitlines()\n"
                                    "    return lines[0] + ' of the manual'\n",
                     "pkg/tool.1": ".TH TOOL 1\n.SH NAME\ntool \\- a command that prints its manual page\n"}
            for side in ("original", "drafts"):
                for name, text in files.items():
                    path = Path(base, side, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
            counted = {"pkg/tool.py": {"category": "source"}, "pkg/tool.1": {"category": "configuration"}}
            found = code_quality.original_overlap(Path(base, "drafts"), sorted(files), Path(base, "original"), counted,
                                                  _tokenizer())
        self.assertEqual(sorted(found["units"]), ["pkg/tool.py"])
        self.assertEqual(found["exempt_files"], 0)


class DocstringAssertionWordingTests(unittest.TestCase):
    """A docstring is documentation: a test may not hold the rewritten project to one the program does not read."""

    def said(self, name):
        return prompts.entries()[name]["text"]

    def test_a_designer_is_told_not_to_assert_on_a_docstring_or_to_show_one_in_a_scenario(self):
        # Before: nothing said whether a docstring is behavior. Designed tests compared one with a sentence,
        # took its length or read it with inspect.getdoc, and failed on candidates that write their own.
        rule = self.said("test_designer.prompt")
        self.assertIn("A docstring that the project's source writes for one of its names is documentation, not behavior: do "
                      "not assert that the name has one or what it says, and do not compute with one (its length, its "
                      "lines, a part of it), whether it is read as __doc__, with inspect.getdoc or through the built-in "
                      "help().", rule)
        # Not a docstring the project makes when it runs: that a decorator carries one over is what it does.
        self.assertIn("A docstring that the project gives an object when it runs (a decorator that carries one over to "
                      "what it wraps, a class it generates) is a result like any other.", rule)
        # Judged by the leaf a designer is given, which is all it is told of the selection: a docstring that
        # some other part of the original parses is no exception for this leaf's tests.
        self.assertIn("The exception is a docstring that this leaf's own code prints or parses when it runs", rule)
        # Of the designer's own tests: an original test that reads such a docstring is migrated as it asserts.
        self.assertIn("in a test of your own design, test that through what the leaf prints or accepts, not by "
                      "reading the docstring", rule)
        self.assertIn("No scenario function returns or prints a docstring that the project's source writes for one of its "
                      "names (read as __doc__, with inspect.getdoc or through the built-in help())",
                      self.said("test_designer.scenarios"))

    def test_an_original_test_that_asserts_on_a_docstring_stays_unverified_instead_of_being_migrated(self):
        migration = self.said("test_designer.migration")
        # Of a public name's docstring only: an assertion on an internal name's is about internal state, as it
        # was, and a test that asserts nothing else may still be left out.
        self.assertIn("Nor is an assertion of an original test that reads the docstring which the project's source writes "
                      "for a public name", migration)
        self.assertIn("unless this leaf's own code prints or parses that docstring. A test with an assertion that is left "
                      "out for this reason is listed in unverifiable with that reason, never in excluded and in no "
                      "file's migrates, and what else it asserts is written as a test of the leaf.", migration)
        # The reviewers account for it the same way: no file stands for such a test, so it is never counted as
        # migrated, and it is not left out as internal state. Before: a reviewer was told that leaving the
        # assertion out is no reason for a veto, which counted as migrated what its designer lists as unverified.
        review = self.said("test_reviewer.migration")
        self.assertIn("An original test that asserts on the docstring which the project's source writes for a public name "
                      "is not migrated at all, unless the code of the leaf the file is for "
                      "prints or parses that docstring: its designer is told to list it as unverifiable, "
                      "where it stays unverified. Veto a file that stands for such a test, for the function that does, "
                      "whether that function kept the assertion or left it out.", review)
        self.assertNotIn("neither is one that reads a docstring", review)
        exclusions = self.said("test_reviewer.exclusions")
        self.assertIn("Reject it as well when the test asserts on the docstring which the project's source writes for a "
                      "public name", exclusions)
        # Which names are public is said after it, for a graph-contract manifest: any other name's is internal state.
        self.assertIn("is about internal state", self.said("test_reviewer.exclusions.external_contract"))
        self.assertIn("so the test stays unverified too", exclusions)

    def test_a_reviewer_vetoes_a_docstring_assertion_and_the_revision_may_take_it_out(self):
        review = self.said("test_reviewer.prompt")
        self.assertIn("Veto a test, too, that asserts that a docstring which the project's source writes for one of its "
                      "names exists or what it says, or that computes with one (__doc__, inspect.getdoc, the built-in "
                      "help()), unless the code of the leaf the test is for prints or parses that docstring when it runs", review)
        # Designer and reviewer mean the same docstrings: one the project gives an object at run time is a result.
        self.assertIn("A docstring that the project gives an object when it runs (a decorator that carries one over, a "
                      "class it generates) is no such text: a test that asserts on it tests what the project does.", review)
        # That the value passed on the original is no defence, though asserted values count as confirmed.
        self.assertIn("that such an assertion passed on the original does not make it behavior", review)
        self.assertIn("when a function returns or prints a docstring that the project's source writes for one of its names "
                      "(__doc__, inspect.getdoc, the built-in help()) and that the code of the file's leaf neither "
                      "prints nor parses", self.said("test_reviewer.scenarios"))
        self.assertIn("only where the code of the named capability prints or parses the docstring",
                      self.said("test_reviewer.exclusions"))
        # Neither role is told which capabilities a job keeps, so no clause asks them to judge by that.
        for name in ("test_designer.prompt", "test_designer.migration", "test_reviewer.prompt", "test_reviewer.scenarios",
                     "test_reviewer.migration", "test_reviewer.exclusions"):
            for unseen in ("the program itself", "selected capabilities"):
                self.assertNotIn(unseen, self.said(name), name)
        for name in ("test_designer.prompt", "test_designer.scenarios", "test_designer.migration", "test_reviewer.prompt",
                     "test_reviewer.scenarios"):
            self.assertNotIn("help)", self.said(name), name)  # the built-in function, not a program's help
        # Before: a revision was told never to remove an assertion, which this veto could not be answered under.
        revision = self.said("test_designer.revision")
        self.assertIn("an assertion or a scenario function that reads a docstring", revision)
        self.assertIn("do not weaken or remove an assertion to satisfy the reviewer, other than one on a docstring that "
                      "the reason names, which is taken out", revision)


if __name__ == "__main__":
    unittest.main()
