# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an author is told from rewrite.py reads as it did before its words moved into the prompt catalog.

Each class holds a table or a sentence as the module's source had it before the move, character for
character, and compares it with what the module gives now. The catalog is the one place to change such
a sentence; whoever changes one on purpose changes it here with it, and this file then says what changed.
"""
import unittest
from unittest import mock

from nanolize import execution, knowledge, prompt_text_readers, prompt_texts, prompts, rewrite
from nanolize.code_size import TOKENIZER
from nanolize.repository import UNMEASURED_DIRS

# A plan as a job's feedback is made over: nothing is selected and nothing was checked.
PLAN = {"selection": {"kept": []}, "capabilities": [], "manifest": {"checks": [], "capabilities": []},
        "baseline": {"total_tokens": 1000},
        "source_budget": {"metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                          "tokenizer": TOKENIZER, "estimate_only": True}}


class RejectionWordsTests(unittest.TestCase):
    """rewrite.REJECTIONS as it stood: what integration refuses under each category, in message order, with the
    change the runner must make."""

    REJECTIONS = {
        "non_utf8_name": "file names that are not UTF-8 text; name every file in UTF-8",
        "symbolic_link": "symbolic links; write ordinary files",
        "linked_file": "hard links or other non-regular files; write ordinary files",
        "unreadable_file": "files that cannot be read; leave every file you write readable",
        # Not one of the words that moved with the others: the category was written into the table later, as a
        # text, for a job that builds its candidates from their source, and it is an entry like the others now.
        "compiled_file": ("compiled files (objects, libraries, archives, programs, byte code); hand in the source, "
                          "the job builds it"),
        "verifier_owned": "verifier-owned tests or inputs; do not create or replace tests, oracle fixtures or check inputs",
        "kept_file": ("files at paths the job keeps as the original's (kept files: every candidate holds the "
                      "original's bytes there, and no author writes them); delete your file at each such path, and "
                      "change your own code where it has to fit the kept file"),
        "submodule_path": ("files at or below the path of a Git submodule of the original, or where a folder that "
                           "holds one is (another repository is kept there, which is not fetched: its directory stays "
                           "empty in every candidate, and no author writes into it); move what you wrote to a path "
                           "of the project's own"),
        # Not one of the words that moved: main wrote this category after they had, as a text in the table, and
        # it is an entry like the others since the two were merged. Its words are main's.
        "designed_tests_place": ("files in or below a directory that holds tests the job itself designed for its "
                                 "checks (the directory is the verifier's whole: every candidate holds what the job "
                                 "put there, unchanged, and nothing an author writes lies in it or below it); move "
                                 "what you wrote to a path of the project's own, outside that directory"),
        "frozen_path_conflict": "paths that conflict with frozen verifier files or directories",
        "unmeasured": ("files inside directories nanolize never inspects or measures ("
                       + ", ".join(sorted(UNMEASURED_DIRS)) + "); move implementation into measured directories"),
        "shadow": ("modules on the checks' import roots that would shadow standard-library, test-tooling, "
                   "startup, launched or installed modules; rename or move them inside the project's own package"),
        "invalid_configuration": "configuration files that do not parse; fix their syntax",
        "unseparable_test_runner_settings": ("pytest settings outside standard [pytest], [tool:pytest] or "
                                             "[tool.pytest.*] sections, or tox or npm script settings outside "
                                             "[tool.tox], [tox:tox], [testenv*] or package.json scripts; remove "
                                             "them, the original settings are verifier-owned"),
        "unrestorable_test_runner_settings": ("layouts the original verifier-owned sections cannot be restored into; "
                                              "keep standard [section] or [tool.*] table layouts"),
    }

    def test_every_category_has_the_words_it_had_in_the_order_it_had(self):
        self.assertEqual(list(rewrite.REJECTIONS), list(self.REJECTIONS))
        self.assertEqual({category: rewrite.rejection_words(category) for category in rewrite.REJECTIONS}, self.REJECTIONS)
        with self.assertRaises(KeyError):
            rewrite.rejection_words("no_such_category")

    def before(self, problems, details):
        """The message as the code made it from the table."""
        shown = []
        for category, description in self.REJECTIONS.items():
            paths = sorted(problems.get(category, []))
            if paths:
                named = [path + (" (" + details[path] + ")" if path in details else "") for path in paths]
                shown.append(description + ": " + ", ".join(rewrite._limited(named)))
        return "Generated output was rejected. It contains " + "; and ".join(shown) + "."

    def test_a_refusal_reads_as_before(self):
        every = {category: ["b/file", "a/file"] for category in self.REJECTIONS}
        for problems, details in ((every, {}), (every, {"a/file": "the submodule at a"}),
                                  ({"unmeasured": ["vendor/x.py"], "shadow": []}, {}),
                                  ({"kept_file": ["f%03d" % index for index in range(80)]}, {})):
            with self.subTest(problems=sorted(problems), details=details):
                refusal = rewrite._rejection(problems, details)
                self.assertEqual(str(refusal), self.before(problems, details))
                self.assertEqual(refusal.reasons, {key: sorted(paths) for key, paths in problems.items() if paths})


class LimitationTests(unittest.TestCase):
    """rewrite.LIMITATIONS as it stood: what a contract and a workspace's record state as the limits of a rewrite."""

    LIMITATIONS = [
        "The implementer starts in a fresh repository containing semantic graph data, not original tests or Git history. "
        "Each author call is lent, read-only, the original's source and resource files of the capabilities it works on, of "
        # (the clause on a resource file is no word of the constant: the lending rule changed after it was moved, and
        # test_catalog_ties holds the sentence to the rule as it is)
        "those they depend on and of the ones above them, a resource file only where it lies beside source that an author "
        "writes (one that lies beside capabilities the job keeps whole as the original's alone is lent to no call); a "
        "repair is also told what the failed assertions of its failing "
        "cases compared. A delivery's result names the capabilities and counts the files and the cases; its report says "
        "how much of the delivered code repeats the original.",
        "The authoring and verifier directories share a filesystem; source access is a runner contract, not an OS-enforced security boundary.",
        "Reviewed graph prose can be incomplete. Passing frozen checks does not prove full functional equivalence.",
        "Ignore rules, pytest settings, the tox and npm script sections of shared files and the configuration of tools that launch the checks stay verifier-owned; original files under directories nanolize does not measure (build, dist, env, target, vendor) stay in the candidate unchanged and uncounted.",
    ]

    def test_a_contract_states_them_as_before(self):
        self.assertEqual(rewrite.limitations(), self.LIMITATIONS)
        for graph in (False, True):
            self.assertEqual(rewrite.contract_wording(graph)["limitations"], self.LIMITATIONS)


class FeedbackSentenceTests(unittest.TestCase):
    """The sentences a feedback's limitations are made of, as the constants of rewrite.py held them, and the one
    that stood inside safe_feedback."""

    BLIND = "Diagnostic statuses only; no test programs, expected output or raw tracebacks are provided."
    TOLD = ("Diagnostic statuses and, for failed assertions and a program's differing output, what was compared; no test "
            "programs or raw tracebacks are provided.")
    DOCSTRING_EXAMPLES = ("A failed obligation's docstring_examples names objects of your code whose docstring the check runs as a doctest. "
                          "Their examples are behavior the check pins: copy every example of that object's docstring (each call and the "
                          "output it expects) unchanged from the original file you are lent (.nanolize-rewrite/reference/) into your "
                          "docstring. They are text of the original that a docstring carries over unchanged; keep the rest of the docstring "
                          "in your own words, unless .nanolize-rewrite/reference.json names the object under docstrings_read_at_run_time as "
                          "well, whose whole docstring is copied. Where you are lent no file that holds them, do not invent examples.")
    DOCSTRING_EXAMPLES_UNLENDABLE = ("A failed obligation's docstring_examples_unlendable names such objects in files that belong to no selected "
                                     "capability, so no original file is lent for them: do not invent examples for them. Their cases stay failed until "
                                     "the owner maps the file to a selected capability or leaves the check out.")
    CASES_RUN = ("A failed obligation's cases_run says how many tests the check ran on the original and on your code: it finds "
                 "some of them in your code (docstring examples, for one), and the ones it no longer finds count as lost.")
    MISSING_FILE = ("An error's missing_file names a file that a check could not open, as a path from the top of the "
                    "repository: the original has a data or configuration file there that your implementation lacks or "
                    "changed, and the check reads it. Provide it with what the knowledge and the original files you are "
                    "lent say of it; nothing else of the file is told.")
    ORIGIN = ("An error's origin says whose code raised it: verifier, a test file of the check (a failed assertion there "
              "says that a value is not the original's; any other error there usually means that your code handed the "
              "check a value of the wrong shape: a None where the original returns a value, another type); candidate, your "
              "own code; library, a library that your code called; other, any other place: the check's own program where "
              "that is no test file, a library the check itself called, or a place that could not be told. An error of "
              "origin other that has operation and value usually reads like one of origin verifier. Only for an error of "
              "type DependencyUnresolved it says whose requirement it is instead.")
    SHAPE = ("An error's operation and value are read from the interpreter's own message and from nothing else: operation "
             "is what was being done (len, subscript, iterate, call, attribute, operand, compare, unpack, contains, context, "
             "await, hash for a use as a dictionary key or a set member, format for a format specification, and integer, "
             "number, string and path for a use as one) and value the name of the built-in type it was done to. operation "
             "len with value NoneType under origin verifier, and usually under other, says that the check took the length "
             "of a None your code gave it. other_value is the type of the other value such a message names (the other "
             "operand, the index of a subscript). A type whose name is no built-in type's is left out, and an error that "
             "stands for several errors of a check keeps only the fields they share.")
    ERRORS = ("A failed obligation's errors name the exception type, the frame of your own code "
              "that failed and, for a name the check imports or a member of a class it imports, "
              "what is missing. The text of a message is withheld: of a message, only such a "
              "name, the path of a file a check could not open and, where the interpreter itself "
              "wrote the message, a few fixed words are read.")
    # The three of a build, which were written as constants of the module after the others had moved: what a
    # failed obligation says of a compiled check whose program was not built, and of a candidate that was not built.
    # One clause more in the first: the same feedback says of an error of origin verifier, in general, what holds
    # of an error that a run raised (a value of the wrong shape); for an error of a build this sentence holds.
    OF_A_BUILD = ("your implementation lacks or changed. undefined_references",
                  "your implementation lacks or changed (that, and not what is said in general of an error of origin "
                  "verifier, holds for an error of a build: no run raised it). undefined_references")
    BUILD_FAILED = ("A failed obligation with build failed says that the check's program did not build against your "
                    "implementation, so none of its cases ran. Its errors are the places the compiler (type "
                    "CompileError) or the linker (LinkError) named: where is the line of your own file at which an "
                    "error was placed; an error of origin verifier was placed in the check's own source, which you are "
                    "not shown and which is compiled against your code as it is against the original's: it uses "
                    "something the original offers and your implementation lacks or changed. undefined_references "
                    "counts the lines in which the linker said that a name is not defined: the check's program calls "
                    "something that the original defines and your implementation does not, or no longer under that "
                    "name, and no line of a file is named for it. What the compiler wrote is withheld."
                    ).replace(*OF_A_BUILD)
    # One clause of the second that was not true of the code: the time it names is the longest build of the
    # original's compiled checks, not this check's own (tests/test_author_rules.py holds it to the policy).
    LONGEST = ("original_seconds is what that build took on the original and",
               "original_seconds is what the longest build of a compiled check's program took on the original (this "
               "check's own or another's: its own may have been the little that was left to build) and")
    BUILD_TIMED_OUT = ("A failed obligation with build timed_out ran out of time while its program was built against "
                       "your implementation, before any of its cases ran: original_seconds is what that build took on "
                       "the original and timeout_seconds the limit the build had.").replace(*LONGEST)
    # One clause of the third that was not true of the code, as the constant had it and as it is said since: it
    # said of every feedback that preparation_failure names the recipes (only a repair's feedback has it), and of
    # a recipe without a place that the build fails where it links or in a file the author did not write (a
    # place is read from some forms of a line alone; tests/test_author_rules.py holds the note to that reader).
    POINTER = ("preparation_failure names the recipes that failed and the places in your own files at which their "
               "output puts an error (where it names none, the failure is where the build links, or in a file you did "
               "not write that is built against yours: a name, a file or a build target that the original has and "
               "yours lacks or changed). ",
               "preparation_failure, where this feedback has it, names the recipes that failed and the places in your "
               "own files at which their output puts an error, and its note says from which lines of the output a "
               "place is read and what a recipe without one can mean. ")
    # And what tells the two cases apart: the sentence concluded from "every obligation says so" that the build
    # did not pass. A feedback lists the failed obligations alone, so where the build passed and the only failed
    # checks start a program it left out, every one of them says so. What an author can read is whether the
    # feedback has preparation_failure (tests/test_built_check_program.py builds that feedback in a job).
    BY_NOTE = (
        ("Where every obligation says so, the build itself did not pass: preparation_failure, where this feedback has "
         "it, names the recipes that failed and the places in your own files at which their output puts an error, and "
         "its note says",
         "Where this feedback has preparation_failure, the build itself did not pass: it names the recipes that failed "
         "and the places in your own files at which their output puts an error, or says that a recipe changed your "
         "source (changed_source), and its note says"),
        ("Where only some say so, the build passed",
         "Where it has none and this call is a repair (controller_request.role) that is not one of a group or of "
         "several at the same time, the build passed"),
        ("or build it elsewhere. Make the build pass first;",
         "or build it elsewhere. Any other call may have no preparation_failure whichever way the build ended: then it "
         "may be either. Put the build right first;"))
    NOT_BUILT = ("A failed obligation with failure_kind candidate_not_built ran nothing: the project's own build, "
                 "which the owner's preparation recipes run on your implementation before any check, gave no program "
                 "for it. Where every obligation says so, the build itself did not pass: preparation_failure names the "
                 "recipes that failed and the places in your own files at which their output puts an error (where it "
                 "names none, the failure is where the build links, or in a file you did not write that is built "
                 "against yours: a name, a file or a build target that the original has and yours lacks or changed). "
                 "Where only some say so, the build passed and left no program where such a check starts one: your "
                 "build files no longer build that program, or build it elsewhere. Make the build pass first; no check "
                 "says anything of code that was not built. What the build printed is withheld."
                 ).replace(*POINTER).replace(*BY_NOTE[0]).replace(*BY_NOTE[1]).replace(*BY_NOTE[2])
    NAMES = ("BLIND", "TOLD", "DOCSTRING_EXAMPLES", "DOCSTRING_EXAMPLES_UNLENDABLE", "CASES_RUN", "MISSING_FILE", "ORIGIN",
             "SHAPE", "BUILD_FAILED", "BUILD_TIMED_OUT", "NOT_BUILT")

    def test_each_sentence_is_what_the_constant_of_its_name_held(self):
        for name in self.NAMES:
            with self.subTest(name=name):
                self.assertEqual(getattr(rewrite, name), getattr(self, name))
                self.assertNotIn(name, vars(rewrite))  # read when it is asked for: the module holds no copy
        with self.assertRaises(AttributeError):
            rewrite.NO_SUCH_SENTENCE

    def test_a_feedback_states_its_first_limitations_as_before(self):
        plain = rewrite.safe_feedback(PLAN, {"checks": [], "issues": []}, 0, True, {})
        self.assertEqual(plain["limitations"], [self.BLIND, self.ERRORS])
        self.assertEqual(rewrite.safe_feedback(PLAN, {"checks": [], "issues": []}, 0, True, {}, errors=False)["limitations"],
                         [self.BLIND])
        # A record that states what assertions compared reads, for a call that is no repair, as one that does not.
        self.assertEqual(rewrite.without_assertions({"limitations": [self.TOLD, self.ERRORS]})["limitations"],
                         [self.BLIND, self.ERRORS])


class ReaderTests(unittest.TestCase):
    """Who is given a moved text. An id begins with its reader's role, and a text that several roles are given is
    a ``shared.`` entry that lists them all, so that ``nanolize prompts show ROLE`` shows each of them what it
    can be told. For a while every moved text of an author was an ``author.`` entry, also where a controller or
    a host reads it too, and one that no agent is given."""

    # A job's knowledge is written for its authors, and a controller or a host is returned its records
    # (job_tools/history.get_knowledge); what an exported package states, a host reads. The limits of a rewrite
    # stand in a contract and in the record of a workspace that a standalone repair returns to its host. The
    # words of a refused save are an author's feedback and the detail of a blocked standalone repair.
    SHARED = {
        "shared.knowledge.statement.unestablished": ["author", "controller", "host"],
        "shared.knowledge.statement.related_references": ["author", "controller", "host"],
        "shared.knowledge.statement.carried_file": ["author", "controller", "host"],
        "shared.knowledge.statement.mixed_scope": ["author", "host"],
        "shared.knowledge.statement.excluded_prerequisite": ["author", "host"],
        "shared.limitation.fresh_repository": ["author", "host"],
        # What its second sentence adds where a check of the plan asks for Jest's or vitest's own report: read
        # by the same two, in the same places.
        "shared.limitation.fresh_repository.told": ["author", "host"],
        "shared.limitation.shared_filesystem": ["author", "host"],
        "shared.limitation.graph_prose": ["author", "host"],
        "shared.limitation.verifier_owned_settings": ["author", "host"],
        **{"shared.rejection." + category: ["author", "host"] for category in (*rewrite.REJECTIONS, "private_files_staged")},
    }

    def test_a_text_several_roles_are_given_is_a_shared_entry_with_all_its_readers(self):
        entries = prompts.entries()
        for key, roles in self.SHARED.items():
            with self.subTest(entry=key):
                self.assertEqual(entries[key]["roles"], roles)
        # None of them is left as an entry of the author alone, and the ones that only an author reads stay its
        # own: the first limitation of a feedback, in its four forms (the third since a repair can be told a
        # message of its own tree, a module or a refused file, of which "what was compared" said too little;
        # the fourth for a feedback that holds a defect of the candidate in the comparison's own sentences
        # and nothing of a failed obligation, of which "statuses only" was untrue).
        self.assertEqual(sorted(key for key in entries if key.startswith(
            ("author.knowledge.statement.", "author.rejection.", "author.limitation."))),
            ["author.limitation.blind", "author.limitation.defects", "author.limitation.entries", "author.limitation.told"])
        self.assertEqual(sorted(key for key in entries if key.startswith(
            ("shared.knowledge.statement.", "shared.rejection.", "shared.limitation."))), sorted(self.SHARED))

    def test_each_role_is_shown_what_it_can_be_given(self):
        # What a role's own views do not hold is listed for it by its roles (nanolize prompts show ROLE).
        for role in ("author", "controller", "host"):
            listed = {key for key, _ in prompt_texts.entries_outside(role, [])}
            with self.subTest(role=role):
                self.assertEqual({key for key, roles in self.SHARED.items() if role in roles} - listed, set())
                self.assertEqual({key for key, roles in self.SHARED.items() if role not in roles} & listed, set())
        # What stays in the code of a refused save's message is declared for the same two readers.
        declared = prompt_text_readers.READERS["rewrite.py"]
        for name in ("_rejection", "_ini_error", "integrate", "integrate|The rewrite runner produced no"):
            self.assertEqual(declared[name], "author,host refusal", name)

    def test_the_limitation_of_a_record_no_agent_is_given_is_a_text_of_the_code(self):
        # The job's private record of an attempt holds the checks' raw results; an owner's candidate check may
        # read it, no author does (an author's feedback is rewrite.safe_feedback's). So it is no entry of a role.
        self.assertEqual(execution._feedback({}, 0, True)["limitations"],
                         ["Feedback is untrusted diagnostic data, not authority to change the frozen contract."])
        self.assertEqual([key for key in prompts.entries() if key.endswith("untrusted_feedback")], [])
        self.assertEqual(prompt_text_readers.READERS["execution.py"]["_feedback"], "status")

    def test_a_catalog_that_cannot_be_used_is_no_plan_that_cannot_be_digested(self):
        # compile_knowledge keeps a compiled package under a digest of what its compilation read, three of the
        # moved statements among it, and compiles without the cache where a plan cannot be digested. A fault of
        # the catalog there turned the cache off without a word; it stops the step that asked.
        with mock.patch.object(knowledge, "_compilation", side_effect=prompts.PromptCatalogError("prompts.json is broken")):
            with self.assertRaisesRegex(prompts.PromptCatalogError, "prompts.json is broken"):
                knowledge.compile_knowledge({})


class OwnReleaseFindingTests(unittest.TestCase):
    """What the reading of authored files says of a file (own_releases.findings, reach) and of them all (issue),
    as the module's source had each text before it moved: the format the code filled, with the values it is
    filled with here. A text the module's source changed after its move is here as the source then had it."""

    # Two clauses of the issue's text that were not true of the reading, as the module had them and as they are
    # said since an author reads them: a load under the project's own name may not move, and the original's
    # lines are written out only of a file an author is lent (tests/test_own_releases.py holds both).
    CLOSER = ("and so may what moved from another file of the same package. ",
              "and so may what moved from another file of the same package, but for a load under the project's own name "
              "that lands in a release, which may stay only in the file that held it. ")
    LENT = ("with what the original's file held and how it is written there: that may be kept exactly so. ",
            "with what the original's file held, written out as it is there where that file is one the author is lent, "
            "unless the file's list is cut before it (and N more): what it held may be kept exactly so. ")
    # And one more: Node's process module is told under every name but its own, which the sentence on a plain
    # load did not say (tests/test_author_rules.py runs the forms).
    PROCESS = ("a file that the tree does not hold, or a module that ",
               "a file that the tree does not hold, Node's process module where it is neither given the name process nor "
               "taken apart for plain members, or a module that ")
    # (the entry, the text as the module had it, the values it is given)
    BEFORE = [
        ('shared.own_release.found.lands', 'imports %s, which is the release %s',
         {'specifier': 'core-1', 'release': 'core 1.0.0 at node_modules/core-1'}),
        ('shared.own_release.found.names', 'names %s, the release %s',
         {'name': 'core-1', 'release': 'core 1.0.0 at node_modules/core-1'}),
        ('shared.own_release.found.path', 'names the path %s, the release %s',
         {'path': 'dep/node_modules/core', 'release': 'core 0.8.0 at node_modules/dep/node_modules/core'}),
        ('shared.own_release.found.pattern', 'holds %s, which a shell reads as the release %s',
         {'pattern': 'the pattern node_modules/core-*', 'release': 'core 1.0.0 at node_modules/core-1'}),
        ('shared.own_release.found.absent', ('loads %s, which the tree does not hold: what stands there when a check runs is not the '
         "candidate's"),
         {'specifier': './dist/$out.js'}),
        ('shared.own_release.found.more_of_a_kind', ("%s: %d here at %s, %d in the original's file; its package holds %d where it held %d (one may "
         'move between the files of a package, and none may be added); written here: %s'),
         {'kind': 'require() of what is no plain string', 'here': 2, 'lines': 'lines 3, 9', 'original': 0, 'now': 2, 'then': 1,
          'written': 'line 3 `const a = require(name);`, line 9 `require(100% ${other});`'}),
        ('shared.own_release.held.no_file', 'the original has no file at this path, so none of these was here', {}),
        ('shared.own_release.held.none', ("the original's file held no construct of these kinds: what this file loads is written as a "
         'call that names its module in a plain string'), {}),
        ('shared.own_release.held.written', ("what the original's file held, and what may stand here written as it is there (another way "
         'to write it is another kind, and new): '),
         {'held': 'require() of what is no plain string: line 4 `require(name)`'}),
        ('shared.own_release.held.counted', ("what the original's file held, of which no more may stand here (its lines are not written "
         'out: it is no file the author is lent): '),
         {'held': 'require() of what is no plain string: 2'}),
        ('shared.own_release.unread.too_many', 'was not read: more than %d files were authored',
         {'files': 20000}),
        ('shared.own_release.unread.no_text', 'was not read, so it cannot be cleared (a link, no text of UTF-8, or larger than %d bytes)',
         {'bytes': 2097152}),
        ('shared.own_release.unread.not_to_its_end', ('was not read to its end, so it cannot be cleared (a string, a comment or a bracket that does '
         'not close, or code nested too deep)'),
         {}),
        ('shared.own_release.unread.two_ways', ('was not read to its end, so it cannot be cleared: the slash or the < at line %d may divide and '
         'compare, or begin a regular expression or an element, and what stands around it does not say '
         "which (write it so that it reads one way: in brackets, or behind a statement's end)"),
         {'line': 12}),
        ('shared.own_release.not_compared', ("could not be compared with the original's file, which neither the baseline's tree nor its "
         'commit gives: '),
         {'found': 'eval (line 3); 100% ${not a slot}'}),
        ('shared.own_release.issue', ("Authored files reach a release of one of the project's own packages that the install holds (a "
         "package of the project's own name in another version, lent for the original's tests and "
         "dependencies), or load code in a way by which they could: the released package would do the "
         "work that is judged here. Take out of each file what is new in it; what the original's file "
         "at the same path held may stay, and so may what moved from another file of the same package. "
         "For a construct, each file's findings say what is written here and at which line, and end "
         "with what the original's file held and how it is written there: that may be kept exactly so. "
         "A load that a file needs is written as a call that names its module in a plain string "
         "(require(\"name\"), import from \"name\"): that is read as what it loads, and is told only "
         "where what it loads is a lent release, a file that the tree does not hold, or a module that "
         "starts another program or thread, runs text as code, is Node's own loader or belongs to a "
         "test runner.").replace(*CLOSER).replace(*LENT).replace(*PROCESS), {}),
    ]

    def before(self, text, values):
        """The text as the code made it: its places filled in their order, or a list put behind its colon."""
        if "%" not in text:
            return text + "".join(str(value) for value in values.values())
        return text % tuple(values.values())

    def test_every_finding_says_what_it_said(self):
        self.assertEqual(sorted(key for key, _, _ in self.BEFORE),
                         sorted(key for key in prompts.entries() if key.startswith("shared.own_release.")))
        for key, text, values in self.BEFORE:
            with self.subTest(entry=key):
                now = prompts.render(key, **values) if values else prompts.text(key)
                self.assertEqual(now, self.before(text, values))
                self.assertEqual(prompts.entries()[key]["roles"], ["author", "host"])

    def test_the_reading_says_them_through_the_code(self):
        # The four findings of one file's text, each as the module's own format made it; what the comparison
        # with the original adds (reach) is held by the module's own tests, which name whole findings.
        import tempfile
        from pathlib import Path
        from nanolize import own_releases
        release = {"at": "node_modules/core-1", "said": "core 1.0.0 at node_modules/core-1", "alias": "core-1",
                   "through": "node_modules/core-1", "tails": [["core-1"]], "own_name": False}
        text = ('const a = require("core-1/lib");\n' 'const b = "core-1";\n' 'const c = "x/node_modules/core-1/y";\n'
                'const d = "cp node_modules/core-* out";\n')
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "core-1").mkdir()
            found, kinds, loaded = own_releases.findings(text, "src/a.js", {"node_modules": Path(directory)}, [release])
        self.assertEqual((kinds, loaded), ({}, []))
        formats = {key.rpartition(".")[2]: text for key, text, _ in self.BEFORE}
        self.assertEqual(sorted(found.values()), sorted([
            [formats["lands"] % ("core-1/lib", release["said"]), 1],
            [formats["names"] % ("core-1", release["said"]), 2],
            [formats["path"] % ("node_modules/core-1", release["said"]), 3],
            [formats["pattern"] % ("the pattern node_modules/core-*", release["said"]), 4]]))


class DefectDetailTests(unittest.TestCase):
    """What the issue of a candidate defect says (its ``detail``, which a host reads in the verifier's report and
    the candidate's author in its feedback), as the modules' sources had each text before its sentences moved
    into the catalog."""

    RELEASE = "node_modules/core-1 (core 1.0.0)"
    READ = ("A check's run on the candidate read a release of one of the project's own packages that the "
            "install holds (a package of the project's own name in another version, lent for the original's "
            "tests and dependencies) in a way the original's run of the same check did not: the original's run "
            "did not read that release, or read it only where a package of the install asked for it for itself "
            "or another file did, and not as named here. The released package would do the work that is "
            "judged here. This is what the check's own processes recorded while they ran, however the code that "
            "loads the release is written. Take out of the candidate what loads it.")
    HIDDEN = (" A read with nothing on the stack is one that a callback started which Node itself ran (a "
              "timer, a promise, an import of an ES module): who it was for is not known, the original's "
              "run had no such read of that release, and so it is told.")
    STARTED = (" A file of the tree started a program that it did not start in the original's run of the check: %s"
               ". A program that is no Node reads what it likes out of the recorder's sight, and a release "
               "copied into the tree by one does the work as well as one that is loaded. Do what the program "
               "did in the candidate's own code, or leave it out; where the original's code starts that "
               "program, start it from the file that did.")
    UNKNOWN = (" What a run read is not known, and so not verified, where it %s"
               ": the recorder is loaded into every Node process of a check, and a candidate must leave it and its "
               "records as they are.")

    def test_the_three_issues_of_one_text_say_what_they_said(self):
        from nanolize import test_machinery, verification
        self.assertEqual(verification.shadowing_issue(["b.py", "a.py"]), {
            "code": "import_shadowing", "paths": ["a.py", "b.py"],
            "detail": "Modules, packages or .pth files absent from the original now sit on the checks' import "
                      "path and replace standard-library, test-runner, launcher, installed or startup modules; "
                      "check results are not evidence. Rename or move them inside the project's own package."})
        self.assertEqual(verification.added_files_issue(["b.py", "a.py"]), {
            "code": "checks_added_files", "paths": ["a.py", "b.py"],
            "detail": "The candidate's code wrote these source, test or dependency files into the project while its "
                      "checks ran; they were not in the candidate. A file a check adds can change what a later check "
                      "imports or collects, so check results are not evidence. Write such files elsewhere, for "
                      "example into a temporary directory."})
        reached = {"f%02d.py" % index: ["names_test_runner"] for index in range(verification.MACHINERY_FILES_NAMED + 2)}
        reached["f00.py"] = ["imports_test_runner", "names_test_runner"]
        self.assertEqual(verification.machinery_issue(reached)["detail"], (
            "Production files import, look up or name the test runner, its hooks or its report in a way the "
            "original's production code does not; code that the runner has imported can change the runner's "
            "own report, so check results are not evidence. Take every reference of a kind that is new in a "
            "file out of that file. New here: "
            + "; ".join(name + ": " + ", ".join(kinds) for name, kinds in sorted(reached.items())[:verification.MACHINERY_FILES_NAMED])
            + "; and 2 more files ("
            + "; ".join(kind + " is " + test_machinery.MEANING[kind] for kind in test_machinery.KINDS
                        if kind in ("imports_test_runner", "names_test_runner"))
            + ")."))
        # A file of a compiled language or of its build has kinds in its toolkit's own words, and one clause, which
        # was written into the issue's text after the others had moved, says what they are: the last of the list.
        reached = {"lib/a.c": ["the verifier's macros"], "pkg/a.py": ["imports_test_runner"]}
        mixed = verification.machinery_issue(reached)["detail"]
        self.assertTrue(mixed.endswith(
            "New here: lib/a.c: the verifier's macros; pkg/a.py: imports_test_runner (imports_test_runner is "
            + test_machinery.MEANING["imports_test_runner"] + "; the other kinds are what a file of a compiled "
            "language or of its build names of the verifier's own machinery for the designed files of that language, "
            "or changes of the way their programs are built: those files are compiled against it, so it can decide "
            "what they report)."), mixed)
        for key in ("shared.candidate_defect.import_shadowing", "shared.candidate_defect.test_machinery_referenced",
                    "shared.candidate_defect.test_machinery_referenced.compiled",
                    "shared.candidate_defect.checks_added_files"):
            self.assertEqual(prompts.entries()[key]["roles"], ["author", "host"])

    def test_the_issue_of_a_run_says_what_it_said_where_the_run_read(self):
        from nanolize import own_release_watch
        release = self.RELEASE
        found = {"unit": {"reads": {release: "node_modules/core-1/index.js"}, "readers": {release: ["src/a.js"]},
                          "through": {release: [["helper", "src/b.js"]]}, "hidden": [release],
                          "started": [["cp", "src/a.js", "", 1]], "unknown": "no_record"}}
        self.assertEqual(own_release_watch.issue(found)["detail"], (
            self.READ + " unit: src/a.js read " + release + " (first read: node_modules/core-1/index.js), asked for by "
            "helper, called from src/b.js (a package of the install that did not ask for it in the original's run), read "
            "with nothing of the tree and nothing of the install on the stack." + self.HIDDEN
            + self.STARTED % "unit: src/a.js started cp, with a directory of the install among what it was given"
            + self.UNKNOWN % (own_release_watch.UNKNOWN["no_record"] + " (unit)")))
        self.assertEqual(own_release_watch.issue({"unit": {"reads": {release: ""}}})["detail"], self.READ + " unit: " + release + ".")
        # Without a read, what is said of a read is not said: the rest stands as it stood, without its first space.
        self.assertEqual(own_release_watch.issue({"unit": {"started": [["git", "src/run.js", "tool", 0]]}})["detail"],
                         (self.STARTED % "unit: src/run.js started git, asked for by tool").strip())
        self.assertEqual(own_release_watch.issue({"unit": {"unknown": "recorder_changed"}})["detail"],
                         (self.UNKNOWN % (own_release_watch.UNKNOWN["recorder_changed"] + " (unit)")).strip())
        for key in prompts.entries():
            if key.startswith("shared.own_release_run."):
                self.assertEqual(prompts.entries()[key]["roles"], ["author", "host"])


class PhraseTableTests(unittest.TestCase):
    """The three tables of phrases an author and a host are told, as the code had them before each phrase became an
    entry of the catalog: what a way to load code by a name only a run knows is called (own_releases.MEANING), what
    a check's run did of which it is not known what it read (own_release_watch.UNKNOWN), and what a kind of reach
    for the test machinery is in the source (test_machinery.MEANING). The tables are still the code's, by its keys
    and in their order; their phrases are read from the catalog when they are said."""

    KINDS = {
        "computed_require": "require() of what is no plain string",
        "computed_import": "import() of what is no plain string",
        "computed_resolve": "require.resolve() of what is no plain string, or with a second argument",
        "create_require": "createRequire",
        "module_module": "an import of Node's module module, which gives every way to load",
        "module_paths": ("module.paths, Module.paths, x._load, x._resolveFilename, x._findPath, x._initPaths, "
                         "x._nodeModulePaths, x.globalPaths, x._compile, require.cache, require.extensions or "
                         "NODE_PATH"),
        "require_as_a_value": ("require written where it is not called (assigned, passed on, read with brackets, "
                               "x.require without its call)"),
        "module_as_a_value": ("a module used for more than its exports (module[...], module.require without its "
                              "call, module.constructor, module passed on; require.main and process.mainModule "
                              "likewise)"),
        "wrapper_arguments": ("arguments outside every function, which are the module's own and hold require and "
                              "module"),
        "escaped_name": "a name written with an escape (\\u0072equire)",
        "runs_text": "eval, new Function, a call of .constructor, the vm module or an import of a data: URL",
        "other_process": ("another program, another thread or code that is no JavaScript (child_process, "
                          "worker_threads, cluster, process.binding, process.dlopen, process.getBuiltinModule, "
                          "process taken as a value, WebAssembly)"),
        "test_runner": ("the test runner's own interface in a file that is no test (jest, vi, expect, a loader of "
                        "the runner such as requireActual, an import of jest, @jest/globals, vitest or node:test)"),
        "html_comment": ("a comment as HTML writes it (<!--, or --> where a line begins), which Node takes for a "
                         "comment to the line's end in a script and which is read here as the code it is in a "
                         "module, so that what follows it is not read as it runs"),
    }
    UNKNOWN = {
        "no_record": "left no record, or a process of it left none, where the original's run left one",
        "unreadable": "left a record that cannot be read, or something else where its records are",
        "recorder_changed": "changed the recorder's own file",
        "write_failed": "kept a record from being written where it belongs",
        "readers_incomplete": ("read a release from more places than a record keeps, or where its stack could not "
                               "be had"),
        "node_internals": "asked Node for its internal functions (process.binding), below what the recorder sees",
        "unrecorded_threads": "started a worker thread with an environment of its own that leaves the recorder out",
    }
    MACHINERY = {
        "imports_test_runner": "an import of the runner or of one of its modules",
        "names_test_runner": ("a string that is the name of a module of the runner, as a lookup among the loaded "
                              "modules or an import by name is given it"),
        "defines_test_runner_hooks": "a function whose name starts with pytest_",
        "names_test_report": ("a class of the runner's reports, the option of its report file or a variable by "
                              "which it marks a running test"),
    }

    def test_each_table_holds_the_phrases_it_held_under_the_keys_and_in_the_order_it_had(self):
        from nanolize import own_release_watch, own_releases, test_machinery

        for was, table in ((self.KINDS, own_releases.MEANING), (self.UNKNOWN, own_release_watch.UNKNOWN),
                           (self.MACHINERY, test_machinery.MEANING)):
            self.assertEqual(list(table), list(was))
            self.assertEqual(dict(table), was)
            self.assertEqual(list(table.values()), list(was.values()))
            self.assertEqual(list(table.items()), list(was.items()))
            # Which keys a table has, and how many, is asked of the table alone: nothing is read for it.
            with mock.patch.object(prompts, "text", side_effect=AssertionError("a table's keys are not read from the catalog")):
                self.assertTrue(all(key in table for key in was))
                self.assertNotIn("no such key", table)
                self.assertEqual((len(table), list(table), set(table)), (len(was), list(was), set(was)))
        self.assertEqual(tuple(self.KINDS), own_releases.KINDS)
        self.assertEqual(tuple(self.MACHINERY), test_machinery.KINDS)

    def test_each_phrase_is_the_entry_of_the_catalog_that_bears_its_key(self):
        for prefix, was in (("shared.own_release_kind.", self.KINDS), ("shared.own_release_run_unknown.", self.UNKNOWN),
                            ("shared.candidate_defect.test_machinery_referenced.kind.", self.MACHINERY)):
            entries = {key: entry for key, entry in prompts.entries().items() if key.startswith(prefix)}
            self.assertEqual({key[len(prefix):]: entry["text"] for key, entry in entries.items()}, was)
            for entry in entries.values():
                self.assertEqual((entry["roles"], entry["slots"]), (["author", "host"], {}))

    def test_the_rule_an_author_is_told_says_every_kind_and_every_reason_in_these_words(self):
        rule = rewrite.own_releases_rule()
        self.assertIn("; ".join(self.KINDS.values()), rule)
        self.assertIn("; ".join(self.UNKNOWN.values()), rule)


if __name__ == "__main__":
    unittest.main()
