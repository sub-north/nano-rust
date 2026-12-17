# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lock "no refusal reaches a producer untold".

A test designer's file and an author's work are refused or voided under a reason code. A code
whose rule no instruction states is a refusal its producer could not have avoided: it costs a
round, a repair or a leaf's test, and says nothing to the next session either. The catalog
declares these codes in one table (prompts.reason_codes): for each, who enforces it, for which
ecosystems, and how its producer is told. This module holds the table to the code:

- every word of the modules that refuse that stands where a reason code can stand is a row of the
  table that names that module, or is named below with what it is (so a new code cannot be added
  to those modules without a row, nor pass on the row of another module, producer or ecosystem);
- every row is found by that reading and names modules that refuse its producer's work;
- a telling is the words of an entry: the row gives them and the entry holds them, so a sentence
  that is taken out or reworded takes its row with it;
- a telling is read by the session whose work can be given the code. The test renders what a
  designer's and an author's session read before they write, for every fact that decides it, and
  a row that some such session does not reach says so (``gap``);
- a row without a telling ("run only", "untold", "nobody asked") says why, and its code is on a
  list here;
- "local check" is what the producer's program prints for work that breaks the rule, shown by
  running it;
- a telling is what a producer reads BEFORE it writes. The words it reads when its work is refused
  (the rejection's own sentence, a note of feedback, the instructions for a correction) are a
  row's ``said``: they come too late to avoid the refusal, so a code that only its refusal
  explains is "run only", with the entry of those words in ``said``.

What the lock cannot show is that the words cover the rule the code enforces: that is for the
reader of a change to judge, and the table says where to look. What its reading of the modules
does not see is said in the table's own description: above all a code of one word, which is seen
only where a place below names the table, the set or the call it stands in.
"""

import ast
import inspect
import itertools
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import ecosystems, languages, leaf_test_design, performance, prompts

SOURCE = Path(__file__).resolve().parents[1] / "src" / "nanolize"
# A reason code as the modules write one: lower-case words joined by underscores.
WORD = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+\Z")
# Where a string names a field of a record and no code: the name a mapping is asked for, and an attribute's.
# (Not the name a mapping is given a first value under, setdefault: a list of refused paths is kept so.)
FIELD_CALLS = frozenset({"get", "pop"})
ATTRIBUTE_CALLS = frozenset({"getattr", "hasattr", "setattr", "delattr"})
# A part of a code in a string that is put together when the code runs: words with an underscore at an end,
# or around the place a value is put in.
PART = re.compile(r"(?:[a-z0-9]+_)+\Z|(?:_[a-z0-9]+)+\Z|_?(?:[a-z0-9]+_)*(?:%s|\{\})(?:_[a-z0-9]+)*_?\Z")

# The modules that refuse or void a producer's work, each with the places in it where its codes stand:
#   ("all",)            every word of the file that stands where a code can stand (words), with the words that
#                       the names it takes from other modules of the package hold (imported);
#   ("all", "keys")     the same, the keys of all its mappings included (a gate keeps its codes in one);
#   ("function", name)  every such word inside one function, for a file that mostly does something else;
#   ("value", key)      what a written mapping of the file holds under ``key``: the reason of a rejection;
#   ("table", NAME)     the keys of the mapping NAME of the module, which gives each code its sentence;
#   ("returned", name)  the keys of the mapping the function ``name`` returns, where the sentences are read
#                       from the prompt catalog when the table is asked for;
#   ("names", NAME)     every string of the set NAME of the module;
#   ("call", name)      the first argument of every call of ``name``, the function that makes an issue.
# The gates, the design and its trial and the knockouts are read whole: a designed file's codes are put
# together there in many ways (a list, a pair of code and condition, a constant, a key). The author's judge
# makes every issue through one function and keeps its refusals in one table, so those are what is read
# there; of the modules that mostly run a job, only the functions that refuse.
READ = {
    "design_static.py": [("all", "keys")],
    "design_static_es.py": [("all", "keys")],
    "graph_contract.py": [("all",)],
    "es_contract.py": [("all",)],
    "leaf_test_design.py": [("all",), ("returned", "_KNOCKOUT_NOTES"), ("returned", "_ES_KNOCKOUT_NOTES")],
    "leaf_test_validity.py": [("all",)],
    "es_knockout.py": [("all",)],
    # The gates of a designed file of a compiled language (check_file: what is refused before any build, in
    # sentences). None holds a code today: the design puts its one code, refused_before_build, on what they
    # say. Each is read whole, so that a code written into one of them needs its row.
    "compiled/cpp.py": [("all",)],
    "compiled/rust.py": [("all",)],
    "compiled/go.py": [("all",)],
    # The gate of a benchmark file of a compiled language (Compiled.gate): it puts the path's two codes and
    # refused_before_build on what the toolkit's check_file says and on a file that names the verifier's own
    # places. Read whole, so that a code written into a generator needs its row.
    "benchmark_generators.py": [("all",)],
    # The generator of the benchmark files of ES modules. Its gate (Node.gate) puts on a benchmark file the
    # path's two codes, what the static gate of a vitest or Jest file says, and its own two: a test in the
    # file, and anything else the file takes from a test runner; borrowed puts imports_benchmark_file on a
    # test file that imports from one. Read whole, so that a code written into the generator needs its row.
    "es_benchmarks.py": [("all",)],
    # The reader of such a file (functions: what is wrong with the form of a bench_ function, in sentences).
    # It holds no code today: the design puts invalid_benchmark_function on what it says. Read whole, so
    # that a code written into it needs its row.
    "es_bench.py": [("all",)],
    "rewrite.py": [("all",), ("table", "REJECTIONS")],
    "original_overlap.py": [("all",)],
    # (Every issue of the verifier goes through _issue today; one written out as a mapping is read under its key,
    # as in the comparison below.)
    "verification.py": [("call", "_issue"), ("function", "compare_result"), ("table", "UNVERIFIED_REASONS"),
                        ("value", "code")],
    # The comparison puts most issues on its report through _issue; one that it writes out as a mapping is read
    # under its key, and one that another module makes is that module's (a test below holds every such
    # module to this table).
    "capability_verification.py": [("call", "_issue"), ("value", "code")],
    # (The two codes of a candidate whose own preparation gave no build of it are constants there, which the
    # comparison hands on by their names: one is the reason of each of its checks, the other an issue.)
    "repair_policy.py": [("names", "FROZEN_INPUT_ISSUES"), ("names", "CANDIDATE_DEFECT_ISSUES"),
                         ("names", "CANDIDATE_NOT_BUILT"), ("names", "PREPARATION_LIMIT")],
    # The two judges of a candidate that reaches a lent release make their issue themselves, without _issue,
    # and are read whole: a second code in either, written out or held by a constant, needs its row.
    "own_releases.py": [("all",)],
    "own_release_watch.py": [("all",)],
    "execution.py": [("function", "_scope_trial"), ("function", "_drop_designs"), ("function", "_drop_breaking"),
                     ("function", "_drop_failing"),
                     ("function", "_rejection"), ("function", "_repository_rejection"),
                     ("function", "_freeze_designed_tests"), ("value", "reason")],
    "job_tools/authoring.py": [("function", "run_agent"), ("function", "_pipeline_call"), ("function", "save"),
                               ("value", "reason")],
    "job_tools/workspaces.py": [("function", "_author")],
    "standalone_repair.py": [("value", "reason")],
}
# Whose work each module refuses: a row of the other producer may not name it. (execution.py refuses both,
# by function.)
DESIGNER, AUTHOR = "test_designer", "author"
WHOSE = {
    **dict.fromkeys(("design_static.py", "design_static_es.py", "graph_contract.py", "es_contract.py",
                     "leaf_test_design.py", "leaf_test_validity.py", "es_knockout.py", "benchmark_generators.py",
                     "es_benchmarks.py", "es_bench.py"), DESIGNER),
    **dict.fromkeys(("rewrite.py", "original_overlap.py", "verification.py", "capability_verification.py",
                     "repair_policy.py", "own_releases.py", "own_release_watch.py", "job_tools/authoring.py",
                     "job_tools/workspaces.py", "standalone_repair.py"), AUTHOR),
    "execution.py": {"_scope_trial": DESIGNER, "_drop_designs": DESIGNER, "_drop_breaking": DESIGNER,
                     "_drop_failing": DESIGNER,
                     "_freeze_designed_tests": DESIGNER, "_rejection": AUTHOR, "_repository_rejection": AUTHOR},
    # A compiled language's toolkit judges both, by function: a designed file's text (check_file) and, for the
    # author's judge, what a candidate's file names of the verifier's machinery (reach).
    **{"compiled/" + language + ".py": {"check_file": DESIGNER, "reach": AUTHOR} for language in languages.compiled()},
}
# The places that judge the files of one ecosystem alone: a code that stands there needs a row for it.
ONLY = {
    ecosystems.PYTHON: ("design_static.py", "leaf_test_design.py:_contract_reasons", "leaf_test_design.py:_scenario_reasons",
                        "leaf_test_design.py:_borrowed", "leaf_test_design.py:_cut_note"),
    ecosystems.NODE: ("design_static_es.py", "es_contract.py", "es_knockout.py", "leaf_test_design.py:_es_contract_reasons",
                      "es_benchmarks.py", "es_bench.py"),
    # The designed files of a leaf of a compiled language (a row names the language where it names an
    # ecosystem: languages.compiled): the language's own gate, and the three functions of the design that
    # judge such a file before a build, name it rightly and say why it did not build.
    **{language: ("compiled/" + language + ".py", "leaf_test_design.py:_compiled_reasons", "leaf_test_design.py:_misnamed",
                  "leaf_test_design.py:_unbuilt") for language in languages.compiled()},
}

# The places that judge the files of several ecosystems, each with those ecosystems and, for a code it gives
# to the files of some of them alone, which: a code that stands there needs a row for each of its ecosystems
# that names the module. (A place of a module that ONLY names whole is held by both.)
SEVERAL = {
    # The gate of a performance file. For a file of the native generator (Python's) it judges the path, the
    # name among the project's test files and the command that starts a benchmark file; the generator of
    # another language has a gate of its own for those (its row's gate), and what follows the two holds for
    # the benchmarks of every generator.
    "leaf_test_design.py:_performance_reasons": ((ecosystems.PYTHON, ecosystems.NODE, *languages.compiled()), {
        "invalid_or_taken_path": (ecosystems.PYTHON,), "symlinked_path": (ecosystems.PYTHON,),
        "benchmarks_not_offered": (ecosystems.PYTHON,), "collected_as_test_file": (ecosystems.PYTHON,),
        # A compiled language's toolkit refuses a file without a registration before this gate reads it, and
        # says nothing of a registration's form that this gate could name.
        "no_benchmark_function": (ecosystems.PYTHON, ecosystems.NODE),
        "invalid_benchmark_function": (ecosystems.PYTHON, ecosystems.NODE)}),
    # The cap of timed functions in a job that measures what the project declares: held to a benchmark file
    # whatever generator wrote it.
    "leaf_test_design.py:_beyond": ((ecosystems.PYTHON, ecosystems.NODE, *languages.compiled()), {}),
    # The names and the sentences of a performance file's measured functions, as their generator read them.
    # Two functions of one name are found only in a Python file (a count file's tests in two classes): the
    # reader of an ES module lists a name once, and a compiled language's toolkit refuses a name that is
    # registered twice before this reader is asked.
    "design_static.py:description_reasons": ((ecosystems.PYTHON, ecosystems.NODE, *languages.compiled()),
                                             {"repeated_test_name": (ecosystems.PYTHON,)}),
}

# The places that judge the files of every design, whatever language its files are written in: the design's
# own steps, the trial, the review, the knockout's judgment, and the job's steps that take designed files out
# again. A code that stands there needs a row for every language a design writes files in (the ecosystems
# that design, and the compiled languages) that names the module, but for a code the place gives to the files
# of some alone: each with which, and why. Without this list a code of these places could keep a row for one
# language while the place gives it to the files of all (the rows of the trial's codes said python and node
# when files of C++, Rust and Go were tried by the same lines).
EVERY = {
    "leaf_test_design.py:design_tests": {
        # Why a leaf is given no designer. The one command runs the tests of another ecosystem than the leaf's
        # source: a leaf of a compiled language is asked in its own language whatever that command runs.
        "other_ecosystem": (ecosystems.PYTHON, ecosystems.NODE),
        # A graph contract fixes no export that a designed file could take up: asked of vitest and Jest files.
        "no_export_in_contract": (ecosystems.NODE,),
        # The file with one passing test, run before the sessions, is not collected or does not pass: pytest
        # runs the file it is given, so no design of pytest files asks.
        "not_collected": (ecosystems.NODE, *languages.compiled()),
        # The original does not build with the leaf's own source slowed: only the arms of a compiled
        # language's benchmark file are builds.
        "slowed_build_failed": languages.compiled()},
    "leaf_test_design.py:_trial": {},
    "leaf_test_design.py:_review": {},
    "leaf_test_design.py:_gpu_reasons": {},
    # Codes that those steps give by a name of the module, each written in a function of its own with the
    # sentence that follows it: a file that left the project other than it found it, a listed file without
    # content, files beyond the room of an answer, a file that asks for a GPU where none can be had.
    "leaf_test_design.py:_left_note": {},
    "leaf_test_design.py:_NO_CONTENT": {},
    "leaf_test_design.py:_TOO_MANY": {},
    "leaf_test_design.py:_TOO_MANY_PERFORMANCE": {},
    "leaf_test_design.py:_GPU_NOT_OFFERED": {},
    "leaf_test_validity.py:test_problems": {
        # Read from pytest's own mark of an internal error alone, which no run of vitest or Jest holds; the
        # row of the compiled languages stands for the note the design keeps for such a file.
        "knockout_runner_error": (ecosystems.PYTHON, *languages.compiled()),
        # Only a pytest file is read for an assignment to an attribute of a target object.
        "private_structure": (ecosystems.PYTHON,)},
    "execution.py:_scope_trial": {},
    "execution.py:_drop_breaking": {},
    "execution.py:_drop_designs": {},
    # A designed file of any design whose own check did not pass in the capture after it: the trial's two codes.
    "execution.py:_drop_failing": {},
}

# A code that a place of the lists above holds for what it spares of another gate's reasons and does not
# give, where a row declares the code for the module by another function of it: no row for the place's
# ecosystems is asked for it. (A benchmark file is spared the static gate's no_assertion; the module itself
# gives that code only to a test file of a compiled language.)
SPARED = {"leaf_test_design.py:_performance_reasons": {"no_assertion"}}
# A code that a place for several languages holds and can give to the files of some of them alone, each as
# (the place, the language whose file never gets it) with the code: no row for that language is asked. A C++
# scenario file that registers a test is refused by its toolkit first (a registration of another kind:
# refused_before_build), so the design never reaches its own question for it; a test below shows both.
NEVER_GIVEN = {("leaf_test_design.py:_compiled_reasons", languages.CPP): {"test_in_scenario_file"}}

# The words those places hold that no row declares for the module, by file and by what they are. A word
# that is added to one of the modules is put here, or gets a row of the table that names the module. A word
# that is a row of another module is named here too, with what this module does with it: a row declares its
# code only for the modules it names.
OTHER = {
    "design_static.py": {
        # How an original test that is given to a designer keeps time (clock_dependence): a mark, no refusal.
        "internal_clock", "internal_helper", "library_clock", "shared_clock",
        "file_bound", "file_classes", "own_bound", "own_names", "own_state",
        # Names of the standard library and of pytest that the gate looks for in a file.
        "create_autospec", "new_callable", "side_effect", "perf_counter", "tmp_path", "yield_fixture",
        "setup_class", "setup_function", "setup_method", "setup_module",
        "max_functions", "max_description",  # fields of what the designer's program is told of the project
    },
    "design_static_es.py": {"child_process", "worker_threads"},  # modules of Node that a vitest file may not import
    # Why a leaf gets no benchmark file (reasons of the plan, which refuse no file: no_exclusive_python_source for a
    # Python leaf, no_own_compile_unit for a compiled one), and the name of the original's second arm in a record.
    "benchmark_generators.py": {"no_exclusive_python_source", "no_own_compile_unit", "original_again"},
    "es_benchmarks.py": {
        # A trial's reason for ONE function of a benchmark file: the keys of the two tables that give each its
        # sentence for a leaf of ES modules (EXPLAINED, EXPLAINED_CLAIM). The file is refused under the design's
        # code (no_performance_criterion, benchmark_not_a_criterion) and the reason stands in the function's line.
        # no_exclusive_source is also why a trial slows nothing of a leaf (the generator's no_unit), and
        # no_function_bodies what its slowdown says of a leaf in which it marked nothing.
        "slowdown_not_detected", "fails_on_original", "no_function_bodies", "no_exclusive_source", "not_reported",
        "fails_when_slowed", "too_slow_marked",
        # The two codes of the static gate that a benchmark file is spared (the gate takes them out of what
        # design_static_es says: such a file holds no test and asserts nothing). This module gives them to no
        # file; their rows for node are the static gate's.
        "no_test_function", "no_assertion",
        "original_again",  # the name of the original's second arm in a trial
    },
    "es_bench.py": set(),
    "graph_contract.py": {
        # The conversion of a manifest: its fields, its events, and why a file is kept or an entry is as it is.
        "carry_reasons", "data_table", "graph_contract_proposal", "interface_proposed", "kept_by_rule", "knowledge_ids",
        "original_checks", "outside_contract", "owner_choice", "symlink_target",
        "private_structure",  # here why the conversion keeps a check out; the designer's row of that word is the trial's
        "uncommitted_changes", "user_files",
        "add_argument", "cached_property", "find_spec", "import_module", "resolve_name",  # names of the standard library
    },
    "es_contract.py": {"entry_points_not_found", "private_names", "side_effect"},  # fields and notes of a conversion
    "es_knockout.py": {"no_cases"},  # what a killed pair's report showed: evidence of a kill, no refusal
    "compiled/cpp.py": {
        "add_at", "failed_at",  # names of the verifier's header that a unit writes down (the seal of its words)
        "cxx_std",  # a field of a build shell
        "not_c_or_cpp", "other_compiler",  # why a file of a leaf is left out of a slowdown or a knockout: its record
        "timed_out",  # how a build or a program of it ended: a status of the build's result
    },
    "compiled/rust.py": {
        # Names of Rust and of the C library that the reading of a file's text looks for: attributes of a
        # foreign item and of a handler, a macro, what starts a process, the hint a benchmark hands a result to.
        "alloc_error_handler", "panic_handler", "export_name", "link_name", "link_section", "no_mangle", "macro_rules",
        "posix_spawn", "posix_spawnp", "black_box",
        "build_dependencies",  # a table of a crate's manifest
        "nanolize_knocked", "nanolize_runner", "nanolize_shell", "nanolize_slow",  # names of the verifier's program
        "execution_failed", "timed_out",  # how a build or a program of it ended: a status of the build's result
    },
    "compiled/go.py": {"execution_failed", "timed_out"},  # how a build or a program of it ended: a status
    "leaf_test_design.py": {
        # How an original test keeps time, and the states of an original test that no file stands for.
        "autouse_clock", "internal_clock", "internal_helper", "library_clock", "shared_clock",
        "internal_clock_unattempted", "exclusion_after_part", "exclusion_not_reviewed", "exclusion_refused",
        # How a session or a leaf ended, and why a claim or a leaf has no performance file: states of the
        # design's record. No file is refused under them (a leaf whose files all failed for something the
        # environment lacks has them refused as not_passing_on_original).
        "invalid_result", "output_limit", "environment_missing", "designer_declined", "no_accepted_file",
        "capability_not_selected", "internal_capability", "not_run_on_original",
        "no_check", "no_targets", "prepared_with_gaps",
        # The same, of a leaf or a claim that gets no session for performance files, as the plan says it before
        # any designer is asked (performance_targets, claim_targets) and as the first build of a tree says it of
        # a compiled leaf: the leaf owns no source of its own, none that a build compiles by itself, or source
        # of a language without a benchmark generator; the job has no build shell for its language, or no test
        # runner its benchmark files could run under; the job keeps it as the original's; the claim names a
        # capability that only groups others, or one that its own source file does not enter through.
        # no_build_shell is also what a trial before a job says of a language the job has no build shell for.
        "no_exclusive_source", "language_without_designed_benchmark", "no_build_shell", "no_own_compile_unit",
        "no_node_test_runner", "kept_as_original", "capability_groups_others", "capability_questioned",
        # A trial's reason for one function of a benchmark file: the file is refused as no_performance_criterion.
        "trial_unavailable", "not_reported",
        # Codes that another module gives and this one reads: the trial's judgment (leaf_test_validity) and the
        # scheduler's word for a batch without a GPU, to add the note that follows the code; and the code of
        # the static gate that a benchmark file is spared and this module gives to no file. (The other code a
        # benchmark file is spared, no_assertion, has rows that name the module: it gives it to a test file of
        # a compiled language. SPARED names the place that only spares it.)
        "import_only_knockout_failure", "knockout_breaks_import", "knockout_not_run", "knockout_runner_error",
        "no_behavioral_knockout_failure", "no_gpu_within_wait_limit", "not_passing_on_original",
        "not_repeated_identically", "no_test_function",
        # Notes of a leaf's next request that refuse nothing: its answers listed no file; its accepted files
        # kill only by cases that expect an error (the note says that it is no refusal), and what such a case is.
        "no_file", "error_cases_only", "error_only", "some_error",
        # The grounds a reviewer may name in a verdict (GROUNDS): what a veto rests on, under the one code reviewer_veto.
        "implementation_detail", "not_public", "identity_or_type", "not_deterministic", "original_test", "earlier_reason",
        # Fields of a payload, a record or a policy, roles, steps and events.
        "built_product", "cleanup_pending", "content_sha256", "design_leaf_tests", "designer_seconds", "dropped_labels",
        "earlier_vetoes", "exclusion_review", "final_trial", "kept_files", "knowledge_ids", "left_out_capabilities",
        "built_product_withheld", "dependency_directories", "gpu_not_had", "name_prefix",
        "max_age", "missing_file", "model_calls",
        "original_checks", "performance_claims", "performance_leaves", "performance_none", "python_files",
        "python_functions", "retain_percent", "test_designer", "test_reviewer", "tests_and_scenarios",
        # Where a leaf's designed files stand (the place of a design, tried before any designer is asked, and
        # what a trial says of it before a job): how the run of the file with one passing test ended, and what a
        # trial's answer says of a place it did not try. No file is refused
        # under them; a leaf without a place has the runner failure not_collected, which has its row.
        "not_run", "timed_out", "not_tried",
        # The same run for a compiled language, which builds a file with one passing case: the status of its
        # check where the programs that build it could not be started, why a trial's builds in a tree that holds
        # what a candidate holds ended without a verdict, and the stem of that file's name.
        "execution_failed", "time_ended", "nanolize_probe",
        "static_assert",  # a word of C++ that the reading of a compiled test file's text takes for no function
        # The switch of the knockout through a built extension module (check_validation's key, which the module
        # that makes that knockout is named after): a setting, no refusal.
        "extension_knockout",
    },
    "leaf_test_validity.py": {
        # The switch of the knockout through a built extension module (a key of the policy), the field of a
        # pair that says why a leaf's built module was not knocked out under it, and two of its causes (the
        # check's command starts no Python interpreter that loads a startup file; the check did not reproduce
        # its baseline in the control): states of a pair, under which no file is refused.
        "extension_knockout", "extension_not_knocked_out", "no_python_command", "control_not_passed",
        # What the assessment of a leaf or of an original check says: of a designed file only the codes of
        # test_problems are said (the table has them); role_not_proven is said of an original check alone.
        "baseline_not_passed", "check_case_report_missing", "check_executes_no_cases", "check_not_discriminative",
        "check_not_reproduced_in_export", "check_validated_by_withheld_product", "heavy_check",
        "leaf_knockout_not_assessable", "no_exclusive_python_source", "no_exclusive_source", "no_function_bodies",
        "no_git_commit", "not_assessable", "not_assessed", "not_run", "nothing_to_knock_out",
        "original_repository_reference", "outside_knockout_scope", "partly_knocked_out",
        "pinned_without_knockout_evidence", "project_import_fails_without_built_product", "role_not_proven",
        "structure_coupled_test",
        # The same of a leaf of a compiled language: why a pair of it counts without a knockout (the leaf alone
        # owns no file a build compiles by itself; the check is none the verifier builds for its language), and
        # the record's issue for a leaf of which the toolkit names no file that a knockout builds changed, or
        # cannot say which.
        "no_own_compile_unit", "check_not_built_by_verifier",
        "leaf_knockout_units_missing", "leaf_knockout_units_unavailable",
        # Why a knockout gave no verdict, and what a pair's run showed.
        "built_product_withheld", "control_passed", "export_control_not_passed",
        "checks_modified_inputs",  # a check that changed the tree of a knockout's run; the author's row is the judge's
        "no_cases", "records_too_large", "tree_dependent_output",
        "export_unavailable", "frozen_inputs_unavailable", "frozen_tree_mismatch", "kill_not_reproduced",
        "knockout_budget_exhausted", "symlink_escapes_export", "symlinked_source", "timed_out", "unconfirmed_kill",
        "directory_link",
        # The same of a check that the compiled toolkit builds: the build of the knocked tree gave no program
        # (it failed, took too long, had no toolchain), the build compiled none of the leaf's files knocked out,
        # or the toolkit names no file of the leaf for a knockout (cannot say which). A designed file of such a
        # pair is refused as knockout_not_run, and its designer reads this word as the cause. (The last two are,
        # in the design module, also why a leaf gets no designer of its language; here they are a pair's reason.)
        "knocked_build_failed", "knocked_build_timed_out", "knocked_build_unavailable", "knockout_not_applied",
        "knockout_units_missing", "knockout_units_unavailable",
        "put_back",  # a field of a pair: the export that is kept for a language was put back after the check's run
        # Faults of a case report, fields of the policy and of a record, names of the module's own.
        "case_identities_too_large", "invalid_report", "report_too_large", "too_many_cases",
        "budget_seconds", "designer_seconds", "internal_clock_tests", "light_seconds", "max_workers", "runner_workers",
        "test_template", "compute_node", "functions_from", "knockout_places", "nanolize_knockout_progress",
        "nanolize_knockout_structure", "structure_index", "structure_index_and_reader", "withheld_more",
    },
    "rewrite.py": {
        # Fields of the feedback and of a result, roles of a call, and notes on what was left out without a refusal.
        "acceptance_review", "assertion_values", "behavior_repair", "cases_run", "comparison_tokens",
        "docstring_examples", "docstring_examples_unlendable", "excluded_cannot_run_here", "external_contract",
        "missing_file", "not_configured", "omitted_assertions",
        "output_difference", "symlink_target", "external_contract_note", "node_project",
        "dependency_directories",  # the manifest's field of what an install lends, read for the releases it holds
        # Kinds of an entry a repair is told under a failed obligation's assertions or on an installation
        # obligation (a module a check could not find, a file the project's transform refused): what a check
        # that failed showed. Nothing is refused or voided under them.
        "missing_module", "transform_failed",
        # Codes of the judge, read here for the sentence a repair is given with them (defect_notes).
        "checks_added_files", "checks_modified_inputs", "test_machinery_referenced",
        "authored_file_names_own_release", "candidate_run_reads_own_release",
        "omitted_reaches",  # a field of a defect that counts the files whose findings are left out
        # The kind of a failed obligation of a candidate that was not built (the comparison's code, read here for
        # the limitation a feedback is given with it: safe_feedback), and how the build of a compiled check ended
        # that ran out of its time (a value of a failed obligation's build, read for the same).
        "candidate_not_built", "timed_out",
    },
    "original_overlap.py": {"function_lines", "max_function_percent", "max_percent", "max_rewrites", "original_overlap"},
    "verification.py": {
        # What a comparison says of one check of a candidate: its cases failed or did not run where the
        # original's passed. The ordinary result of a check that regressed, which the repair is fed: no void.
        "baseline_cases_failed", "baseline_cases_not_executed",
        # Why a check was not compared, or its baseline says nothing: the original's own runs differ or
        # failed, the output or the report of a run is not whole, the environment changed under the checks,
        # or two machines lent the checks their install in two ways (nothing in a candidate's code decides
        # that, and the reason's own sentence says that nothing in the code is to repair).
        "dependencies_lent_differently",
        "case_report_missing", "checks_not_run", "environment_changed", "environment_changed_during_checks",
        "flaky_baseline_check", "hash_seed_changed", "incomplete_baseline", "incomplete_snapshot", "output_incomplete",
        "preexisting_failure", "runtime_environment_unavailable", "tree_dependent_output", "unstable_baseline_cases",
        "unstable_baseline_output", "verification_output_incomplete",
        # What a candidate changed that a verification outside a job holds it to: files beyond its scope, a
        # dependency, a public signature. A job's author cannot bring them about (its save is refused first),
        # and a standalone repair hands them to its runner in that repair's own words: no row, and the
        # report of this package names them as a question for the owner.
        "dependencies_changed", "public_contracts_changed", "scope_violations",
        # Of a designed check of a compiled language whose build gave no program on the candidate: how a build
        # ended that ran out of its time (the key its comparison's reason is read by), and the reason of one whose
        # toolchain was not there. The repair policy lists the second as unverified (execution_unavailable): a
        # check that could not be launched, nobody's regression.
        "timed_out", "toolchain_unavailable",
    },
    "capability_verification.py": {
        "checks_not_run", "environment_changed", "incomplete_baseline",  # as above
        # What stands for "some of its evidence is uncertain" in a capability's result where no issue is named:
        # a state of the capability, no issue of a comparison.
        "uncertain_evidence",
    },
    "repair_policy.py": set(),
    "own_releases.py": {
        # The kinds of a load by a name only a run knows: parts of a finding under the module's one code, as the
        # kinds of a reach for the test machinery are.
        "computed_require", "computed_import", "computed_resolve", "create_require", "module_module", "module_paths",
        "require_as_a_value", "module_as_a_value", "wrapper_arguments", "escaped_name", "runs_text", "other_process",
        "test_runner", "html_comment",
        "child_process", "worker_threads", "node_modules",  # names of Node that the reading looks for
    },
    "own_release_watch.py": {
        # Why what a run read is not known: parts of the issue under the module's one code.
        "no_record", "recorder_changed", "write_failed", "readers_incomplete", "node_internals", "unrecorded_threads",
        # Fields of a check's result and of what a run left.
        "own_releases_read", "unwatched_releases", "more_processes", "unrecorded_processes",
        "node_modules",  # where the recorder's file is placed in a run's directory
    },
    "execution.py": {
        # Events of a job, and a field of its record.
        "designed_tests_dropped", "performance_claims", "scope_trial_left_files", "scope_trial_not_confirmed",
        "scope_trial_unavailable",
        # The event of designed files that broke a retained check and were taken out again (_drop_breaking,
        # and _drop_designs where all of them go for it); the rejection's own code, breaks_retained_check, has its row.
        "designed_tests_break_check",
        # The event of designed files whose own checks did not pass in the capture after their design and that
        # were taken out again (_drop_failing), which is also the ``reason`` of what that capture dropped; the
        # rejections' codes are the trial's, not_passing_on_original and not_repeated_identically, which have rows.
        "designed_tests_fail_baseline",
        # How such a check ended in the capture where it ran out of its time (_designs_fail's word, which
        # _drop_failing reads and keeps on the rejection), and the two marks in the record of the waiting designs:
        # that the capture's question was asked of them, and which files ran out of their time once and wait for
        # the capture that is made once more.
        "timed_out", "failing_dropped", "timed_out_once",
        # The design step (_freeze_designed_tests). Why a step asked no designer or ended early, as its record
        # says it (``reason``): the design is off, the job has no knowledge of its capabilities, nothing lacks
        # a test, the job has no command or no runner for a designed file, the design stopped on an error.
        # What the job was given decides these before any leaf's file is thought of, and they had no row
        # before this function was read. The two reasons that have one (designed_form_not_available,
        # test_runner_not_installed) are those with which a design that has its targets and its command asks
        # nobody, because no designed file could be written or run: what not_collected says of a leaf.
        "design_off", "no_knowledge", "no_target", "no_test_template", "no_runner", "design_stopped",
        # Its events, the fields of its record and of the policy, and what its record says of a claim or a
        # leaf that has no performance file.
        "design_sessions_taken_over", "design_taken_again", "designed_tests_baseline", "designed_tests_pinned",
        "designed_tests_placed",  # its event of where the designed files of a leaf stand, where not in the usual directory
        "performance_claims_not_measured", "performance_not_declared", "designer_seconds", "dropped_labels",
        "event_codes", "gpu_place", "design_not_run", "no_accepted_file",
        # Its event that no scenario file is designed with this command: the designer's row of that word is the
        # design's, for a scenario file that a session lists all the same.
        "scenarios_not_offered",
        # Its events of a call that asks some of its targets and not the others: the leaves with a command of
        # their own language are asked where the one command cannot be used, and the original tests of a leaf
        # that is asked for files of a compiled language are given to no designer (also a field of the record).
        "leaves_designed_with_their_own_command", "original_tests_not_offered",
        # Why no file of its own language, or no benchmark file, is designed for a leaf of a compiled language,
        # said before any session of that language is started, in the step's event, in its not_targeted and in
        # what its record says of a leaf or a claim without a performance file. no_build_shell: the tree gives
        # the language no build shell (under a pytest command such a leaf is still asked, for pytest files); a
        # benchmark target gets the word also where the job found that its language does not build here, in
        # this call's run before the sessions or in an earlier call (no call tries that build again).
        # no_own_compile_unit: no knockout reaches the leaf's own source (the shell builds none of its source
        # files by itself, or the toolkit cannot say which it builds), so nothing of it could be slowed alone.
        # toolchain_not_available: the programs that build the language are not there. No file is refused under
        # them in this module. Where the design or a trial puts one of them on a designer's file, the row is
        # that module's: toolchain_not_available is also given to a file whose own build found the programs gone
        # (leaf_test_design._unbuilt), so it cannot have the row of "nobody asked" that test_runner_not_installed
        # has, a code that no file is ever given.
        "no_build_shell", "no_own_compile_unit", "toolchain_not_available",
        # Why a job waits, stopped or did not deliver: reasons of the job, no rejection of an author's call.
        "awaiting_authorization", "awaiting_clarification", "behavior_not_accepted", "budget_exhausted", "owner_hold",
        "performance_not_preserved", "trial_unavailable", "worker_identity_unavailable",
    },
    "job_tools/authoring.py": {
        # Steps, roles and fields of a call; and how a runner that could not run, or ended without writing, is
        # recorded: no rule of an author's work.
        "candidate_preparation_author_call", "candidate_not_built_repair", "carried_joins", "preparation_failure",
        "run_agent",
        "runner_failed_without_output", "runner_unavailable", "behavior_repair", "delivery_repair", "performance_repair",
        "task_optimization",
        # What the record of an attempt says where a save was rejected (the rejection's own code stands beside
        # it), and the events of a save that left files out or found a reference unresolved.
        "rejected_output", "configuration_references_unresolved", "draft_files_left_out", "tool_files_left_out",
    },
    "job_tools/workspaces.py": {"runner_unavailable", "workspace_author"},
    "standalone_repair.py": {"explicit_opt_out", "no_executed_failures"},  # why a standalone repair did not run
}

# What the reading cannot find, by hand, each as the expression the module writes (as ast.unparse writes it,
# from its start) with why it needs no row: a string that is put together from a part of a code when the code
# runs, and a call of the function that makes an issue whose code is a name.
BUILT = {
    "leaf_test_design.py": {
        "builds 'review_' + why": "the second word of a file that got no verdict (not_reviewed, which has a row): "
                                  "how its review ended, a status of the runner",
    },
    "es_contract.py": {"builds key + '_more'": "the name of a field that counts what a list leaves out"},
    "compiled/cpp.py": {"builds 'nanolize_runner_' + kind": "the name of a target of the verifier's build shell: the runner of a kind",
                        "builds 'nanolize_' + kind": "the name of a target of the verifier's build shell: a program of designed files"},
    "verification.py": {
        "_issue(reason, detail": "one issue for each reason of UNVERIFIED_REASONS, whose keys are read",
        "_issue(TREE_DEPENDENT,": "an issue of the baseline's output (it names the tree it ran in): no author's work",
        "builds stream + '_sha256'": "the name of a field that holds a stream's digest",
    },
    "capability_verification.py": {
        "legacy._issue(legacy.PREPARATION_LIMIT,": "the issue of a candidate whose preparation was ended for a "
                                                   "limit: its code is the repair policy's constant, which is "
                                                   "read there and has its row",
    },
}
# The rows that name no telling, each list held here so that one more is a change of this module too.
# UNTOLD: kept from its producer on purpose (how a rewritten report is found must not be said): the owner
# decided that one code stays so. NOBODY: no session is started for such a leaf, so no producer is there
# to tell, and the job's record says why. RUN_ONLY: nothing can say it before a run does, or nothing does:
# the row's ``why`` says which, and a code whose rule could be said is a sentence somebody owes.
UNTOLD = {"check_report_not_trusted"}
NOBODY = {"other_ecosystem", "not_collected", "no_export_in_contract", "designed_form_not_available",
          "test_runner_not_installed",
          # A leaf of a compiled language that gets no designer of its language: no file of it builds in a
          # candidate's tree, or no knockout reaches the leaf's own source.
          "shell_fails_in_edition", "knockout_units_missing", "knockout_units_unavailable"}
RUN_ONLY = {
    # A designer's: the design's time, the scheduler, the repository, a review that gave no verdict, a
    # knockout that gave none, and what a session lists that its design did not ask for.
    "design_deadline", "symlinked_path", "not_reviewed", "original_changed_in_baseline", "knockout_not_assessed",
    "knockout_not_run", "knockout_runner_error", "no_gpu_within_wait_limit", "no_gpu_available",
    "scenarios_not_offered", "benchmarks_not_offered", "too_many_files",
    # A knocked run of a compiled file that lost cases without one of them failing: nothing the file does with
    # its leaf before a case brings that about (the knockout ends a process only while a case runs).
    "import_only_knockout_failure", "knockout_breaks_import",
    # The original does not build with a compiled leaf's own source slowed: what a trial alone finds.
    "slowed_build_failed",
    # The programs that build a compiled leaf's language are missing where the job's checks run.
    "toolchain_not_available",
    # An author's: what only its rejection explains, and what the checks did while they ran.
    "non_utf8_name", "symbolic_link", "linked_file", "unreadable_file", "invalid_configuration",
    "unrestorable_test_runner_settings", "no_implementation_files", "integration_rejected",
    "authoring_repository_unusable", "unreadable_drafts", "ignored_tool_files", "checks_changed_head",
    # An author's, of a build: a designed check of a compiled language whose program did not build against the
    # candidate or ran out of its time, and a candidate's preparation that was ended for a limit.
    "build_failed", "build_timed_out", "candidate_preparation_limit_reached",
}
# The programs a producer is handed that report codes on its own work, by producer and ecosystem: the file
# whose text the program is. A row may name the local check only where its producer has one.
PROGRAMS = {("test_designer", ecosystems.PYTHON): "design_static.py", ("test_designer", ecosystems.NODE): "design_static_es.py",
            ("author", ecosystems.PYTHON): "author_selfcheck.py", ("author", ecosystems.NODE): "author_selfcheck.py"}
# The same for an author's code: a draft at a place that breaks the rule, in a workspace the self-check is run in.
DRAFTS = {"unmeasured": "vendor/lib.py"}
# What a program prints for a code where that is not the code itself.
PRINTED = {"unmeasured": "unmeasured_files", "scenario_functions_cut": "goes on without ", "no_content": "too_large",
           "invalid_or_taken_path": "invalid_path"}
# For each code of a designer's that a row tells by the local check, and each ecosystem of that row: a file
# that breaks the rule, as (its name, its text, what the program is told of the project). The program is
# run on it, and what it prints has to name the code: a word in the program's text is no report.
_TEST = "def test_one():\n    assert True\n"
_DOC = '    """Runs one workload with ten items."""\n'
_VITEST = 'import { test, expect } from "vitest";\n'
BROKEN = {
    ecosystems.PYTHON: {
        "does_not_parse": ("test_one.py", "def test_one(:\n    assert True\n", {}),
        "no_test_function": ("test_one.py", "VALUE = 1\nassert VALUE\n", {}),
        "no_assertion": ("test_one.py", "def test_one():\n    pass\n", {}),
        "forbidden_import": ("test_one.py", "import socket\n\n\ndef test_one():\n    assert socket\n", {}),
        "forbidden_call": ("test_one.py", "def test_one():\n    assert eval('1') == 1\n", {}),
        "private_name": ("test_one.py", "def test_one():\n    value = object()\n    assert value._hidden\n", {}),
        "invalid_or_taken_path": ("one_test.py", _TEST, {}),
        "no_content": ("test_one.py", _TEST + "# " + "x" * 70000 + "\n", {}),
        "outside_external_contract": ("test_one.py", "import project\n\n\ndef test_one(name='x'):\n"
                                                      "    assert getattr(project, name)\n",
                                      {"project": ["project"], "external": set()}),
        "test_in_scenario_file": ("scenario_one.py", "def scenario_one():\n    return 1\n\n\n" + _TEST, {}),
        "no_scenario_function": ("scenario_one.py", "VALUE = 1\n", {}),
        "too_many_scenario_functions": ("scenario_one.py", "".join(
            "def scenario_case_%d():\n    return %d\n\n\n" % (index, index) for index in range(101)), {}),
        "invalid_scenario_function": ("scenario_one.py", "def scenario_one(extra):\n    return extra\n", {}),
        "scenario_named_after_test": ("scenario_one.py", "def scenario_format_meter():\n    return 1\n",
                                      {"tests": ("test_format_meter",)}),
        "scenario_functions_cut": ("scenario_one.py", "def scenario_one():\n    return 1\n\n\n"
                                                      "def scenario_two(extra):\n    return extra\n", {}),
        "test_in_benchmark_file": ("bench_one.py", "def bench_one():\n" + _DOC + "    return 1\n\n\n" + _TEST, {"measured": (8, 300)}),
        "no_benchmark_function": ("bench_one.py", "VALUE = 1\n", {"measured": (8, 300)}),
        "too_many_benchmark_functions": ("bench_one.py", "".join(
            "def bench_case_%d():\n%s    return %d\n\n\n" % (index, _DOC, index) for index in range(9)), {"measured": (8, 300)}),
        "invalid_benchmark_function": ("bench_one.py", "def bench_one(extra):\n" + _DOC + "    return extra\n", {"measured": (8, 300)}),
        "measured_without_description": ("bench_one.py", "def bench_one():\n    return 1\n", {"measured": (8, 300)}),
        "repeated_test_name": ("count_one.py", "".join(
            "class Test%s:\n    def test_count(self):\n    %s        assert True\n\n\n" % (name, _DOC) for name in "AB"),
            {"measured": (8, 300)}),
    },
    ecosystems.NODE: {
        "does_not_parse": ("one.test.ts", _VITEST + 'test("one", () => { expect(1).toBe(1);\n', {}),
        "no_test_function": ("one.test.ts", 'import { expect } from "vitest";\nexpect(1).toBe(1);\n', {}),
        "no_assertion": ("one.test.ts", 'import { test } from "vitest";\ntest("one", () => {});\n', {}),
        "forbidden_import": ("one.test.ts", _VITEST + 'import net from "node:net";\n'
                                            'test("one", () => { expect(net).toBeDefined(); });\n', {}),
        "forbidden_call": ("one.test.ts", 'import { test, expect, vi } from "vitest";\n'
                                          'test("one", () => { vi.spyOn(console, "log"); expect(1).toBe(1); });\n', {}),
        "private_name": ("one.test.ts", _VITEST + 'test("one", () => { const value: any = {}; expect(value._hidden).toBe(1); });\n', {}),
        "invalid_or_taken_path": ("One.test.ts", _VITEST + 'test("one", () => { expect(1).toBe(1); });\n',
                                  {"pattern": ecosystems.get(ecosystems.NODE).designed_test["pattern"]}),
        "no_content": ("one.test.ts", _VITEST + 'test("one", () => { expect(1).toBe(1); });\n// ' + "x" * 70000 + "\n", {}),
    },
}
# What decides which entries a session reads before it writes, as the facts of its job and of its call.
# A designer's: the parameters of its prompt's builder, and what its payload names of the job's edition
# (``left_out``, ``kept``: design_tests joins the two entries on them to the builder's prompt), and whether
# its leaf has a benchmark file or may get one in this round (``benchmark``: design_tests joins one entry on
# that for a session that is not asked for performance files). A design of another ecosystem's files than
# Python's offers no scenario or migrated file; its files are those of one of the ecosystem's
# test runners (``jest``: the design's command starts Jest, so its builder is given that runner; else vitest).
# Its session that is asked for performance files is asked for the benchmark files of ES modules: the builder
# is given the language of the leaf's benchmark files for it (designer_reads), and no count file is offered.
DESIGNER_FACTS = {ecosystems.PYTHON: ("graph", "scenarios", "migration", "performance", "declared", "earlier", "revision",
                                      "left_out", "kept", "benchmark"),
                  ecosystems.NODE: ("graph", "performance", "declared", "earlier", "revision", "left_out", "kept",
                                    "benchmark", "jest"),
                  # A design of a compiled language's files: its builder takes the language as the kind of
                  # its files and reads nothing of a graph contract or of migration. Nor has it ``benchmark``:
                  # design_tests joins the paragraph on benchmark files for no leaf of a compiled language, whose
                  # test and scenario files no gate holds against one.
                  **{language: ("scenarios", "performance", "declared", "earlier", "revision", "left_out", "kept")
                     for language in languages.compiled()}}
# An author's: whether a controller directs the job, whether the manifest has an external contract and
# carries files, and how the owner has drafts compared with the original (``compared``: from the first
# call, or under "auto" only once drafts were over the limit), whether the install the job lends holds
# releases of the project's own packages (``releases``: its contract then says so), and whether the job's
# contract has no word of them although they are lent (``sealed_before``: it was sealed before a contract
# named such releases and the job was resumed, which keeps the sealed contract; or the install could not
# be read when the contract was made), and whether the job's designed tests stand in a directory among the
# source (``placed``: the notice of the verifier's paths then names that directory, unless the notice was
# written before notices did, which ``sealed_before`` stands for here as well), whether the job builds
# programs from the source its authors hand in (``built``: its save then refuses a compiled file among the
# drafts, and its prompt says so: job_tools.authoring.build_note), and whether the job's own preparation
# recipes build its trees (``recipes``: a candidate on which they fail was not built, which the prompt says
# by the same function), and whether the plan's checks hold a designed file of a compiled language
# (``compiled``: a comparison then reads the files of such languages and of their builds for what they name of
# the verifier's machinery, and the contract says what that is, unless it was sealed before contracts did:
# ``sealed_before`` stands for that here as well).
AUTHOR_FACTS = ("controller", "graph", "carried", "compared", "releases", "sealed_before", "placed", "built", "recipes",
                "compiled")
# The facts a session must have for a code to be given to its work, where not every session can get it:
# the gate that gives the code runs only on files such a session is asked for, or only in such a job.
SCENARIOS, TIMED, DECLARED = ("scenarios",), ("performance",), ("performance", "declared")
WHEN = {
    **dict.fromkeys(("test_in_scenario_file", "no_scenario_function", "too_many_scenario_functions",
                     "invalid_scenario_function", "scenario_named_after_test", "scenario_functions_cut",
                     "scenario_case_without_function"), SCENARIOS),
    **dict.fromkeys(("test_in_benchmark_file", "no_benchmark_function", "too_many_benchmark_functions",
                     "invalid_benchmark_function", "measured_without_description", "invalid_measured_description",
                     "repeated_test_name", "collected_as_test_file", "too_many_performance_files",
                     "no_performance_criterion", "benchmark_not_a_criterion", "uses_test_runner"), TIMED),
    **dict.fromkeys(("count_files_not_offered", "benchmark_without_claim", "mixed_devices", "beyond_max_benchmarks"),
                    DECLARED),
    "outside_external_contract": ("graph",),
    # Held against the benchmark files of the session's leaf: the accepted ones and those its round's answer offers
    # (a test file of a leaf whose benchmark files are ES modules: against every file that is named as one).
    "imports_benchmark_file": ("benchmark",),
    # Not fails_without_removed_capabilities: the tree a designed file is also run in leaves out files beside
    # capabilities the job keeps whole too, so a session of a job that removes no capability (no left_out)
    # can be given the code, which is the row's gap.
    "reviewer_changed_files": ("controller",),
    "kept_file": ("carried",),
    # Given only where the install holds a release of the project's own packages (own_releases.reach reads
    # nothing where none is lent, and own_release_watch.begin watches no check there).
    "authored_file_names_own_release": ("releases",),
    "candidate_run_reads_own_release": ("releases",),
    # Given only where the plan's designed tests stand in a directory among the source (rewrite.integrate
    # refuses for the plan's designed places, and a file in the usual place is refused as a test first).
    "designed_tests_place": ("placed",),
    # Given only by the save of a job that builds programs from its authors' source (rewrite.integrate's ``built``,
    # which job_tools.authoring.save alone passes).
    "compiled_file": ("built",),
    # Given only where the job's own preparation builds its trees (job_tools.builds: the comparison is told so,
    # and that a candidate's preparation did not pass, by such a job alone).
    "candidate_not_built": ("recipes",),
    # A file of Python gets this code in any job (the row of Python files). A file of a compiled language or of
    # its build gets it only where the baseline's checks hold a designed file of such a language
    # (verification.machinery_reach), and the selection's other source decides nothing: so a session for Node or
    # Go source can be given it only in such a job. (A key of a code with an ecosystem is asked before the code's.)
    ("test_machinery_referenced", ecosystems.NODE): ("compiled",),
    ("test_machinery_referenced", "go"): ("compiled",),
}
# The same where the facts are other ones for the files of one ecosystem. A leaf of another language than
# Python is measured by benchmark files alone, so a count file of its session is refused whatever the job measures.
WHEN_FOR = {("count_files_not_offered", ecosystems.NODE): TIMED,
            **{("count_files_not_offered", language): TIMED for language in languages.compiled()}}
# The entries a producer reads when or after its work is refused, by the start of their ids: the words of a
# rejection, what a note or a field of feedback means, the instructions for a correction and for a session
# that starts from refused files. One of them is a row's ``said`` and never its telling. An entry that a
# text moved out of the code becomes (a refusal's sentence, a note) belongs here with its first id.
AFTER = ("shared.rejection.", "shared.own_release.", "shared.own_release_run.", "shared.candidate_defect.",
         "author.feedback.", "test_designer.feedback.", "test_designer.revision", "test_designer.earlier")
# The entries of a designer's feedback that are the said of no row, by what they are: every other entry
# under test_designer.feedback. is words of a refusal and is named by the row of its code. By the start
# of their ids, the two kinds that are many:
FEEDBACK_LINES = {
    "test_designer.feedback.benchmark.": "the sentence of one workload's line after a trial, which stands under the "
                                         "code of its file's refusal, and the parts that fill a slot of such sentences",
    "test_designer.feedback.trial.": "notes after a trial and their parts",
}
# And the others one by one, each with what it is. One that becomes the said of a row is taken out here.
_AFTER_KNOCKOUT = "a note after no_behavioral_knockout_failure: "
FEEDBACK_NOTES = {
    "test_designer.feedback.answer.error_cases_only": "a note of a leaf's next request, without a path and no refusal: "
                                                      "every case its knockout made fail in its accepted files expects an error",
    "test_designer.feedback.answer.error_cases_only.pytest": "a part of that note: how a pytest file expects an error",
    "test_designer.feedback.answer.error_cases_only.vitest": "the same part for a vitest or Jest file",
    "test_designer.feedback.answer.gpu_fewer": "the sentence said with gpu_not_offered where GPUs can be had and the "
                                               "file asks for more of them than that",
    "test_designer.feedback.answer.no_file": "a note of a leaf's next request, without a path and no refusal: no answer "
                                             "of the last round listed a file for the leaf",
    "test_designer.feedback.knockout.call_built": "a part of the two notes on built code below (extension, withheld): "
                                                  "what the designer is to do, said once for both",
    "test_designer.feedback.knockout.extension": _AFTER_KNOCKOUT + "the file passed with the leaf's built extension "
                                                 "module made to raise",
    "test_designer.feedback.knockout.kept": _AFTER_KNOCKOUT + "the files of the leaf that the job keeps and no knockout touches",
    "test_designer.feedback.knockout.shared": _AFTER_KNOCKOUT + "the functions the knockout replaced in a file the leaf shares",
    "test_designer.feedback.knockout.unreplaced": _AFTER_KNOCKOUT + "the code of the leaf's ES modules that the knockout "
                                                  "left as it is",
    "test_designer.feedback.knockout.vitest.some_error": _AFTER_KNOCKOUT + "the cases of a vitest or Jest file that only "
                                                         "expect some error",
    "test_designer.feedback.knockout.withheld": _AFTER_KNOCKOUT + "the file also passed without what a preparation built "
                                                "from the leaf's own files",
    "test_designer.feedback.knockout.working": _AFTER_KNOCKOUT + "the functions of a Python leaf that the knockout left "
                                               "working, because its modules run them while they are imported",
    "test_designer.feedback.performance.trial_unavailable": "the line of a benchmark file whose round could not be timed, "
                                                            "which stands under the code of the file's refusal",
    "test_designer.feedback.performance.trial_unavailable.resend": "the end of that line where the place of the checks "
                                                                   "failed: send the file again as it is",
    "test_designer.feedback.scope.consequence": "a part that fills a slot of the two sentences below",
    "test_designer.feedback.scope.named": "the sentence after the refusal's own under fails_without_removed_capabilities: "
                                          "what the file reaches for of a removed capability",
    "test_designer.feedback.scope.unnamed": "the same where what the file printed names nothing of a removed capability",
}


def _parents(tree):
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _text(node):
    """Whether ``node`` is a text as a table gives a code its sentence: a string, strings put together,
    a tuple or a list of texts, a function that returns one, or an entry of the prompt catalog."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return bool(node.elts) and all(map(_text, node.elts))
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _text(node.left)
    return (isinstance(node, ast.Constant) and isinstance(node.value, str) or isinstance(node, (ast.JoinedStr, ast.Lambda))
            or isinstance(node, ast.Call) and ast.unparse(node.func) in ("prompts.text", "prompts.render"))


def words(scope, above, keys=False):
    """The words in the syntax tree ``scope`` that stand where a reason code can stand: every string
    of the form of a code that is no text standing alone (a docstring), no name a record is asked
    for (a subscript, the first argument of get or pop, the name of an attribute) and no key of a
    mapping that is written out, unless that mapping gives every key a text (a table of codes and
    their sentences) or ``keys`` says that every key counts. ``above``: each node's parent."""
    found = set()
    for node in ast.walk(scope):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str) and WORD.fullmatch(node.value)):
            continue
        up = above.get(node)
        if isinstance(up, ast.Expr) or isinstance(up, ast.Subscript) and up.slice is node:
            continue
        if isinstance(up, ast.Dict) and not keys and any(key is node for key in up.keys) and not all(map(_text, up.values)):
            continue
        if isinstance(up, ast.Call) and (
                isinstance(up.func, ast.Attribute) and up.func.attr in FIELD_CALLS and up.args[:1] == [node]
                or isinstance(up.func, ast.Name) and up.func.id in ATTRIBUTE_CALLS and up.args[1:2] == [node]):
            continue
        found.add(node.value)
    return found


def built(scope):
    """The expressions in ``scope`` that put a string together from a part of a code (PART) and a
    value: "review_" + why, "%s_failed" % kind, an f-string. What they make no reading finds."""
    found = []
    for node in ast.walk(scope):
        parts = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
            parts = [side for side in (node.left, node.right) if isinstance(side, ast.Constant)]
        elif isinstance(node, ast.JoinedStr):
            parts = [value for value in node.values if isinstance(value, ast.Constant)]
        if any(isinstance(part.value, str) and PART.fullmatch(part.value) for part in parts):
            found.append("builds " + ast.unparse(node)[:60])
    return found


def _constants(tree):
    """{name: the string a module binds to it at its top level} (NAME = "word"; A, B = "one", "two")."""
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            pairs = zip(target.elts, node.value.elts) if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple) \
                else [(target, node.value)]
            found.update({name.id: value.value for name, value in pairs if isinstance(name, ast.Name)
                          and isinstance(value, ast.Constant) and isinstance(value.value, str)})
    return found


def imported(scope, tree, package):
    """The words that ``scope`` (a part of the module ``tree``) takes from a name: of the module's own
    top level where ``scope`` is a function of it, and of another module of ``package`` (from .module
    import NAME, and module.NAME for a module the file imports), wherever the import stands."""
    known = {}  # each module is read once for a file, however often the file names it

    def held(module):
        if module not in known:
            try:
                known[module] = _constants(ast.parse((package / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8")))
            except (OSError, SyntaxError):
                known[module] = {}
        return known[module]
    names, modules = (_constants(tree) if scope is not tree else {}), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            if node.module is None:
                modules.update({alias.asname or alias.name: alias.name for alias in node.names})
            else:
                found = held(node.module)
                names.update({alias.asname or alias.name: found[alias.name] for alias in node.names if alias.name in found})
    found = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in names:
            found.add(names[node.id])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
            found.add(held(modules[node.value.id]).get(node.attr, ""))
    return {word for word in found if WORD.fullmatch(word)}


def _definition(tree, name):
    return next((node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == name), None)


def _assigned(tree, name):
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return node.value
    return None


def read(tree, places, package=SOURCE):
    """(the words the ``places`` of one file hold, what could not be read there: a place that is not
    in the file, a call that makes an issue whose code is not written out, and a string that is put
    together from a part of a code). ``package``: where the modules the file imports from lie."""
    above, found, unread = _parents(tree), set(), []
    for place in places:
        kind, name = place[0], place[1] if len(place) > 1 else None
        if kind in ("all", "function"):
            node = tree if kind == "all" else _definition(tree, name)
            if node is None:
                unread.append("no function " + name)
            else:
                found |= words(node, above, keys=kind == "all" and name == "keys") | imported(node, tree, package)
                unread += built(node)
        elif kind == "value":
            for node in ast.walk(tree):
                for key, value in zip(node.keys, node.values) if isinstance(node, ast.Dict) else ():
                    if isinstance(key, ast.Constant) and key.value == name:
                        found |= {item.value for item in ast.walk(value) if isinstance(item, ast.Constant)
                                  and isinstance(item.value, str) and WORD.fullmatch(item.value)}
        elif kind == "returned":
            node = _definition(tree, name)
            value = next((item.value for item in ast.walk(node) if isinstance(item, ast.Return)), None) if node else None
            if not isinstance(value, ast.Dict):
                unread.append("no table returned by " + name)
            else:
                found |= {key.value for key in value.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
        elif kind in ("table", "names"):
            value = _assigned(tree, name)
            if value is None or kind == "table" and not isinstance(value, ast.Dict):
                unread.append("no " + kind + " " + name)
            else:
                nodes = value.keys if kind == "table" else ast.walk(value)
                found |= {node.value for node in nodes if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        else:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and node.args and (
                        isinstance(node.func, ast.Name) and node.func.id == name
                        or isinstance(node.func, ast.Attribute) and node.func.attr == name):
                    if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        found.add(node.args[0].value)
                    else:
                        unread.append(ast.unparse(node)[:60])
    return found, unread


def _tree(name):
    return ast.parse((SOURCE / name).read_text(encoding="utf-8"))


def declared_for(rows, name):
    return {row["code"] for row in rows if name in [place.partition(":")[0] for place in row["enforced"]]}


def unnamed_feedback(entries, rows):
    """The entries of a designer's feedback that are the said of no row and of no kind that is named
    (FEEDBACK_LINES, FEEDBACK_NOTES): words of a refusal that the table does not know."""
    said = {name for row in rows for name in row.get("said", ())}
    return {key for key in entries if key.startswith("test_designer.feedback.") and key not in said
            and not key.startswith(tuple(FEEDBACK_LINES)) and key not in FEEDBACK_NOTES}


def _taken(build):
    """(the ids of the entries ``build()`` takes from the catalog with the text each gave, what it returned)."""
    taken = {}

    def record(real):
        def take(key, /, **values):
            taken[key] = real(key, **values)
            return taken[key]
        return take

    with patch.object(prompts, "text", record(prompts.text)), patch.object(prompts, "render", record(prompts.render)):
        made = build()
    return taken, made


def sessions(producer, ecosystem, code=None):
    """The sessions of ``producer`` for work of ``ecosystem``, each as its facts ({name: bool}); with
    ``code``, those whose work the code can be given to (WHEN, or WHEN_FOR where the ecosystem has
    facts of its own for the code). A designer is asked for the benchmark files of claims
    (``declared``) only where it is asked for performance files."""
    names = DESIGNER_FACTS[ecosystem] if producer == "test_designer" else AUTHOR_FACTS
    found = []
    for values in itertools.product((False, True), repeat=len(names)):
        facts = dict(zip(names, values))
        if facts.get("declared") and not facts.get("performance"):
            continue
        if facts.get("performance") and not facts.get("benchmark", True):
            continue  # a session that is asked for performance files may write a benchmark file
        if all(facts[name] for name in WHEN_FOR.get((code, ecosystem), WHEN.get((code, ecosystem), WHEN.get(code, ())))):
            found.append(facts)
    return found


def designer_reads(kind, facts):
    """The ids of the entries a session of a designer of ``kind`` files reads before it writes: what
    the builder of its prompt and the two functions that follow it (for the job's edition, and for a
    benchmark file beside the session's files) take from the catalog and put into the prompt, as
    design_tests joins the three (the test below reads that join). ``benchmark``: the session's leaf
    has a benchmark file or may get one in this round, which a session asked for performance files
    always may. A session of vitest or Jest files that is asked for performance files is one of a leaf
    whose benchmark files are ES modules (design_tests gives the builder that language as ``benchmarks``:
    its timed_in, which the test below reads)."""
    payload = {**({"left_out_capabilities": {"labels": ["Another"], "more": 0}} if facts["left_out"] else {}),
               **({"kept_files": ["kept.py"]} if facts["kept"] else {})}
    named = {name: facts.get(name, False) for name in ("graph", "scenarios", "migration", "declared", "earlier", "revision")}
    taken, prompt = _taken(lambda: leaf_test_design._designer_prompt(
        60, performance=performance.normalize(True) if facts.get("performance") else None, kind=kind,
        runner="jest" if facts.get("jest") else None,
        benchmarks=languages.NODE if kind == ecosystems.NODE and facts.get("performance") else None, **named)
        + leaf_test_design._edition_told(payload)
        # A leaf whose benchmark files are ES modules is held to the rule in every session, whatever the round
        # asks of it or holds (design_tests gives the paragraph ``leaf in es_timed`` as its last argument). It is
        # rendered so, with no leaf asked and no file accepted: what such a session reads rests on that argument.
        # And as design_tests joins it: not for a leaf of a compiled language, whatever its round holds.
        + ("" if kind in languages.compiled() else leaf_test_design._benchmark_files_told(
            facts.get("performance", False), "leaf",
            {"leaf"} if facts.get("benchmark") and kind != ecosystems.NODE else set(),
            [], kind == ecosystems.NODE and bool(facts.get("benchmark")))))
    return {key for key, text in taken.items() if text in prompt}


def author_reads(ecosystem, facts):
    """The ids of the entries an author of ``ecosystem`` source reads before it writes: what its prompt
    takes from the catalog (with the line on the comparison with the original, where the job says one,
    and the lines of a job that builds),
    the words of its contract (with its note on releases of the project's own packages, where the
    install holds some), and the notice of the verifier's files."""
    from nanolize import original_overlap, rewrite
    from nanolize.job_tools import authoring

    def read():
        # A job whose owner has drafts over the limit sent back: under "on" its authors are told from the
        # first call, under "auto" only once drafts were over the limit (no progress yet: not told).
        wanted = {"original_overlap": {"mode": "on" if facts["compared"] else "auto", "max_percent": 40,
                                       "max_function_percent": 60, "function_lines": 8, "max_rewrites": 1}}
        rewrite.author_prompt("/workspace", "/workspace/contract.json", controller=facts["controller"],
                              graph=facts["graph"], overlap=original_overlap.prompt_note(wanted, None),
                              verifier_files=True, python="/python",
                              ecosystem=ecosystem if ecosystem != ecosystems.PYTHON else None,
                              # The lines of a job that builds, as the job makes them for its authors' prompt.
                              build=authoring.build_lines(recipes=facts["recipes"], compiled=facts["built"]))
        # The paragraph on the verifier's machinery for compiled languages is in the contract of a plan whose
        # checks hold a designed file of one (rewrite.contract), unless the contract was sealed before it was.
        rewrite.contract_wording(facts["graph"], compiled=facts["compiled"] and not facts["sealed_before"])
        # What the contract adds where the install holds releases (rewrite.own_releases_told): not in a contract
        # that was sealed before contracts had the field, nor in one made while the install could not be read.
        if facts["releases"] and not facts["sealed_before"]:
            prompts.text("author.contract.own_releases")
            rewrite.own_releases_rule()
        # The notice names the directories of placed designed tests, with their note, where the seal recorded
        # them (rewrite.designed_directories): not in a notice written before notices named them.
        rewrite.verifier_notice(["LICENSE"], node=ecosystem == ecosystems.NODE,
                                designed=["src/nanolize_contracts/"] if facts["placed"] and not facts["sealed_before"] else ())
    # The contract's note on carried files is there only for a manifest that carries files (contract_wording).
    return set(_taken(read)[0]) - (set() if facts["carried"] else {"author.contract.carried_files"})


class TheTableAndTheCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = prompts.reason_codes()
        cls.codes = {row["code"] for row in cls.rows}
        cls.found = {name: read(_tree(name), places) for name, places in READ.items()}

    def test_the_catalog_declares_the_table_and_has_no_problem_with_it(self):
        self.assertGreater(len(self.rows), 80)
        self.assertEqual({row["producer"] for row in self.rows}, set(prompts.PRODUCERS))
        self.assertEqual([item for item in prompts.problems() if "reason_codes" in item], [])

    def test_every_word_where_a_code_can_stand_is_a_code_of_the_table_or_named_as_none(self):
        self.assertEqual(set(OTHER), set(READ))
        for name, (found, _) in self.found.items():
            with self.subTest(module=name):
                # A row declares its code for the modules it names and for no other: a word that is a row of
                # another producer or of another module does not pass here on that row.
                declared = declared_for(self.rows, name)
                # A word that is neither: a new code (give it a row of the catalog's reason_codes that names
                # this module, with how its producer is told) or another word (name it in OTHER, with what it is).
                self.assertEqual(found - declared - OTHER[name], set(), "words of " + name + " without a row")
                # And the lists here name nothing that is gone, or that a row declares for the module.
                self.assertEqual(OTHER[name] - found, set(), "no longer in " + name)
                self.assertEqual(OTHER[name] & declared, set(), "named as no code, and a row names the module for it")

    def test_the_rows_of_a_design_that_asks_nobody_name_where_their_code_is_decided_and_for_which_commands(self):
        # The row of designed_form_not_available named a function that neither holds nor gives the code (which
        # other form a command starts): the lock asks of a place in the design module only that its function
        # exists. Its places are the two that judge by the runners a design writes files for.
        from nanolize import execution
        modules = {"execution.py": execution, "leaf_test_design.py": leaf_test_design}
        rows = {row["code"]: row for row in self.rows}
        for code, word in (("designed_form_not_available", "DESIGNED_RUNNERS"), ("test_runner_not_installed", "runner_absent")):
            for place in rows[code]["enforced"]:
                name, _, function = place.partition(":")
                with self.subTest(code=code, place=place):
                    self.assertIn(word, inspect.getsource(getattr(modules[name], function)))
        self.assertNotIn("DESIGNED_RUNNERS", inspect.getsource(leaf_test_design.other_form))
        # And the row of test_runner_not_installed says for which commands the code is given: the two ways of
        # naming the runner's file that are judged, and that every other command is not (it said the file was
        # looked for in the tree and in what the manifest lends, of any command).
        why = rows["test_runner_not_installed"]["why"]
        for words in ("Named by its whole path, it is looked for at that path alone",
                      "named by a path below a dependency directory",
                      "through a launcher by its bare name, or names its file by any other relative path, is not judged"):
            self.assertIn(words, why)
        absent = leaf_test_design.runner_absent
        start = ["--json", "--outputFile={junit_path}"]
        self.assertEqual(absent({"argv": ["node", "/nowhere/jest/bin/jest.js", "{test_file}", *start]}, "/nowhere")["looked"],
                         ["/nowhere/jest/bin/jest.js"])
        self.assertEqual(absent({"argv": ["node", "node_modules/jest/bin/jest.js", "{test_file}", *start]}, "/nowhere")["looked"],
                         ["the tree"])
        for argv in (["npx", "jest", "{test_file}", *start], ["node", "tools/jest/bin/jest.js", "{test_file}", *start]):
            self.assertIsNone(absent({"argv": argv}, "/nowhere"), argv)

    def test_a_row_names_modules_that_refuse_its_producers_work_and_its_ecosystems_files(self):
        self.assertEqual(set(WHOSE), set(READ))
        for row in self.rows:
            for place in row["enforced"]:
                name, _, function = place.partition(":")
                whose = WHOSE.get(name)  # a file that is not read holds a constant, and is named beside one that is
                with self.subTest(code=row["code"], place=place):
                    if isinstance(whose, dict):
                        self.assertEqual(whose.get(function), row["producer"], "a function of " + name + " that refuses "
                                         "this producer's work")
                    elif whose is not None:
                        self.assertEqual(whose, row["producer"])
        # A place that judges the files of one ecosystem: every code it holds has a row for that ecosystem
        # which names the module. (A code that a place for both ecosystems gives to one alone is not seen.)
        for ecosystem, places in ONLY.items():
            for place in places:
                name, _, function = place.partition(":")
                found = read(_tree(name), [("function", function)] if function else READ[name])
                self.assertFalse([item for item in found[1] if item.startswith("no ")], place)
                self.assertLessEqual(SPARED.get(place, set()), found[0], place)  # nothing is listed that is gone
                never = NEVER_GIVEN.get((place, ecosystem), set())
                self.assertLessEqual(never, found[0], place)
                self.assertFalse([row for row in self.rows if row["code"] in never and ecosystem in row["ecosystems"]],
                                 "a row says the code of a file that is never given it here")
                for code in sorted(found[0] & declared_for(self.rows, name) - SPARED.get(place, set()) - never):
                    with self.subTest(code=code, place=place):
                        self.assertTrue([row for row in self.rows if row["code"] == code and ecosystem in row["ecosystems"]
                                         and name in [item.partition(":")[0] for item in row["enforced"]]],
                                        "given to a file of " + ecosystem + " here, and no row says so")
        # A place that judges the files of several ecosystems: every code it holds has such a row for each of
        # them, but for those the place is said to give the code to the files of others alone. So for a place
        # that judges the files of every design, whose ecosystems are all that a design writes files in.
        designing = (*(entry.name for entry in ecosystems.ECOSYSTEMS.values() if entry.designs), *languages.compiled())
        self.assertEqual(set(designing), {ecosystems.PYTHON, ecosystems.NODE, *languages.compiled()})
        self.assertFalse(set(SEVERAL) & set(EVERY))
        for place, (given, some) in {**SEVERAL, **{place: (designing, some) for place, some in EVERY.items()}}.items():
            name, _, function = place.partition(":")
            found = read(_tree(name), [("function", function)])
            self.assertFalse([item for item in found[1] if item.startswith("no ")], place)
            self.assertLessEqual(SPARED.get(place, set()), found[0], place)  # nothing is listed that is gone
            held = found[0] & declared_for(self.rows, name) - SPARED.get(place, set())
            self.assertLessEqual(set(some), held, "said of " + place + ", and no code that stands there")
            for code in sorted(held):
                self.assertLess(set(some.get(code, ())), set(given), code)  # an exception names fewer than all
                for ecosystem in some.get(code, given):
                    with self.subTest(code=code, place=place, ecosystem=ecosystem):
                        self.assertTrue([row for row in self.rows if row["code"] == code and ecosystem in row["ecosystems"]
                                         and name in [item.partition(":")[0] for item in row["enforced"]]],
                                        "given to a file of " + ecosystem + " here, and no row says so")

    def test_a_code_no_row_is_asked_for_is_one_the_gate_of_that_language_never_gives(self):
        # NEVER_GIVEN is held to what the gates do: for each language of the place, a scenario file that also
        # registers a test. Where the language's toolkit refuses that itself, the design's code is never given
        # and the list may name it; where the design gives its code, the list may not.
        files = {
            languages.CPP: ("scenario_one.cpp", '#include "nanolize.h"\n#include <string>\n\n'
                                                'NANOLIZE_SCENARIO(shown) { return std::string("a"); }\n'
                                                "NANOLIZE_TEST(checked) { NANOLIZE_CHECK(1 == 1); }\n"),
            languages.RUST: ("scenario_one.rs", "pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {\n"
                                                '    vec![("shown", shown)]\n}\n\nfn shown() -> String {\n    String::new()\n}\n\n'
                                                "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"checked\", checked)]\n}\n\n"
                                                "fn checked() {\n    assert_eq!(1, 1);\n}\n"),
            languages.GO: ("scenario_one.go", '//go:build nanolize\n\npackage one\n\nimport (\n\t"nanolize"\n\t"testing"\n)\n\n'
                                              'func init() {\n\tnanolize.Scenario("shown", func() string { return "a" })\n}\n\n'
                                              'func TestChecked(t *testing.T) {\n\tt.Fatal("x")\n}\n')}
        self.assertEqual(set(files), set(languages.compiled()))
        place, code = "leaf_test_design.py:_compiled_reasons", "test_in_scenario_file"
        for language, (name, text) in files.items():
            with self.subTest(language=language), tempfile.TemporaryDirectory() as tree:
                reasons = leaf_test_design._compiled_reasons(
                    {"path": "tests/nanolize_contracts/one/" + name, "content": text}, "one", tree, set(), language, "scenario")
                given = code in reasons
                self.assertEqual(code in NEVER_GIVEN.get((place, language), set()), not given, reasons)
                self.assertEqual(reasons[0], code if given else leaf_test_design.REFUSED_BEFORE_BUILD)
        self.assertEqual(set(NEVER_GIVEN), {(place, languages.CPP)})

    def test_a_code_the_performance_gate_gives_some_languages_alone_is_one_the_others_files_never_get(self):
        # SEVERAL says by hand that the gate of a performance file gives no_benchmark_function and
        # invalid_benchmark_function to no file of a compiled language, and that the reader of the measured
        # functions' names gives repeated_test_name to a Python file alone. Held to the gate, with files that
        # break each rule: what the list says is never given is not given, and what it says is given, is.
        from nanolize import benchmark_generators, es_bench
        gate = SEVERAL["leaf_test_design.py:_performance_reasons"][1]
        names = SEVERAL["design_static.py:description_reasons"][1]
        self.assertEqual(set(gate["no_benchmark_function"]), {ecosystems.PYTHON, ecosystems.NODE})
        self.assertEqual(set(gate["invalid_benchmark_function"]), {ecosystems.PYTHON, ecosystems.NODE})
        self.assertEqual(set(names["repeated_test_name"]), {ecosystems.PYTHON})
        said = "// Sorts ten thousand numbers.\n"
        # For each compiled language: a benchmark file with these workloads, each under a comment of one
        # sentence.
        files = {
            languages.CPP: lambda workloads: '#include "nanolize.h"\n' + "".join(
                said + "NANOLIZE_BENCH(%s) { volatile int kept = 1; (void)kept; }\n" % name for name in workloads),
            languages.RUST: lambda workloads: (
                "use std::hint::black_box;\n\npub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![\n"
                + "".join("        " + said + '        ("%s", Box::new(|| { black_box(1 + 1); })),\n' % name
                          for name in workloads)
                + "    ]\n}\n"),
            languages.GO: lambda workloads: (
                '//go:build nanolize\n\npackage bench\n\nimport "nanolize"\n\nvar kept int\n\nfunc init() {\n'
                + "".join("\t" + said + '\tnanolize.Bench("%s", func() { kept = 1 + 1 })\n' % name
                          for name in workloads) + "}\n")}
        self.assertEqual(set(files), set(languages.compiled()))

        def reasons(language, name, text, record=None):
            with tempfile.TemporaryDirectory() as tree:
                return leaf_test_design._performance_reasons(
                    {"kind": "time", "language": language, "path": leaf_test_design._directory("one") + name,
                     "content": text}, "one", Path(tree), set(), record=record)
        for language, written in files.items():
            name = languages.get(language).designed_name("benchmark", "one")
            with self.subTest(language=language):
                self.assertEqual(reasons(language, name, written(["first", "second"])), [])  # the form is a file's
                # No registration, and one name twice: the language's toolkit refuses the file before this gate
                # reads its workloads, so neither code of the gate is given.
                for workloads in ([], ["first", "first"]):
                    found = reasons(language, name, written(workloads))
                    self.assertEqual(found[0], leaf_test_design.REFUSED_BEFORE_BUILD, found)
                    self.assertFalse({"no_benchmark_function", "repeated_test_name"} & set(found), found)
                # And the toolkit's reader names no fault of a registration's form: the gate has none to give.
                read = benchmark_generators.of(language).benchmarks(
                    {"content": written(["first", "second"]), "language": language})
                self.assertEqual([wrong for _, _, wrong, _ in read], [None, None])
                many = reasons(language, name, written(["w%d" % index for index in range(performance.MAX_CASES + 1)]))
                self.assertEqual(many[0], "too_many_benchmark_functions", many)
                self.assertNotIn("invalid_benchmark_function", many)
        # A file of ES modules is given the gate's two codes, and its reader lists an exported name once.
        form = ecosystems.forms(ecosystems.NODE)[0]
        record, name = {"language": languages.NODE, "form": form}, es_bench.file_name("one", form)
        comment = "/** Sorts ten thousand numbers. */\n"
        self.assertEqual(reasons(languages.NODE, name, comment + "export function bench_one() { return 1; }\n", record), [])
        self.assertEqual(reasons(languages.NODE, name, "export const kept = 1;\n", record), ["no_benchmark_function"])
        self.assertEqual(reasons(languages.NODE, name, comment + "export function* bench_one() { yield 1; }\n", record)[0],
                         "invalid_benchmark_function")
        twice = reasons(languages.NODE, name, comment + "export function bench_one() { return 1; }\n"
                        + comment + "function bench_one() { return 2; }\nexport { bench_one };\n", record)
        self.assertNotIn("repeated_test_name", twice)

    def test_a_designers_row_for_a_compiled_language_names_a_place_that_judges_its_files(self):
        # ONLY asks that a code of a place for a compiled language has a row for the language. The other way
        # round: a designer's row that names such a language names a place that can give its code to a file
        # of it, which is a place of that language (ONLY) or one that judges the files of every design (in
        # no ecosystem's list). A row that names the language beside the Python or the Node gate alone would
        # say of a C++ file what no place does.
        def judges(place, language):
            name, _, function = place.partition(":")
            listed = {ecosystem for ecosystem, places in ONLY.items() if name in places or place in places}
            return not listed or language in listed
        checked = 0
        for row in self.rows:
            for language in set(row["ecosystems"]) & set(languages.compiled()):
                if row["producer"] != DESIGNER:
                    continue
                checked += 1
                with self.subTest(code=row["code"], language=language):
                    self.assertTrue([place for place in row["enforced"] if judges(place, language)],
                                    "no place of the row judges a file of " + language)
        self.assertGreater(checked, 30)
        self.assertFalse(judges("design_static.py:static_reasons", languages.CPP))
        self.assertFalse(judges("leaf_test_design.py:_es_contract_reasons", languages.GO))
        self.assertTrue(judges("leaf_test_design.py:_compiled_reasons", languages.RUST))
        self.assertTrue(judges("leaf_test_design.py:_trial", languages.CPP))

    def test_what_the_reading_cannot_find_is_listed_by_hand(self):
        for name, (_, unread) in self.found.items():
            with self.subTest(module=name):
                listed = BUILT.get(name, {})
                self.assertEqual([item for item in unread if not any(item.startswith(known) for known in listed)], [],
                                 "a code that is put together or passed as a name: write it out, or list it in BUILT")
                self.assertEqual([known for known in listed if not any(item.startswith(known) for item in unread)], [],
                                 "listed in BUILT and no longer written")

    def test_every_row_is_one_the_reading_finds(self):
        # A row whose code no place of READ holds is a row the first test would not miss if its code changed.
        for row in self.rows:
            with self.subTest(code=row["code"]):
                files = [place.partition(":")[0] for place in row["enforced"]]
                read_here = [name for name in files if name in READ and row["code"] in self.found[name][0]]
                self.assertTrue(read_here, "no file that enforces it is read for it: " + ", ".join(files))

    def test_a_row_is_told_for_each_ecosystem_a_job_can_refuse_it_in(self):
        designing = {entry.name for entry in ecosystems.ECOSYSTEMS.values() if entry.designs} | set(languages.compiled())
        for row in self.rows:
            with self.subTest(code=row["code"]):
                if row["producer"] == "test_designer":  # a test is designed only for these
                    self.assertLessEqual(set(row["ecosystems"]), designing)
                for told in row["told"]:
                    if told == prompts.LOCAL_CHECK:
                        for ecosystem in row["ecosystems"]:
                            program = PROGRAMS.get((row["producer"], ecosystem))
                            self.assertIsNotNone(program, "no program is handed to this producer for " + ecosystem)
                            printed = PRINTED.get(row["code"], row["code"])
                            if row["producer"] == "test_designer":
                                # The program names the code for a file that breaks the rule.
                                self.assertIn(row["code"], BROKEN[ecosystem], "no file that breaks the rule to show it by")
                                lines = self.reported(ecosystem, *BROKEN[ecosystem][row["code"]])
                                self.assertTrue([line for line in lines if printed in line],
                                                "the program does not report it: " + " | ".join(lines)[:300])
                            else:  # an author's program: run in a workspace with a draft that breaks the rule
                                self.assertIn(row["code"], DRAFTS, "no draft that breaks the rule to show it by")
                                report = self.checked(ecosystem, DRAFTS[row["code"]])
                                self.assertIn(printed, report, "the self-check does not report it")
        # And no file stands here for a code that no row tells by the local check.
        local = {(row["code"], ecosystem) for row in self.rows if prompts.LOCAL_CHECK in row["told"]
                 and row["producer"] == "test_designer" for ecosystem in row["ecosystems"]}
        self.assertEqual({(code, ecosystem) for ecosystem, files in BROKEN.items() for code in files} - local, set())
        self.assertEqual(set(DRAFTS), {row["code"] for row in self.rows if prompts.LOCAL_CHECK in row["told"]
                                       and row["producer"] == "author"})

    def checked(self, ecosystem, draft):
        """What the self-check an author of ``ecosystem`` source is handed reports of a workspace that holds
        the file ``draft``: the keys of its report."""
        import json
        import subprocess
        import sys

        from nanolize import author_selfcheck
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".nanolize-rewrite").mkdir()
            (root / draft).parent.mkdir(parents=True)
            (root / draft).write_text("VALUE = 1\n")
            # The script of a workspace whose selected capabilities own source of that ecosystem alone.
            source = "src/a.ts" if ecosystem == ecosystems.NODE else "pkg/a.py"
            author_selfcheck.install(root, {"checks": []}, {"selection": {"kept": ["app"]}, "checks": {"retained": []},
                                                            "capabilities": [{"id": "app", "files": [source]}]})
            done = subprocess.run([sys.executable, "-B", str(root / ".nanolize-rewrite" / "selfcheck.py"), "--static"],
                                  cwd=root, capture_output=True, text=True, env={"PATH": ""})
        return set(json.loads(done.stdout))

    def reported(self, ecosystem, name, text, told):
        """What the program a designer of ``ecosystem`` files is handed says of the file ``name`` with ``text``."""
        from nanolize import design_static, design_static_es
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / name
            path.write_text(text, encoding="utf-8")
            report = design_static.report if ecosystem == ecosystems.PYTHON else design_static_es.report
            passes, lines = report(str(path), **told)
        self.assertTrue(lines, name)
        return lines

    def test_a_telling_is_the_words_of_an_entry(self):
        # A row that names an entry says which words of it state the rule, and the entry holds them: a
        # sentence that is taken out or reworded, and a row pointed at another entry, fail here.
        entries = prompts.entries()
        for row in self.rows:
            with self.subTest(code=row["code"], ecosystems=row["ecosystems"]):
                told = [name for name in row["told"] if name not in prompts.TOLD]
                self.assertEqual(sorted(row.get("words", {})), sorted(told))
                for name, words in row.get("words", {}).items():
                    self.assertIn(row["producer"], entries[name]["roles"])
                    self.assertIn(words, entries[name]["text"], name)
                    self.assertGreater(len(words), 15, "too short to be the words of a rule: " + words)

    def test_a_telling_is_read_by_the_session_that_can_be_given_the_code(self):
        # An entry tells a producer a rule only where the session whose work the code is given to reads it.
        # Every entry a row names is read by such a session; and the row says so where not every such
        # session reads one (``gap``), which is a rule told on one path and enforced on another.
        reads = {"test_designer": designer_reads, "author": author_reads}
        cache = {}
        for row in self.rows:
            told = [name for name in row["told"] if name not in prompts.TOLD]
            if not told:
                self.assertNotIn("gap", row, row["code"])
                continue
            for ecosystem in row["ecosystems"]:
                with self.subTest(code=row["code"], ecosystem=ecosystem):
                    given = sessions(row["producer"], ecosystem, row["code"])
                    self.assertTrue(given, "no session for work of this ecosystem can be given the code")
                    read = []
                    for facts in given:
                        key = (row["producer"], ecosystem, tuple(facts.items()))
                        if key not in cache:
                            cache[key] = reads[row["producer"]](ecosystem, facts)
                        read.append(cache[key])
                    for name in told:
                        self.assertTrue(any(name in found for found in read), name + " is read by no session that can "
                                        "be given the code")
                    untold = [facts for facts, found in zip(given, read) if not set(told) & found
                              and prompts.LOCAL_CHECK not in row["told"]]
                    where = sorted({", ".join(name for name, value in facts.items() if value) or "nothing more"
                                    for facts in untold})[:4]
                    self.assertLess(len(untold), len(given), "no session that can be given the code reads a telling")
                    if untold:
                        self.assertIn("gap", row, "a session reads none of the tellings, for one with: " + "; ".join(where))
                    else:
                        self.assertNotIn("gap", row, "every session that can be given the code reads a telling")

    def test_the_facts_of_a_session_are_the_ones_its_callers_decide(self):
        # What the test above renders is what a job gives a session only as long as the job joins the same
        # pieces: the designer's prompt is its builder's, what follows it for the job's edition, and what
        # follows that for a benchmark file beside the session's files.
        design = _definition(_tree("leaf_test_design.py"), "design_tests")
        prompt = next(node.value for node in ast.walk(design) if isinstance(node, ast.Assign)
                      and [getattr(target, "id", None) for target in node.targets] == ["prompt"])
        self.assertIsInstance(prompt, ast.BinOp)
        # (Not for a leaf of a compiled language: no gate holds its files against a benchmark file.)
        # And for a leaf whose benchmark files are ES modules in every session: its gate knows one by its name.
        self.assertEqual(ast.unparse(prompt.right),
                         "'' if leaf in compiled else _benchmark_files_told(timed, leaf, asks, accepted, leaf in es_timed)")
        prompt = prompt.left
        self.assertEqual((ast.unparse(prompt.left.func), ast.unparse(prompt.right)), ("_designer_prompt", "_edition_told(payload)"))
        given = [ast.unparse(node.args[2]) for node in ast.walk(design) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == "_run" and ast.unparse(node.args[0]) == "'test_designer'"]
        self.assertEqual(given, ["prompt"])  # and that text, nothing else, is what its session is started with
        passed = {keyword.arg for keyword in prompt.left.keywords} | {"light_seconds", "graph", "owned"}
        self.assertEqual(passed, set(inspect.signature(leaf_test_design._designer_prompt).parameters))
        # ``benchmarks`` says, as ``kind`` and ``runner`` do, of which files the session's are (the language of
        # its leaf's benchmark files where another generator than the native one writes them) and is no fact of
        # a session of pytest files: such a session reads the same with it and without, whatever it is asked.
        switches = passed - {"light_seconds", "owned", "kind", "runner", "benchmarks"}
        self.assertEqual(set(DESIGNER_FACTS[ecosystems.PYTHON]) - {"left_out", "kept", "benchmark"}, switches)
        for values in itertools.product((False, True), repeat=len(switches)):
            told = dict(zip(sorted(switches), values))
            told["performance"] = performance.normalize(True) if told["performance"] else None
            self.assertEqual(leaf_test_design._designer_prompt(60, benchmarks=languages.NODE, **told),
                             leaf_test_design._designer_prompt(60, **told), told)
        # For a session of vitest or Jest files it is a fact, which goes with ``performance``: asked for
        # performance files, the session reads with that language what a benchmark file of ES modules is, and
        # without it nothing of one; not asked for them, it reads the same with it and without.
        builder, timed = leaf_test_design._designer_prompt, performance.normalize(True)
        for runner in leaf_test_design.designed_runners(ecosystems.NODE):
            for graph, earlier, revision in itertools.product((False, True), repeat=3):
                told = {"kind": ecosystems.NODE, "runner": runner, "graph": graph, "earlier": earlier, "revision": revision}
                self.assertEqual(builder(60, benchmarks=languages.NODE, **told), builder(60, **told), told)
                for declared in (False, True):
                    asked = {**told, "performance": timed, "declared": declared}
                    self.assertEqual(builder(60, **asked), builder(60, **told), asked)
                    self.assertNotEqual(builder(60, benchmarks=languages.NODE, **asked), builder(60, **asked), asked)
        # The runner is the one of the form the session's leaf is asked in (asked_as: the form of the leaf's own
        # command where it has one, else the form of the design's one command), which only a Node project's
        # files have more than one of; a leaf of a compiled language has none.
        self.assertEqual(next(ast.unparse(keyword.value) for keyword in prompt.left.keywords if keyword.arg == "runner"),
                         "asked_as(leaf)[1]['runner'] if asked_as(leaf)[1] and leaf not in compiled else None")
        asked_as = next(node for node in ast.walk(design) if isinstance(node, ast.FunctionDef) and node.name == "asked_as")
        self.assertEqual([ast.unparse(node.value) for node in ast.walk(asked_as) if isinstance(node, ast.Return)],
                         ["(designed_for(own[leaf]), form_of(own[leaf])) if leaf in own else (written, form)"])
        # And the language of the leaf's benchmark files, where their generator is not the native one: what a
        # session of vitest or Jest files reads of performance files turns on it, and it reads that only where
        # it is asked for them.
        self.assertEqual(next(ast.unparse(keyword.value) for keyword in prompt.left.keywords if keyword.arg == "benchmarks"),
                         "timed_in(leaf)")
        none = dict.fromkeys(DESIGNER_FACTS[ecosystems.NODE], False)
        self.assertFalse({name for name in designer_reads(ecosystems.NODE, none) if "performance" in name})
        self.assertIn("test_designer.performance.node.rules",
                      designer_reads(ecosystems.NODE, {**none, "performance": True, "benchmark": True}))
        self.assertEqual(leaf_test_design.designed_runners(ecosystems.NODE), ["vitest", "jest"])
        self.assertEqual(leaf_test_design.designed_runners(ecosystems.PYTHON), ["pytest"])
        self.assertLess(set(DESIGNER_FACTS[ecosystems.NODE]) - {"jest"}, set(DESIGNER_FACTS[ecosystems.PYTHON]))
        # A session of either runner reads how its own files are named, and neither reads the other's.
        for jest, own, other in ((False, "test_designer.vitest", "test_designer.jest"),
                                 (True, "test_designer.jest", "test_designer.vitest")):
            read = designer_reads(ecosystems.NODE, {**dict.fromkeys(DESIGNER_FACTS[ecosystems.NODE], False), "jest": jest})
            self.assertIn(own, read)
            self.assertNotIn(other, read)
        self.assertIn('"left_out_capabilities" in payload', inspect.getsource(leaf_test_design._edition_told))
        self.assertIn('"kept_files" in payload', inspect.getsource(leaf_test_design._edition_told))
        # A session that is asked for no performance files reads nothing of them but the one rule its own files
        # are held to, and that only beside a benchmark file; and one of a job that compares from the first call
        # reads the line on it, which is the gap the table names.
        plain = designer_reads(ecosystems.PYTHON, dict.fromkeys(DESIGNER_FACTS[ecosystems.PYTHON], False))
        self.assertFalse({name for name in plain if "performance" in name or "benchmark" in name})
        beside = designer_reads(ecosystems.PYTHON, {**dict.fromkeys(DESIGNER_FACTS[ecosystems.PYTHON], False), "benchmark": True})
        self.assertEqual(beside - plain, {"test_designer.benchmark_files"})
        told = {facts["compared"]: "author.prompt.original_overlap_refused" in author_reads(ecosystems.PYTHON, facts)
                for facts in sessions("author", ecosystems.PYTHON)}
        self.assertEqual(told, {True: True, False: False})

    def test_the_facts_of_a_compiled_designers_session_are_the_ones_its_builder_reads(self):
        # The sessions of a design of a compiled language's files are rendered for the facts DESIGNER_FACTS
        # names for the language. The two switches of the builder that it leaves out decide nothing there (a
        # graph contract's names are of modules, and no original test is migrated into such a file): a builder
        # that begins to read one of them for a compiled language changes a prompt here, and the list with it.
        switches = set(inspect.signature(leaf_test_design._designer_prompt).parameters)
        for language in languages.compiled():
            facts = set(DESIGNER_FACTS[language])
            self.assertEqual(facts & switches, {"scenarios", "performance", "declared", "earlier", "revision"})
            self.assertEqual(facts - switches, {"left_out", "kept"})  # design_tests joins on them
            # (Not on a benchmark file beside the session's files, as for a pytest or a Node leaf: the design
            # leaves that paragraph out for a compiled leaf. Rendered with the fact under which a session of
            # pytest files does read it, a compiled language's session reads none.)
            beside = {"benchmark": True}
            self.assertIn("test_designer.benchmark_files", designer_reads(
                ecosystems.PYTHON, {**dict.fromkeys(DESIGNER_FACTS[ecosystems.PYTHON], False), **beside}))
            self.assertNotIn("test_designer.benchmark_files", designer_reads(
                language, {**dict.fromkeys(DESIGNER_FACTS[language], False), **beside}))
            for told in ({}, {"scenarios": True, "earlier": True}, {"performance": performance.normalize(True)},
                         {"scenarios": True, "revision": True}):
                with self.subTest(language=language, told=sorted(told)):
                    plain = leaf_test_design._designer_prompt(60, kind=language, **told)
                    for left_out in ({"graph": True}, {"migration": True}, {"graph": True, "migration": True}):
                        self.assertEqual(leaf_test_design._designer_prompt(60, kind=language, **told, **left_out), plain)
            # And each switch the list names changes what the session reads.
            plain = leaf_test_design._designer_prompt(60, kind=language)
            for told in ({"scenarios": True}, {"earlier": True}, {"revision": True}, {"performance": performance.normalize(True)}):
                self.assertNotEqual(leaf_test_design._designer_prompt(60, kind=language, **told), plain, told)
            timed = leaf_test_design._designer_prompt(60, kind=language, performance=performance.normalize(True))
            self.assertNotEqual(leaf_test_design._designer_prompt(60, kind=language, performance=performance.normalize(True),
                                                                  declared=True), timed)

    def test_what_a_refusal_says_is_no_telling(self):
        # A sentence that reaches a producer with the refusal did not keep it from being refused.
        entries = prompts.entries()
        for row in self.rows:
            with self.subTest(code=row["code"]):
                self.assertEqual([told for told in row["told"] if told.startswith(AFTER)], [],
                                 "read when the work is refused: name it in said, and tell the rule before or say run only")
                self.assertEqual([said for said in row.get("said", ()) if not said.startswith(AFTER)], [],
                                 "said holds the words of the refusal; what is read before belongs in told")
        self.assertTrue(any("said" in row and row["told"] == [prompts.RUN_ONLY] for row in self.rows))
        for start in AFTER:  # each start still names entries
            self.assertTrue([key for key in entries if key.startswith(start)], start)
        # An entry that holds the words of a refused save is the said of a row: of the row of its code where
        # its id ends in one, else of the code its words are given under.
        said = {name: row["code"] for row in self.rows for name in row.get("said", ())}
        refused = {key for key in entries if key.startswith("shared.rejection.")}
        self.assertEqual(refused - set(said), set(), "words of a refusal that no row names in said")
        for name in refused:
            code = name.rpartition(".")[2]
            self.assertEqual(said[name], code if code in self.codes else "integration_rejected", name)
        # So for what the reading of authored files says of a file: the words of a finding are read with the
        # defect, under its one code, and its row names every one of them.
        findings = {key for key in entries if key.startswith("shared.own_release.")}
        self.assertEqual(len(findings), 16)
        self.assertEqual({said.get(name) for name in findings}, {"authored_file_names_own_release"},
                         "words of a finding that the row of its defect does not name in said")
        # And for the sentences of an issue that its candidate's author reads as the defect's detail: of what a
        # check's run recorded, and of the three defects whose issue is one text. The entry is the said of
        # the row of its code, which is the third part of its id (a clause of such a text is an entry below it).
        recorded = {key for key in entries if key.startswith("shared.own_release_run.")}
        self.assertEqual(len(recorded), 4)
        self.assertEqual({said.get(name) for name in recorded}, {"candidate_run_reads_own_release"})
        details = {key for key in entries if key.startswith("shared.candidate_defect.")}
        self.assertEqual({key.split(".")[2] for key in details},
                         {"import_shadowing", "test_machinery_referenced", "checks_added_files"})
        for name in details:
            self.assertEqual(said.get(name), name.split(".")[2], name)
        # No entry holds the words of the one code that is kept from its producer.
        self.assertEqual([key for key in entries if key.startswith(("shared.", "author.")) and key.endswith(tuple(UNTOLD))], [])
        # One rule for both producers: an entry of a designer's feedback whose id names a code of the table
        # holds words of that code's refusal, and is the said of every row of that code.
        designers = {}
        for row in self.rows:
            if row["producer"] == "test_designer":
                designers.setdefault(row["code"], []).append(row)
        named = 0
        for key in entries:
            if key.startswith("test_designer.feedback."):
                for code in set(key.split(".")[3:]) & set(designers):
                    named += 1
                    for row in designers[code]:
                        self.assertIn(key, row.get("said", ()), "words of the refusal " + code + " that its row does not name")
        self.assertGreater(named, 20)
        # That rule asks only of an id that names a code OF THE TABLE: the sentence of a refusal whose code had
        # no row passed it in silence (the one of uses_test_runner did). So every entry of a designer's feedback
        # is the said of a row, or is of a kind that is named with what it is; and nothing is named that is
        # gone from the catalog or has become the said of a row.
        self.assertEqual(unnamed_feedback(entries, self.rows), set(), "an entry of a designer's feedback that no row "
                         "names in said: name it in the row of its refusal, or say what it is in FEEDBACK_NOTES")
        self.assertEqual({key for key in FEEDBACK_NOTES if key not in entries or key in said
                          or key.startswith(tuple(FEEDBACK_LINES))}, set(),
                         "named as no said, and gone from the catalog, the said of a row, or of a kind named by its start")
        for start in FEEDBACK_LINES:  # each start still names an entry that no row names
            self.assertTrue([key for key in entries if key.startswith(start) and key not in said], start)

    def test_only_the_named_codes_have_no_telling(self):
        # A row that names no entry and no program says why, and its code is on a list here: "run only" is no
        # word that a new code gets for the asking.
        for word, held in ((prompts.UNTOLD, UNTOLD), (prompts.NOBODY, NOBODY), (prompts.RUN_ONLY, RUN_ONLY)):
            with self.subTest(told=word):
                self.assertEqual({row["code"] for row in self.rows if row["told"] == [word]} - held, set(),
                                 "codes that are " + word + " and not on the list of this test")
                self.assertEqual(held - {row["code"] for row in self.rows if word in row["told"]}, set())
        for row in self.rows:
            if set(row["told"]) & set(prompts.ALONE):
                with self.subTest(code=row["code"]):
                    self.assertEqual(len(row["told"]), 1)
                    self.assertGreater(len(row.get("why", "")), 40)
                    self.assertNotIn("words", row)
        self.assertEqual(len(UNTOLD), 1)  # the owner's decision: one code is kept from its producer

    def test_the_static_gates_codes_are_told_in_both_ecosystems(self):
        # The two gates before a run give the same codes; each ecosystem has its row, with its own telling.
        by_code = {}
        for row in self.rows:
            by_code.setdefault(row["code"], set()).update(row["ecosystems"])
        python = read(_tree("design_static.py"), READ["design_static.py"])[0] & self.codes
        node = read(_tree("design_static_es.py"), READ["design_static_es.py"])[0] & self.codes
        self.assertLessEqual(node, python)
        # A file of a compiled language can be given some of them as well, by the places that judge such a
        # file: only a code that one of those places holds may have a row for a compiled language.
        compiled = set().union(*(read(_tree(place.partition(":")[0]), [("function", place.partition(":")[2])]
                                      if ":" in place else READ[place])[0]
                                 for language in languages.compiled() for place in ONLY[language]))
        for code in node:
            allowed = set(languages.compiled()) if code in compiled else set()
            self.assertEqual(by_code[code] - allowed, {ecosystems.PYTHON, ecosystems.NODE}, code)
        for code in python:
            self.assertIn(ecosystems.PYTHON, by_code[code], code)


class TheReading(unittest.TestCase):
    """The reading over made-up modules: what it takes for a code and what it leaves."""

    def read(self, source, *places):
        return read(ast.parse(source), list(places) or [("all",)])

    def test_a_code_is_found_however_a_module_puts_it_on_a_refusal(self):
        source = '''
"""A module's text: not_a_code."""
LATE = "design_too_late"
PAIR = ("answer_too_long", "A sentence about it.")
NOTES = {"first_note": ("x",)}
def gate(text, record):
    """Its text: also_not_a_code."""
    reasons = []
    reasons.append("first_reason")
    reasons += ["second_reason", "names: " + text]
    found = {code for code, failed in (("third_reason", not text), ("fourth_reason" if text else "fifth_reason", True))
             if failed}
    if record.get("field_name") == "sixth_reason" or record["other_field"] or getattr(record, "attribute_name", None):
        return ["seventh_reason", *reasons]
    record.setdefault("ninth_reason", []).append(text)
    said = {"tenth_reason": "A sentence.", "eleventh_reason": ("Two ", "sentences."), "twelfth_reason": "One: " + text}
    kept = {"a_field": 1, "its_note": "A sentence beside a number."}
    return {"round": 1, "reasons": sorted(found), "state_of": "eighth_reason", "more_of": LATE}
'''
        found, unread = self.read(source)
        reasons = {"first_reason", "second_reason", "third_reason", "fourth_reason", "fifth_reason", "sixth_reason",
                   "seventh_reason", "eighth_reason", "ninth_reason", "tenth_reason", "eleventh_reason", "twelfth_reason"}
        # A key counts where its mapping gives every key a text: a table of codes. A record's key does not.
        self.assertEqual(found, {"design_too_late", "answer_too_long", "first_note", *reasons})
        self.assertEqual(unread, [])
        self.assertEqual(self.read(source, ("all", "keys"))[0] - found, {"state_of", "more_of", "a_field", "its_note"})
        self.assertEqual(self.read(source, ("table", "NOTES"))[0], {"first_note"})
        # In one function: its words, and the word a name of the module's top level holds.
        self.assertEqual(self.read(source, ("function", "gate"))[0], {*reasons, "design_too_late"})

    def test_a_code_that_is_put_together_or_held_by_another_modules_name_is_found(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            (package / "limits.py").write_text('TOO_SLOW = "run_too_slow"\nFIRST, SECOND = "first_limit", "second_limit"\n'
                                               'WORDS = "A sentence, no code."\nBOUND = 3\n')
            source = '''
from . import limits as held
from .limits import FIRST, WORDS, BOUND
from .missing import GONE
def gate(test, kind):
    if test.get("slow"):
        return [held.TOO_SLOW, held.WORDS]
    reasons = [FIRST, WORDS, GONE, str(BOUND)]
    reasons.append("gpu_" + kind + "_not_offered")
    reasons.append("%s_refused" % kind)
    reasons.append(f"file_{kind}")
    reasons.append("A sentence, " + kind + " and a full stop.")
    return {"reason": "late_answer" if test else held.SECOND, "paths": ["a_path"], "other": "not_read_here"}
'''
            found, unread = read(ast.parse(source), [("all",)], package)
            self.assertEqual(found, {"run_too_slow", "first_limit", "second_limit", "late_answer", "a_path", "not_read_here"})
            self.assertEqual(sorted(unread), ["builds '%s_refused' % kind", "builds 'gpu_' + kind",
                                              "builds 'gpu_' + kind + '_not_offered'", "builds f'file_{kind}'"])
            # What a written mapping holds under one key, wherever in the file it stands.
            self.assertEqual(read(ast.parse(source), [("value", "reason")], package), ({"late_answer"}, []))

    def test_a_table_and_a_set_give_their_codes_whatever_their_form_and_a_call_its_first_argument(self):
        source = '''
REJECTIONS = {"shadow": "modules that shadow", "kept_file": "files the job keeps"}
ISSUES = frozenset({"unmeasured", "import_shadowing"})
def judge(reason, paths):
    issues = [_issue("checks_added_files", "A sentence.", paths), legacy._issue("other_issue", "Another.")]
    issues.append(_issue(reason, "A third."))
    return issues
'''
        found, unread = self.read(source, ("table", "REJECTIONS"), ("names", "ISSUES"), ("call", "_issue"))
        self.assertEqual(found, {"shadow", "kept_file", "unmeasured", "import_shadowing", "checks_added_files", "other_issue"})
        self.assertEqual(unread, ["_issue(reason, 'A third.')"])
        self.assertEqual(self.read(source, ("table", "MISSING"), ("function", "missing"), ("table", "ISSUES"))[1],
                         ["no table MISSING", "no function missing", "no table ISSUES"])
        # A table whose sentences are read from the prompt catalog is what a function returns: its keys are read.
        source = '''
def notes():
    return {"first_code": (read("an.entry"),), "second_code": (read("another.entry"),)}
def judge(reason, paths):
    return reason
'''
        self.assertEqual(self.read(source, ("returned", "notes"), ("returned", "judge"), ("returned", "missing")),
                         ({"first_code", "second_code"}, ["no table returned by judge", "no table returned by missing"]))

    def test_a_code_cannot_be_put_on_a_comparison_past_the_table(self):
        # An issue voids an author's work whether or not the repair knows its code. Three ways lead past the
        # function the lock reads issues by, and each is closed.
        rows = prompts.reason_codes()

        def new(name, source):
            """The words the lock finds in the module with this source that no row and no list names."""
            return read(ast.parse(source), READ[name])[0] - declared_for(rows, name) - OTHER[name]
        constant = ('\nCODE_COPIED = "authored_file_copies_own_release"\n\n\ndef issue_copied(reached):\n'
                    '    return {"code": CODE_COPIED, "detail": "x", "paths": sorted(reached)}\n')
        written = '\ndef issue_copied(reached):\n    return {"code": "authored_file_copies_own_release", "paths": sorted(reached)}\n'
        reason = ('\ndef refuse(found):\n    reasons = []\n    reasons.append("run_refuses_authored_file")\n'
                  '    return {"status": "refused", "reason": "record_refuses_authored_file"}\n')
        # 1. A second code in one of the two judges that make their issue themselves.
        for name in ("own_releases.py", "own_release_watch.py"):
            source = (SOURCE / name).read_text(encoding="utf-8")
            with self.subTest(module=name):
                self.assertEqual(new(name, source), set())
                self.assertEqual(new(name, source + constant), {"authored_file_copies_own_release"})
                self.assertEqual(new(name, source + written), {"authored_file_copies_own_release"})
                self.assertEqual(new(name, source + reason), {"run_refuses_authored_file", "record_refuses_authored_file"})
        # 2. An issue the verifier or the comparison writes out as a mapping, beside the ones they make with _issue.
        name = "verification.py"
        source = (SOURCE / name).read_text(encoding="utf-8")
        self.assertEqual(new(name, source), set())
        self.assertEqual(new(name, source + "\n\ndef removed_files_issue(paths):\n    return {'code': "
                                            "'checks_removed_files', 'detail': 'x', 'paths': sorted(paths)}\n"),
                         {"checks_removed_files"})
        name = "capability_verification.py"
        source = (SOURCE / name).read_text(encoding="utf-8")
        appended = "        issues.append(own_releases.issue(reaching))\n"
        self.assertEqual(source.count(appended), 1)
        self.assertEqual(new(name, source), set())
        self.assertEqual(new(name, source.replace(appended, appended + "        issues.append({'code': "
                                                  "'authored_file_copies_own_release', 'paths': []})\n")),
                         {"authored_file_copies_own_release"})
        # 3. An issue that another module makes and the comparison only puts on its report: every module it
        # takes one from is a module this table reads, the two judges whole.
        tree = ast.parse(source)
        modules = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                for alias in node.names:
                    modules[alias.asname or alias.name] = (node.module + "." if node.module else "") + alias.name
        taken, local = set(), 0
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("append", "extend")
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "issues"):
                given = node.args[0]
                if isinstance(given, ast.Call) and isinstance(given.func, ast.Attribute) and isinstance(given.func.value, ast.Name):
                    self.assertIn(given.func.value.id, modules, ast.unparse(given)[:80])
                    taken.add(modules[given.func.value.id].replace(".", "/") + ".py")
                else:
                    # Written here: a mapping (read under its key), a call of a function of this file, or
                    # issues that were made before (a baseline's, the scope evidence's) and are passed on.
                    self.assertIsInstance(given, (ast.Dict, ast.Call, ast.Name, ast.GeneratorExp), ast.unparse(given)[:80])
                    local += 1
        self.assertEqual(taken, {"verification.py", "own_releases.py", "own_release_watch.py"})
        for name in taken:
            self.assertIn(name, READ, "issues of " + name + " reach a comparison's report, and the lock does not read it")
        self.assertEqual((READ["own_releases.py"], READ["own_release_watch.py"]), ([("all",)], [("all",)]))
        self.assertGreater(local, 3)

    def test_the_places_named_for_each_module_are_there(self):
        for name, places in READ.items():
            self.assertEqual([item for item in read(_tree(name), places)[1] if item.startswith("no ")], [], name)


if __name__ == "__main__":
    unittest.main()
