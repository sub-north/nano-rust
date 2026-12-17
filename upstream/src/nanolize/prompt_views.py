# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each agent reads, as nanolize words it.

Every text below is made by the code that makes it for a job, over fixed sample data: an author's
prompt is ``rewrite.author_prompt``, a judge's is ``effort._judge_prompt``, and so on. So a view is
what the role receives, not a second description of it, and ``digests`` changes exactly when
something an agent reads changes. ``nanolize prompts show`` prints the views, docs/prompts.md
holds the ones a reader starts from, and tests/prompt_views.json pins the digest of every one
(scripts/sync_prompt_docs.py writes both files).

A view is ``{"key", "role", "title", "where", "text", "main"}``. ``main`` views are the ones a
reader starts from; the others are the same text under another setting (an author's prompt has
fourteen for Python source and one for Node source), or long and rarely read. The sample data
stands where a job's data would: the views name no real repository, path or task.
"""

from __future__ import annotations

import hashlib
import inspect
import json

from .prompts import ROLES

ROLE_TITLES = {
    "author": "Author: writes and repairs the implementation in the authoring workspace",
    "controller": "Controller: decides every step of a controller job",
    "examiner": "Examiner: designs the tasks of a task-effort study (nanolize task-effort-measure)",
    "solver": "Solver: completes one task as an independent repository user",
    "judge": "Judge: grades one solver's submission",
    "test_designer": "Test designer: writes tests for leaves without a valid one",
    "test_reviewer": "Test reviewer: reviews the designed tests",
    "review_chat": "Review chat: answers on a live review page and may change the selection",
    "host": "Host agent: the Codex or Claude Code session that uses nanolize through MCP",
}
WORKSPACE = "/path/to/job/authoring"
PYTHON = "/path/to/nanolize/python"  # the job's interpreter, with which an author counts its tokens
CONTRACT = WORKSPACE + "/.nanolize-rewrite/contract.json"
FEEDBACK = WORKSPACE + "/.nanolize-rewrite/feedback.json"
PAYLOAD = {"sample": "this call's data, as one line of JSON"}
PLAN = {
    "selection": {"kept": ["capability-a"], "removed": ["capability-b"]},
    "capabilities": [
        {"id": "capability-a", "label": "Capability A", "description": "What capability A does.", "features": [],
         "depends_on": [], "files": ["src/a.py"]},
        {"id": "capability-b", "label": "Capability B", "files": ["src/b.py"]},
    ],
    "manifest": {"checks": [{"name": "tests of a", "capabilities": ["capability-a"]}],
                 "capabilities": [{"id": "capability-a"}]},
    "size_measurement": {"inventory": {"src/a.py": {"tokens": 10}}},
}
TASK = {"type": "modify", "prompt": "The task as its examiner wrote it.", "rubric": "What a correct result shows.",
        "fixtures": [{"path": "input.json"}], "checks": [{"path": "accept.py"}]}
# What a job's seal keeps from every author: the sample's protected paths and the test modules a check runs by name.
SEALED = {"protected_files": ["LICENSE", "tests/test_a.py"], "frozen_test_modules": []}
# The original_overlap setting a job runs under unless its owner says otherwise (no drafts are sent back), the
# setting of an owner who has drafts over the limits sent back, and a measurement of drafts
# (code_quality.original_overlap).
OVERLAP = {"original_overlap": {"mode": "on", "max_percent": 40, "max_function_percent": 60, "function_lines": 8,
                                "max_rewrites": 0, "exempt": []}}
OVERLAP_SENT_BACK = {"original_overlap": {**OVERLAP["original_overlap"], "max_rewrites": 1}}
OVERLAP_FOUND = {"units": {"path/of/a/file.py": {"<module>": [12, 3], "load": [40, 31], "Reader.read": [9, 2]},
                           "path/of/another/file.py": {"<module>": [6, 0], "save": [24, 5]}},
                 "python": {"path/of/a/file.py": [900, 110], "path/of/another/file.py": [400, 20]}, "exempt_files": 0}


def _json(value):
    return json.dumps(value, indent=2, ensure_ascii=False)


# Where a role that nanolize launches through a runner reads the notice about other processes.
_OTHER_PROCESSES = ("the last line of the runner's standard input, after the isolation notice, on every call of a job "
                    "of a local pair (two jobs on one machine, where a session may see the other job's processes)")


def _view(role, key, title, where, text, main=True):
    return {"key": role + "/" + key, "role": role, "title": title, "where": where, "text": text, "main": main}


def _budget():
    """What a sample plan says of its size: an original of 1,000 tokens and a target of half of them."""
    from .code_size import TOKENIZER
    return {"baseline": {"total_tokens": 1000},
            "source_budget": {"metric": "tokens", "baseline_tokens": 1000, "target_tokens": 500, "target_percent": 50,
                              "tokenizer": TOKENIZER, "estimate_only": True}}


def _repair_feedback(runner):
    """feedback.json of a repair after one check of a small JavaScript project failed, as rewrite.safe_feedback
    builds it from the report of ``runner`` ("jest": Jest's own report; "vitest": vitest's JUnit report), read
    by the job's own reader (leaf_test_validity.parse_junit) in the tree the check ran in. The check's failing
    cases are one of each kind a repair is told about: a matcher that compared two values, an error that a
    file of the author's own raised, a test file that does not load because the project's transform refused
    a file of the author's, and one that does not load because a carried file asks for a module the
    candidate does not hold.

    The report is written here as Jest 30.5.2 and vitest 4.1.5 wrote theirs for this tree (their own words and
    frames, the tree's place as ``{root}``, the frames below a dependency directory shortened to one, vitest's
    colours left out), so the feedback is what a job's repair read of such a run. The tree is written to a
    temporary directory, which the feedback never names."""
    import tempfile
    from pathlib import Path

    from . import rewrite
    from .leaf_test_validity import parse_junit
    raises = "  if (value < 0) {\n    throw new RangeError('width must not be negative: ' + value);\n  }\n  return value;\n}\n"
    if runner == "jest":
        suffix = ".js"
        files = {"src/format.js": "function width(value) {\n" + raises + "module.exports = { width };\n",
                 "src/parse.js": "const { width } = require('./format');\n\nfunction parse<Options>(text) {\n"
                                 "  return width(text.length);\n}\nmodule.exports = { parse };\n",
                 "src/helper.js": "const codes = require('../error-codes/codes.json');\nmodule.exports = { codes };\n"}
    else:
        suffix = ".ts"
        files = {"src/format.ts": "export function width(value: number): number {\n" + raises,
                 "src/parse.ts": "import { width } from './format';\n\nexport function parse(text: string {\n"
                                 "  return width(text.length);\n}\n",
                 "src/helper.ts": "import codes from '../error-codes/codes.json';\nexport { codes };\n"}
    tests = ["test/" + name + ".test" + suffix for name in ("codes", "format", "parse")]
    files.update(dict.fromkeys(tests, "// a test of the project\n"))
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary).resolve() / "tree"
        for name, body in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(body, encoding="utf-8")
        report = root.parent / "report"
        if runner == "jest":
            argv = ["node", "node_modules/jest/bin/jest.js", "--json", "--outputFile={junit_path}"]
            circus = "\n    at Promise.finally.completed ({root}/node_modules/jest-circus/build/jestAdapterInit.js:1557:28)"
            failed = ['Error: expect(received).toBe(expected) // Object.is equality\n\nExpected: "  12"\nReceived: "12"\n'
                      "    at Object.toBe ({root}/test/format.test.js:3:52)" + circus,
                      "RangeError: width must not be negative: -1\n    at width ({root}/src/format.js:3:11)\n"
                      "    at Object.width ({root}/test/format.test.js:4:40)" + circus]
            written = json.dumps({"testResults": [
                {"name": "{root}/test/codes.test.js", "status": "failed", "assertionResults": [],
                 "message": "  ● Test suite failed to run\n\n    Cannot find module '../error-codes/codes.json' from "
                            "'src/helper.js'\n\n    Require stack:\n      src/helper.js\n      test/codes.test.js\n\n"
                            "    > 1 | const codes = require('../error-codes/codes.json');\n        |               ^\n"
                            "      2 | module.exports = { codes };\n      3 |\n\n"
                            "      at Resolver._throwModNotFoundError (node_modules/jest-resolve/build/index.js:1031:11)\n"
                            "      at Object.require (src/helper.js:1:15)\n      at Object.require (test/codes.test.js:1:19)\n"},
                {"name": "{root}/test/format.test.js", "status": "failed", "assertionResults": [
                    {"ancestorTitles": ["format"], "title": title, "status": "failed", "failureMessages": [message]}
                    for title, message in zip(("pads a number", "takes a width"), failed)]},
                {"name": "{root}/test/parse.test.js", "status": "failed", "assertionResults": [],
                 "message": "  ● Test suite failed to run\n\n"
                            '    SyntaxError: {root}/src/parse.js: Unexpected token, expected "(" (3:14)\n\n'
                            "      1 | const { width } = require('./format');\n      2 |\n"
                            "    > 3 | function parse<Options>(text) {\n        |               ^\n"
                            "      4 |   return width(text.length);\n      5 | }\n      6 | module.exports = { parse };\n\n"
                            "    > 1 | const { parse } = require('../src/parse');\n        |                   ^\n"
                            "      2 | test('parses', () => { expect(parse('ab')).toBe(2); });\n      3 |\n\n"
                            "      at constructor (node_modules/@babel/parser/src/parse-error.ts:95:45)\n"
                            "      at Parser.toParseError [as raise] (node_modules/@babel/parser/src/tokenizer/index.ts:1504:19)\n"},
            ]}).replace("{root}", str(root))
        else:
            argv = ["node", "node_modules/vitest/vitest.mjs", "run", "--reporter=junit", "--outputFile={junit_path}"]

            def case(file, name, kind, message, body):
                escaped = [value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
                           .replace("'", "&apos;") for value in (message, body)]
                return ('    <testsuite name="%s" tests="1" failures="1" errors="0" skipped="0">\n'
                        '        <testcase classname="%s" name="%s">\n            <failure message="%s" type="%s">\n%s\n'
                        "            </failure>\n        </testcase>\n    </testsuite>\n" % (file, file, name, escaped[0], kind, escaped[1]))
            compared = "expected '12' to be '  12' // Object.is equality"
            refused = ("Transform failed with 1 error:\n\n[PARSE_ERROR] Error: Expected `,` or `)` but found `{`\n"
                       "   ╭─[ src/parse.ts:3:36 ]\n   │\n 3 │ export function parse(text: string {\n"
                       "   │                      ┬             ┬  \n   │                      ╰──────────────── Opened here\n"
                       "   │                                    │  \n   │                                    ╰── `,` or `)` expected\n───╯\n")
            absent = "Cannot find module '../error-codes/codes.json' imported from " + str(root) + "/src/helper.ts"
            written = '<?xml version="1.0" encoding="UTF-8" ?>\n<testsuites name="vitest tests" tests="4" failures="4" errors="0">\n' + "".join((
                case("test/codes.test.ts", "test/codes.test.ts", "Error", absent,
                     "Error: " + absent + "\n ❯ src/helper.ts:1:1\n ❯ test/codes.test.ts:1:1\n\n"
                     "⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯⎯\nSerialized Error: { code: 'ERR_MODULE_NOT_FOUND' }"),
                case("test/format.test.ts", "format &gt; pads a number", "AssertionError", compared,
                     "AssertionError: " + compared + '\n\nExpected: "  12"\nReceived: "12"\n\n ❯ test/format.test.ts:3:52'),
                case("test/format.test.ts", "format &gt; takes a width", "RangeError", "width must not be negative: -1",
                     "RangeError: width must not be negative: -1\n ❯ width src/format.ts:3:11\n ❯ test/format.test.ts:4:40"),
                case("test/parse.test.ts", "test/parse.test.ts", "Error", refused,
                     "Error: " + refused + "\n  Plugin: vite:oxc\n  File: " + str(root) + "/src/parse.ts\n"
                     " ❯ transformWithOxc node_modules/vite/dist/node/chunks/node.js:3340:19"))) + "</testsuites>\n"
        report.write_text(written, encoding="utf-8")
        current = parse_junit(report, root=root, runner=runner)
    plan = {"selection": {"kept": ["format"], "carry_left_out": []},
            "capabilities": [{"id": "format", "files": ["src/format" + suffix, "src/parse" + suffix]}],
            "manifest": {"carry": ["src/helper" + suffix], "checks": [
                {"name": "unit tests", "capabilities": ["format"], "argv": argv, "inputs": tests}]},
            **_budget()}
    before = {"status": "passed", "exit_code": 0, "case_status": dict.fromkeys(current.get("case_status") or (), "passed")}
    compared = {"checks": [{"name": "unit tests", "scope": "retained", "status": "regressed", "baseline": before,
                            "current": {"status": "failed", "exit_code": 1, **current}}],
                "issues": [], "budget_status": "unmet", "actual_size": {"total_tokens": 620, "complete": True}}
    return rewrite.safe_feedback(plan, compared, 0, False, {}, errors=True, assertions=True)


def _defect_feedback(issue, checks=("lint", "unit")):
    """feedback.json of a repair whose comparison found one defect of the candidate itself (``issue``, as the
    comparison's own builder makes it) in a job whose manifest has ``checks``, all of which passed: as
    rewrite.safe_feedback builds it, with the notes that say what a defect's fields are."""
    from . import rewrite
    plan = {"selection": {"kept": ["capability-a"], "removed": []},
            "capabilities": [{"id": "capability-a", "label": "Capability A", "files": ["src/a.py"]}],
            "manifest": {"checks": [{"name": name, "capabilities": ["capability-a"]} for name in checks],
                         "capabilities": [{"id": "capability-a"}]},
            **_budget()}
    passed = {"status": "passed", "exit_code": 0}
    report = {"checks": [{"name": name, "scope": "retained", "status": "passed", "baseline": passed, "current": passed}
                         for name in checks], "issues": [issue]}
    return rewrite.safe_feedback(plan, report, 0, True, {})


def _author():
    from . import (author_selfcheck, execution, knowledge, original_overlap, prompts, rewrite, rewrite_stages, scopes,
                   standalone_repair)
    from .rewrite_policy import rewrite_policy

    for controller in (True, False):
        for feedback in (True, False):
            for scoped in (False, True):
                text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK if feedback else None,
                                             controller=controller, scoped=scoped, python=PYTHON)
                yield _view(
                    "author", "prompt[" + ", ".join([
                        "controller job" if controller else "fixed job", "feedback" if feedback else "first call",
                        *(["one scope"] if scoped else [])]) + "]",
                    "The author's prompt", "the runner's standard input, on every author call", text,
                    main=controller and feedback and not scoped)
    # Not among the author's prompts above, which are the ones an author of Python reads and are counted: the
    # same prompt with its three ecosystem slots filled with Node's words (rewrite.author_prompt).
    yield _view("author", "prompt for Node source[controller job, feedback]",
                "The author's prompt where the selected capabilities are Node source",
                "the runner's standard input, on every author call of a job whose selected capabilities own source "
                "of the Node ecosystem alone",
                rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, python=PYTHON,
                                      ecosystem="node"), main=False)
    text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, graph=True, python=PYTHON)
    wording, policy = rewrite.contract_wording(True), rewrite_policy(graph=True)
    yield _view("author", "prompt[controller job, feedback, graph-contract manifest]",
                "The author's prompt for a graph-contract manifest",
                "the runner's standard input, on every author call of a job whose manifest declares an external "
                "contract", text, main=False)
    text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True,
                                 overlap=original_overlap.prompt_note(OVERLAP, None), python=PYTHON)
    yield _view("author", "prompt[controller job, feedback, original_overlap]",
                "The author's prompt in a job that compares what authors write with the original",
                "the runner's standard input, on every author call of a job that tells its authors (original_overlap "
                "on, which a job runs under unless its owner says otherwise; or auto after drafts repeated the "
                "original beyond the limit): the prompt, then one line more", text, main=False)
    text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True,
                                 overlap=original_overlap.prompt_note(OVERLAP_SENT_BACK, None), python=PYTHON)
    yield _view("author", "prompt[controller job, feedback, original_overlap, drafts sent back]",
                "The author's prompt in a job whose owner has drafts that repeat the original sent back",
                "the runner's standard input, on every author call of such a job (original_overlap with max_rewrites "
                "1 or more): the prompt, then one line more, which says what its job does with files over a limit",
                text, main=False)
    yield _view("author", "prompt: original_overlap", "What the prompt adds in a job that compares what authors write "
                "with the original",
                "the last line of the runner's standard input on every author call of a job that tells its authors "
                "(original_overlap on, or auto after drafts repeated the original beyond the limit), by what the job "
                "does with files over a limit",
                _json({"a job that sends no drafts back (max_rewrites 0, which a job runs under unless its owner "
                       "says otherwise)": original_overlap.prompt_note(OVERLAP, None),
                       "a job whose owner has drafts over the limits sent back (max_rewrites 1 or more)":
                           original_overlap.prompt_note(OVERLAP_SENT_BACK, None)}))
    text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, python=PYTHON,
                                 performance=True)
    yield _view("author", "prompt[controller job, feedback, performance]",
                "The author's prompt in a job that holds the rewrite to the original's performance",
                "the runner's standard input, on every author call of a job whose contract holds a designed "
                "benchmark that is a criterion: the prompt, then one line more", text, main=False)
    text = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, python=PYTHON,
                                 performance=prompts.render(
                                     "author.prompt.performance.commands",
                                     numbers="tokens_per_second (higher is better), peak_memory (lower is better)"))
    yield _view("author", "prompt[controller job, feedback, performance of the project's own command]",
                "The author's prompt in a job whose performance criteria are numbers of the project's own benchmark command",
                "the runner's standard input, on every author call of a job whose contract holds such a criterion: the "
                "prompt, then one line more that names the numbers", text, main=False)
    # A job that builds something of the files its authors hand in says so before they write, in a line for each
    # of the two things it may build: the lines as the job makes them (job_tools.authoring.build_lines, which the
    # caller of an author asks through build_note). Here a job with both, in the first call of its author.
    from .job_tools import authoring
    yield _view("author", "prompt[controller job, first call, a job that builds]",
                "The author's prompt in a job that builds what its authors hand in",
                "the runner's standard input, on every author call of a controller job whose own preparation recipes "
                "build its trees and that builds programs from the source its authors hand in (its plan has a "
                "selected leaf of a compiled language with designed files, or it measures a benchmark command "
                "that has a build): the prompt, then one line for each of the two; a job with one of them, of "
                "either kind, reads that line alone",
                rewrite.author_prompt(WORKSPACE, CONTRACT, controller=True, python=PYTHON,
                                      build=authoring.build_lines(recipes=True, compiled=True)), main=False)
    plain = rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, python=PYTHON)
    yield _view("author", "prompt: other processes", "What the prompt adds in a job of a local pair",
                "the last line of the runner's standard input on every author call of a job of a local pair (two "
                "jobs on one machine, where a session may see the other job's processes)",
                rewrite.author_prompt(WORKSPACE, CONTRACT, feedback_path=FEEDBACK, controller=True, python=PYTHON,
                                      beside=True)[len(plain):], main=False)
    yield _view("author", "contract.json[graph-contract manifest]", "The contract's wording for a graph-contract manifest",
                ".nanolize-rewrite/contract.json: as the contract's wording, with external_contract.note; each "
                "capability also has its surface and, when external, its interface entries", _json(wording), main=False)
    yield _view("author", "rewrite_policy[graph-contract manifest]", "The rewrite policy for a graph-contract manifest",
                "rewrite_policy in .nanolize-rewrite/contract.json and feedback.json, and in the knowledge index",
                _json(policy), main=False)
    yield _view("author", "contract.json[an install that holds releases of the project's own packages]",
                "What the contract adds where the install holds releases of the project's own packages",
                ".nanolize-rewrite/contract.json, own_releases: only in a job whose manifest lends an install "
                "(dependency_directories) that holds a package of the project's own name in another version; "
                "releases names them, and more counts those beyond the first " + str(rewrite.MAX_NAMED_RELEASES),
                _json({"note": prompts.text("author.contract.own_releases"), "rule": rewrite.own_releases_rule(),
                       "releases": ["node_modules/core-1 (core 1.0.0)"]}), main=False)
    wording, policy = rewrite.contract_wording(), rewrite_policy()
    yield _view("author", "contract.json", "The contract's wording",
                ".nanolize-rewrite/contract.json: goal (for a selection that removes capabilities), "
                "knowledge.instructions, carried_files.note (for a manifest that carries files), instructions "
                "and limitations", _json(wording))
    yield _view("author", "contract.json[checks that Jest or vitest runs]",
                "The contract's limitations in a job with a check whose command asks for Jest's or vitest's own report",
                ".nanolize-rewrite/contract.json limitations, in place of the ones above, where a check of the plan asks "
                "for Jest's or vitest's own report: the first one also says what a repair is told of such a check",
                _json(rewrite.limitations(True)), main=False)
    # A plan whose checks hold a designed file of a compiled language: a comparison then reads the candidate's
    # files of such languages, and the files they are built by, for what they name of the verifier's own
    # machinery, and the instructions say what that is in a paragraph of its own.
    yield _view("author", "contract.json[checks that hold a designed file of a compiled language]",
                "The contract's instructions in a job with a check that holds a designed file of a compiled language",
                ".nanolize-rewrite/contract.json instructions, in place of the ones above, where a check of the plan "
                "holds a designed file of a compiled language: one paragraph more, after the paragraphs of every "
                "contract and before the policy's requirements",
                _json(rewrite.contract_wording(compiled=True)["instructions"]), main=False)
    yield _view("author", "rewrite_policy", "The rewrite policy",
                "rewrite_policy in .nanolize-rewrite/contract.json and feedback.json, and in the knowledge index",
                _json(policy), main=False)
    overview = knowledge._overview({"overview": "The manifest's goal.", "capabilities": PLAN["capabilities"][:1],
                                    "package_sha256": "0" * 64, "blocking_issues": []})
    yield _view("author", "knowledge/overview.md", "The knowledge package's overview",
                ".nanolize-rewrite/knowledge/overview.md", overview)
    from . import source_reference
    yield _view("author", "reference.json", "The original files a call is lent, as their index names them",
                ".nanolize-rewrite/reference.json, beside the read-only files under .nanolize-rewrite/reference/, for "
                "the length of every author call; here a call for capability-a, whose file holds one object with a "
                "docstring that a frozen check runs as a doctest, and a class docstring and a string constant that "
                "the file's own code reads when it runs",
                _json({"schema_version": 1, **source_reference.describe(PLAN, ["capability-a"], sealed=SEALED),
                       "docstring_examples": [{"file": "src/a.py", "objects": ["format_number"]}],
                       "docstrings_read_at_run_time": [{"file": "src/a.py", "objects": ["Formatter"],
                                                        "constants": ["EXTRA_HELP"], "read_in": ["src/a.py"]}]}))
    # A job whose manifest was bound to a structure index: what the index adds, in a view of its own. The index
    # of any other job is the one above and holds neither key.
    yield _view("author", "reference.json[manifest bound to a structure index]",
                "What the index of the lent files adds in a job whose manifest is bound to a structure index",
                ".nanolize-rewrite/reference.json, beside the fields above, in a job whose manifest was bound to a "
                "structure index: not_lent when the lent code of the call's own capabilities refers to original files "
                "the call is not lent, relied_on when other kept capabilities use names of that code; here a call for "
                "capability-a, whose file imports a file of the capability the selection leaves out and defines one "
                "function that another kept capability calls",
                _json(source_reference.structure(
                    [{"file": "src/b.py", "kept": False, "references": 2, "referenced_in": [
                        {"file": "src/a.py", "line": 3, "kind": "imports", "name": "from .b import render"},
                        {"file": "src/a.py", "line": 41, "kind": "calls", "name": "render"}]}], 0,
                    [{"file": "src/a.py", "names": [{"name": "format_number", "used_by": ["capability-c"]}]}], 0)),
                main=False)
    # One check of capability-a with two tests; on the candidate one of them fails in its assertion,
    # as the case reports of both sides show.
    plan = {**PLAN, **_budget()}
    cases = {"tests.test_a::test_format": "passed", "tests.test_a::test_width": "passed"}
    report = {"checks": [{"name": "tests of a", "status": "regressed",
                          "baseline": {"status": "passed", "exit_code": 0, "case_status": cases},
                          "current": {"status": "failed", "exit_code": 1, "cases": {"failed": 1},
                                      "case_status": {**cases, "tests.test_a::test_format": "failed"},
                                      "case_errors": {"tests.test_a::test_format": {"type": "AssertionError",
                                                                                    "origin": "verifier"}},
                                      "case_assertions": {"tests.test_a::test_format": [
                                          "assert '1e+06' == '1e+6'", "- 1e+6", "+ 1e+06"]}}}],
              "issues": [], "budget_status": "unmet", "actual_size": {"total_tokens": 620, "complete": True}}
    feedback = rewrite.safe_feedback(plan, report, 0, False, {}, errors=True, assertions=True)
    yield _view("author", "feedback.json", "Feedback after a failed check",
                ".nanolize-rewrite/feedback.json of a repair call; here one check of capability-a failed in an "
                "assertion of one of its tests",
                _json({**feedback, "rewrite_policy": "(the rewrite policy, as in the contract)"}))
    state = rewrite_stages.initial_state()
    # Candidate defects as a comparison's issues give them and repair_policy tells them: the issue's own builders
    # and the function a feedback is made with, over a manifest of two checks.
    from . import own_release_watch, own_releases, repair_policy, verification

    def defects(issues):
        left = [repair_policy.MAX_DEFECTS_TOLD]
        return [repair_policy._defect(issue, {"lint": "check-1", "unit": "check-2"}, left, lambda name: False,
                                      frozenset({"src/index.js"})) for issue in issues]
    release = "node_modules/core-1 (core 1.0.0)"
    PYTHON_DEFECTS = defects([
        verification.shadowing_issue(["json.py"]),
        verification.machinery_issue({"src/a.py": ["imports_test_runner", "names_test_report"]}),
        verification.added_files_issue(["src/generated.py"])])
    RELEASE_DEFECTS = defects([
        own_releases.issue({"src/index.js": ["imports core-1, which is the release core 1.0.0 at node_modules/core-1 "
                                             "(line 1)"]}),
        own_release_watch.issue({
            "unit": {"reads": {release: "node_modules/core-1/index.js"}, "readers": {release: ["src/index.js"]},
                     "through": {release: [["helper", "tests/setup.js"]]}, "hidden": [release],
                     "started": [["cp", "src/index.js", "", 1]]},
            "lint": {"unknown": "no_record"}})])
    UNTRUSTED_DEFECTS = defects(verification.unverified_comparison_issues(
        [{"name": "unit", "reason": "check_report_not_trusted"}]))
    yield _view("author", "feedback.json[other fields]", "What else feedback can tell the author",
                ".nanolize-rewrite/feedback.json and scope.json, by field; each is there when its condition holds", _json({
                    "stage feedback: instruction": {
                        action: rewrite_stages.feedback(state, action)["instruction"]
                        for action in ("behavior_repair", "task_optimization")},
                    "scope.json: rule": {"a scope": scopes.rule(),
                                         "one part of a large group": scopes.rule({"part": 2, "parts": 3}),
                                         "one part of a large group, graph-contract manifest":
                                             scopes.rule({"part": 2, "parts": 3}, True),
                                         "one part of a large group without a contract entry of its own":
                                             scopes.rule({"part": 2, "parts": 3}, True, internal=True)},
                    # What such a part's brief adds where its workspace already holds files at the paths of its part.
                    "scope_brief: present.note (a part some of whose files an earlier call wrote)":
                        prompts.text("author.scope.part_rule.present"),
                    "scope_brief: whole.note (a part whose scope also holds capabilities that are not divided)":
                        prompts.text("author.scope.part_rule.whole"),
                    # What the index of the lent files says of such a part beside the files that are its own.
                    "reference.json: part.note (a call for one part of a large group)":
                        prompts.text("author.source_reference.part"),
                    # What that index says to a first draft of a job in parallel mode that other scopes are written beside.
                    "reference.json: unseen.note (files of this scope and of scopes written beside it that import each other)":
                        prompts.text("author.source_reference.unseen"),
                    "scope_brief: concurrent (an implementation workspace's call for a scope)":
                        scopes.brief(PLAN, ["capability-a"], "scope-1", concurrent=True)["concurrent"],
                    # What a first draft's brief adds in a job in parallel mode whose group writes other scopes too.
                    "scope_brief: written_beside (a first draft of a job in parallel mode, other scopes written beside it)":
                        scopes.brief(PLAN, ["capability-a"], "scope-1", concurrent=True, beside=["scope-2"])["written_beside"],
                    # A call that writes the first draft of one scope; here a scope with 400 of the selection's
                    # 1,000 original source tokens, in a job whose target leaves 600 tokens for the workspace.
                    "scope_brief: size (an implement call for a scope, and scope.json)":
                        scopes.brief(PLAN, ["capability-a"], "scope-1", size={
                            "share_tokens": 240, "scope_original_tokens": 400, "selected_original_tokens": 1000,
                            "target_tokens": 600, "workspace_tokens_at_start": 150})["size"],
                    # The same scope where the selection leaves capabilities out and the target, a percentage of the
                    # whole original, leaves 1,380 tokens for the workspace: its part would be 552, more than its original.
                    "scope_brief: size (a share that is not below the scope's original is not told)":
                        scopes.brief(PLAN, ["capability-a"], "scope-1", size={
                            "scope_original_tokens": 400, "selected_original_tokens": 1000, "target_tokens": 1380})["size"],
                    # And where the verifier's own files count 700 tokens against a target of 640 for the whole candidate.
                    "scope_brief: size (the verifier's files count as much as the whole target)":
                        scopes.brief(PLAN, ["capability-a"], "scope-1", size={
                            "scope_original_tokens": 400, "selected_original_tokens": 1000,
                            "candidate_target_tokens": 640, "verifier_tokens": 700})["size"],
                    "rejected_output (authoring repository)": execution._repository_rejection("added Git commits"),
                    "rejected_output (generated files)": str(rewrite._rejection(
                        {category: ["path/of/a/file"] for category in rewrite.REJECTIONS}, {})),
                    "metadata_instruction (standalone repair)": standalone_repair._metadata_instruction(),
                    "original_overlap (the owner has the drafts compared with the original)":
                        original_overlap.feedback(OVERLAP, None, OVERLAP_FOUND),
                    "original_overlap: note (the owner also has drafts over the limits sent back)":
                        original_overlap.feedback(OVERLAP_SENT_BACK, None, OVERLAP_FOUND)["note"],
                    "rejected_output (drafts that repeat the original beyond the owner's limit)":
                        original_overlap.rejection(OVERLAP_SENT_BACK, OVERLAP_FOUND),
                    # A candidate defect as a feedback holds it, and what the limitations add: the defect's detail is
                    # the issue's own sentences, and the notes say what the fields are. With them, the note for a
                    # repair that is blocked because the checks changed their own inputs.
                    "candidate_defects (a Python job)": PYTHON_DEFECTS,
                    "limitations (candidate_defects, and repair_blocked with checks_modified_inputs)":
                        rewrite.defect_notes(PYTHON_DEFECTS, ["checks_modified_inputs"]),
                    # The same for the two defects of a candidate that reaches a release of the project's own
                    # packages, which only a job whose install lends such a release can be given: what the reading
                    # of the authored files found, what the checks' own runs recorded, with every field, and the
                    # rule itself, which ends the list.
                    "candidate_defects (a job whose install holds releases of the project's own packages)": RELEASE_DEFECTS,
                    "limitations (candidate_defects of a job whose install holds releases of the project's own packages)":
                        rewrite.defect_notes(RELEASE_DEFECTS, [], ruled=True),
                    # The same in a job whose contract does not hold the rule (one sealed before contracts stated
                    # it): the list ends with the rule itself, as contract.json own_releases.rule states it.
                    "limitations (the same, where the job's contract does not hold the rule)":
                        rewrite.defect_notes(RELEASE_DEFECTS, [])[-2:],
                    # Of a report that is not trusted an author is told which checks, and no word on how it is found.
                    "candidate_defects (a report that is not trusted)": UNTRUSTED_DEFECTS,
                    "limitations (a report that is not trusted)": rewrite.defect_notes(UNTRUSTED_DEFECTS, []),
                    "limitations (an error's origin, where the selected capabilities are Node source)":
                        prompts.text("author.feedback.field.origin.node"),
                }))
    # What the reading of authored files says of a file (own_releases.reach), finding by finding: the texts of a
    # candidate defect's reaches, which only a job whose install holds releases of the project's own packages has.
    from . import own_releases
    release, kind = "core 1.0.0 at node_modules/core-1", own_releases.MEANING["computed_require"]
    yield _view("author", "feedback.json[what was found in a file that reaches a lent release]",
                "What a finding of the reading of authored files says",
                ".nanolize-rewrite/feedback.json, candidate_defects[].reaches of the code "
                "authored_file_names_own_release: for each file what was found in it (own_releases.reach), in a job "
                "whose install holds releases of the project's own packages; the issue's detail in a verification "
                "report says the same words",
                _json({
                    "a specifier that lands in a release":
                        prompts.render("shared.own_release.found.lands", specifier="core-1", release=release) + " (line 1)",
                    "a string that holds the name a release stands under":
                        prompts.render("shared.own_release.found.names", name="core-1", release=release) + " (line 2)",
                    "a string that holds a release's path":
                        prompts.render("shared.own_release.found.path", path="node_modules/core-1", release=release) + " (line 3)",
                    "a string that holds a pattern of a shell":
                        prompts.render("shared.own_release.found.pattern", pattern="the pattern node_modules/core-*", release=release)
                        + " (line 4)",
                    "a relative path that names no file of the candidate":
                        prompts.render("shared.own_release.found.absent", specifier="./made.js") + " (line 5)",
                    "a kind of load the file holds more of than the original's":
                        prompts.render("shared.own_release.found.more_of_a_kind", kind=kind, here=1, lines="line 6",
                                       original=0, now=1, then=0,
                                       written="line 6 `module.exports = require(name);`"),
                    "a file beyond the number that is read":
                        prompts.render("shared.own_release.unread.too_many", files=own_releases.MAX_AUTHORED_FILES),
                    "a file that is no text":
                        prompts.render("shared.own_release.unread.no_text", bytes=own_releases.MAX_AUTHORED_BYTES),
                    "a script that does not read to its end": prompts.text("shared.own_release.unread.not_to_its_end"),
                    "a script in which a slash or a < reads two ways":
                        prompts.render("shared.own_release.unread.two_ways", line=7),
                    "a file whose original cannot be had":
                        prompts.render("shared.own_release.not_compared", found=kind + " (line 6)"),
                    # What ends a file's findings: what the original's file held, which may be kept as it is there.
                    "the last finding of a file the original does not have": prompts.text("shared.own_release.held.no_file"),
                    "the last finding of a file whose original held no such construct":
                        prompts.text("shared.own_release.held.none"),
                    "the last finding of a file whose original the author is lent":
                        prompts.render("shared.own_release.held.written",
                                       held=kind + ": line 2 `module.exports = require(name);`"),
                    "the last finding of a file whose original the author is not lent":
                        prompts.render("shared.own_release.held.counted", held=kind + ": 1"),
                }), main=False)
    # First drafts of scopes of more than one dependency layer written at the same time (a split a controller cut
    # across layers, a batch of its own workspaces): what each such author's scope brief adds. A view of its own:
    # the brief of a call for one scope, for scopes of one layer, or of a repair is the one above and does not hold it.
    yield _view("author", "feedback.json[scopes of several layers at once]",
                "What an author is told when scopes of more than one layer are written at the same time",
                ".nanolize-rewrite/feedback.json, scope_brief.concurrent_layers: beside scope_brief.concurrent, in an "
                "implementation workspace's call that writes the first draft of a scope when the calls made at the same "
                "time name scopes of more than one dependency layer",
                _json({"scope_brief: concurrent_layers": scopes.brief(
                    PLAN, ["capability-a"], "scope-1", concurrent=True, across=True)["concurrent_layers"]}))
    # A job that holds its candidates to the original's performance: what a performance repair is told
    # of a comparison in which one timed benchmark ran slower, one count exceeded its bound and one
    # workload raised, and what the stage and the original files' use then say.
    measured = {"status": "failed", "benchmarks": [
        {"id": "perf-1", "kind": "time", "capability": "capability-a", "criterion": True, "status": "slower",
         "measures": "Parsing a 20,000-line comma-separated text into rows.", "slower_percent": 43.0,
         "allowed_percent": 20},
        {"id": "perf-2", "kind": "count", "capability": "capability-a", "criterion": True, "status": "slower",
         "reason": "bound_exceeded", "measures": "Writes to the output stream while 1,000 records are written."},
        {"id": "perf-3", "kind": "time", "capability": "capability-a", "criterion": True, "status": "error",
         "error_type": "RecursionError", "measures": "Reading a file of 5,000 quoted fields."}]}
    from . import performance_evidence
    yield _view("author", "feedback.json[performance]", "What a performance repair is told",
                ".nanolize-rewrite/feedback.json of a job whose owner turned performance acceptance on, when the "
                "candidate keeps the behavior and ran slower than allowed: performance (an optimize call on such a "
                "candidate reads the same of the capabilities it names, with every repair the owner still allows as "
                "repairs_left; any other call, and an optimize call for capabilities of which no benchmark failed, "
                "reads the status and scope alone), the repair's stage feedback (priority and instruction), and what "
                "reference.json says of the original files the repair, or such an optimize call, is lent (use)",
                _json({
                    "performance": performance_evidence.author_feedback(PLAN, measured, 1),
                    "performance (a call that is told no finding)":
                        performance_evidence.author_feedback(PLAN, measured, findings=False),
                    "stage feedback": {key: rewrite_stages.feedback(state, "performance_repair", performance=True)[key]
                                       for key in ("priority", "instruction", "reverted_performance")},
                    "reference.json: use": source_reference.describe(
                        PLAN, ["capability-a"], sealed=SEALED, performance=True)["use"]}), main=False)
    # The same repair where the program of a benchmark did not build against the candidate: a designed benchmark
    # of a compiled language (its row holds what its author may be told of the compiler's places:
    # performance._author_told, over the errors of the compiled check's result), one whose build did not end in
    # its time, and a number of the project's own benchmark command (the comparison's tool puts the places on its
    # row: performance_commands.author_places, over the build's record and the files the candidate's author
    # wrote). The feedback then says what the fields of such a build are, and how a command's number is read.
    from . import performance, performance_commands
    no_program = {"status": "failed", "benchmarks": [
        {"id": "perf-1", "kind": "time", "capability": "capability-a", "criterion": True, "status": "error",
         "error_type": performance._BUILD_ERRORS["failed"],
         "measures": "Parsing a 20,000-line comma-separated text into rows.",
         **performance._author_told({"output_errors": [
             {"type": "CompileError", "origin": "candidate", "where": "src/rows.c:12"},
             {"type": "CompileError", "origin": "verifier"},
             {"type": "LinkError", "origin": "other", "undefined_references": 2}]})},
        {"id": "perf-2", "kind": "time", "capability": "capability-a", "criterion": True, "status": "error",
         "error_type": performance._BUILD_ERRORS["timed_out"], "measures": "Reading a file of 5,000 quoted fields."},
        {"id": "perf-3", "kind": "command", "command": "text-speed", "name": "rows_per_second", "direction": "higher",
         "capabilities": ["capability-a"], "criterion": True, "status": "error", "reason": "build_failed",
         "build_told": performance_commands.author_places(
             {"step": 1, "places": [{"file": "src/rows.c", "line": 12, "word": "error", "sha256": "0" * 64},
                                    {"file": "bench/speed.c", "line": 4, "word": "error", "benchmark": True}]},
             {"src/rows.c": "0" * 64})}]}
    yield _view("author", "feedback.json[performance, a benchmark program that did not build]",
                "What a performance repair is told of a benchmark whose program did not build",
                ".nanolize-rewrite/feedback.json performance of such a job, when the program of a failed benchmark "
                "did not build against the candidate: build is there where a listed finding is of a build that did "
                "not pass, and commands where one is a number of the project's own benchmark command; here a designed "
                "benchmark of a compiled language whose program did not build, one whose build did not end within "
                "its time limit, and a number of the project's own benchmark command whose program did not build",
                _json({"performance": performance_evidence.author_feedback(PLAN, no_program, 1)}), main=False)
    yield _view("author", "verifier-files.json", "Which paths are the verifier's, as the author is told",
                ".nanolize-rewrite/verifier-files.json (written when the contract is sealed; size is there when the "
                "verifier's own files count toward the size of every candidate, here 120 tokens), the line the prompt "
                "adds where that file is, feedback.json ignored_files after an integration left files of the author's "
                "out (the verifier's own paths, and files that other tools act on), and feedback.json "
                "unresolved_configuration_references after one whose candidate lacks files the verifier's settings name",
                _json({"verifier-files.json": rewrite.verifier_notice(rewrite.verifier_paths(
                           ["LICENSE", "tests/test_a.py"], ["LICENSE", "src/a.py", "tests/test_a.py"]), counted=120),
                       "prompt line": prompts.render("author.prompt.verifier_files", control=rewrite.CONTROL),
                       "feedback.json: ignored_files": rewrite.ignored_feedback(
                           {"ignored_generated_files": ["LICENSE"], "ignored_tool_files": [".github/workflows/ci.yml"]}),
                       "feedback.json: unresolved_configuration_references": rewrite.unresolved_feedback(
                           {"unresolved_configuration_references": {"pyproject.toml": ["benchmark/run.py"]}})}))
    yield _view("author", "verifier-files.json of a Node project", "What the list of the verifier's paths adds where "
                "the original declares a Node project", ".nanolize-rewrite/verifier-files.json: node_project, for every "
                "author of a tree that holds a package.json with TypeScript or JavaScript source, whatever source its "
                "own capabilities own; and designed_tests, the directory of the job's designed tests where a design of "
                "vitest files stands among the source",
                _json(rewrite.verifier_notice(rewrite.verifier_paths(
                    ["package.json", "tsconfig.json"], ["package.json", "src/shapes.ts", "tsconfig.json"]),
                    node=True, designed=["src/nanolize_contracts/"])), main=False)
    from . import ts_diagnostics
    yield _view("author", "feedback.json[a build that failed in the TypeScript compiler]",
                "What feedback tells the author of a failed build of a Node project",
                ".nanolize-rewrite/feedback.json installation_obligations[].typescript_errors, in a repair after an "
                "installation step that starts npm or node failed with the compiler's errors in its output; here two "
                "errors in the author's file and one in a test",
                _json(ts_diagnostics.for_author(
                    "src/plainer.ts(177,7): error TS2322: Type 'any[]' is not assignable to type 'Tree<TypeAnnotation>'.\n"
                    "  Target requires 1 element(s) but source may have fewer.\n"
                    "src/plainer.ts(12,9): error TS6133: 'unused' is declared but its value is never read.\n"
                    "src/plainer.test.ts(3,7): error TS2322: Type 'number' is not assignable to type 'string'.\n",
                    frozenset({"src/plainer.ts"}))), main=False)
    # A repair's feedback whole, as it is made from the two JavaScript runners' own reports: what a repair is told
    # of a failed case beyond the type of its error. The fields above show each part by itself; no job's run had
    # shown one of these to anybody when they were first told.
    policy = {"rewrite_policy": "(the rewrite policy, as in the contract)"}
    for runner, name in (("jest", "Jest"), ("vitest", "vitest")):
        yield _view("author", "feedback.json[a repair after a check that %s ran]" % name,
                    "A repair's feedback after a failed check of a JavaScript project whose command asks for %s's own "
                    "report" % name,
                    ".nanolize-rewrite/feedback.json of a repair call; here one check failed with four failing cases, "
                    "one of each kind a repair is told about: a matcher that compared two values (compared), an error "
                    "that a file of the author's own raised (raised), a test file that did not load because the "
                    "project's transform refused a file of the author's (transform_failed), and one that did not load "
                    "because a carried file asks for a module the candidate does not hold (missing_module)",
                    _json({**_repair_feedback(runner), **policy}), main=False)
    # An error that a file of the original raised which the edition carries unchanged: its origin, and the sentence
    # the limitations add for it, in a job of pytest checks (the one above shows it for vitest).
    carrying = {**plan, "manifest": {**plan["manifest"], "carry": ["src/helper.py"]}}
    raised_there = {**report, "checks": [{**report["checks"][0], "current": {
        **{key: value for key, value in report["checks"][0]["current"].items() if key != "case_assertions"},
        "case_errors": {"tests.test_a::test_format": {"type": "ValueError", "origin": "candidate",
                                                      "where": "src/helper.py:12 in table"}}}}]}
    yield _view("author", "feedback.json[an error raised in a carried file]",
                "A repair's feedback where a failing case ended in an error raised in a file the edition carries",
                ".nanolize-rewrite/feedback.json of a repair call in a job whose manifest carries files; here a case of "
                "capability-a's check ended in an error raised in src/helper.py, which the edition carries unchanged",
                _json({**rewrite.safe_feedback(carrying, raised_there, 0, False, {}, errors=True, assertions=True), **policy}),
                main=False)
    # A defect of the candidate itself, as a repair is told it: the issue's own sentences under detail and the notes
    # that say what the fields are. And the one defect whose sentences stay with the verifier: the code, the
    # checks by their ids, and one note.
    yield _view("author", "feedback.json[a candidate defect]", "A repair's feedback for a defect of the candidate itself",
                ".nanolize-rewrite/feedback.json of a repair call after a comparison that found a defect of the candidate "
                "itself; here a file of the author's that shadows a module of the standard library (import_shadowing)",
                _json({**_defect_feedback(verification.shadowing_issue(["json.py"])), **policy}), main=False)
    yield _view("author", "feedback.json[a report that is not trusted]",
                "A repair's feedback where the report of a check on the candidate was not trusted",
                ".nanolize-rewrite/feedback.json of a repair call after a comparison that did not trust the report of a "
                "check on the candidate (check_report_not_trusted): the code and the checks by their ids, and no word "
                "of how such a report is told from one that is trusted; here the second check of the manifest",
                _json({**_defect_feedback(*verification.unverified_comparison_issues(
                    [{"name": "unit", "reason": "check_report_not_trusted"}])), **policy}), main=False)
    # The same defect of a file of a compiled language, which a job reads for where a check of its plan holds a
    # designed file of such a language: what the file names is in the words of its language's toolkit, here those
    # of the C and C++ toolkit for a file that includes the verifier's header.
    from . import compiled
    yield _view("author", "feedback.json[a candidate defect in a file of a compiled language]",
                "A repair's feedback for a file of a compiled language that names the verifier's own machinery",
                ".nanolize-rewrite/feedback.json of a repair call after a comparison that found such a file "
                "(test_machinery_referenced), in a job with a check that holds a designed file of a compiled "
                "language; here a C file that includes the header of the verifier's own",
                _json({**_defect_feedback(verification.machinery_issue(
                    {"src/rows.c": compiled.toolkit("cpp").reach('#include "nanolize.h"\n')})), **policy}), main=False)
    # A candidate that the job's own preparation did not build: no check of it runs, every retained check has
    # failed for that reason (verification.unbuilt_result) and the comparison is regressed. What its repair reads:
    # the obligations and the limitation that says what their word means, as rewrite.safe_feedback makes them, and
    # preparation_failure, whose note the job puts together (job_tools.authoring.failure_note) and whose other
    # fields are what job_tools.freeze.unbuilt_told gives of the recipes that failed. With it the note of the
    # other call that is told of a failed preparation, the one for the scope that owns the files the recipes read
    # (job_tools.freeze.build_failure): a call reads one of the two notes.
    not_built = {**report, "checks": [{"name": "tests of a", "status": "regressed",
                                       "reason": verification.CANDIDATE_NOT_BUILT,
                                       "baseline": report["checks"][0]["baseline"],
                                       "current": verification.unbuilt_result({"name": "tests of a"})}]}
    repair = rewrite.safe_feedback(plan, not_built, 0, False, {}, errors=True, assertions=True)
    recipes = [{"id": "prepare-1", "status": "failed", "places": [
        {"where": "src/rows.c:12", "type": "error"}, {"where": "setup.py:8 in extensions", "type": "ValueError"}]}]
    yield _view("author", "feedback.json[a candidate that was not built]",
                "What feedback tells the author of a candidate that the owner's preparation recipes did not build",
                ".nanolize-rewrite/feedback.json of a job whose own preparation recipes build its trees, after the "
                "recipes passed on the original and did not pass on the candidate: failed_obligations, limitations "
                "and preparation_failure of a repair that is not one of a group or of several at the same time, and "
                "preparation_failure of a call for the scope that owns the files the recipes read; here one recipe "
                "failed, and its output placed an error at a line of a C file and one in a function of a Python file",
                _json({"failed_obligations (a repair of a candidate that was not built)": repair["failed_obligations"],
                       "limitations (the same repair)": repair["limitations"],
                       "preparation_failure (the same repair)": {
                           "note": authoring.failure_note("author.feedback.candidate_not_built"), "recipes": recipes},
                       "preparation_failure (a call for the scope that owns the files the recipes read)": {
                           "note": authoring.failure_note("author.feedback.preparation_failure"), "recipes": recipes}}),
                main=False)
    yield _view("author", "selfcheck.py", "The self-check script an author may run",
                ".nanolize-rewrite/selfcheck.py, written as is", author_selfcheck.SCRIPT, main=False)
    yield _view("author", "selfcheck.py for Node source", "The self-check script of a workspace whose selected "
                "capabilities are Node source", ".nanolize-rewrite/selfcheck.py, written as is, in place of the one "
                "above", author_selfcheck.SCRIPT_NODE, main=False)
    from . import runner_trial
    yield _view("author", "trial", "The author's trial prompt",
                "the runner's standard input in the trial call of the author's runner (nanolize runner-trial, "
                "and a job's first step), in a temporary empty workspace", runner_trial.author_prompt())


def _controller():
    from . import effort_runner, job_tools, prompts
    from .strategies import controller

    yield _view("controller", "prompt", "The controller's prompt",
                "the runner's standard input, every round: the guide, then the round's context on one line",
                effort_runner.as_sent(controller._prompt(PAYLOAD)))
    yield _view("controller", "prompt[performance]",
                "The controller's prompt in a job that holds the rewrite to the original's performance",
                "the runner's standard input, every round of a job whose owner turned performance acceptance on: the "
                "guide, one paragraph more, then the round's context (whose job.performance says so) on one line",
                effort_runner.as_sent(controller._prompt({**PAYLOAD, "job": {"performance": {
                    "tolerance_percent": 20, "max_repairs": 2, "repairs_used": 0, "repairs_left": 2, "criteria": 7}}})),
                main=False)
    yield _view("controller", "installation without Python",
                "What the guide adds in a job none of whose installation steps starts Python",
                "after the guide (and the paragraph on performance, where the job has one), before the round's context, "
                "whose job.installation_starts names the programs the steps start",
                prompts.text("controller.guide.installation_without_python"), main=False)
    # A job whose owner switched parallel mode on: its context has parallel (the owner's settings, here the
    # defaults, and the groups that ran), and its prompt the guide's paragraphs on that mode.
    parallel = {**PAYLOAD, "parallel": {**controller.PARALLEL, "enabled": True, "groups": 0, "speculate_groups": 0}}
    yield _view("controller", "parallel", "What the guide adds while the owner's parallel mode is on",
                "the runner's standard input, every round of a job whose owner switched parallel mode on "
                "(controller_policy parallel): these paragraphs follow the guide, before the round's context",
                prompts.text("controller.parallel"))
    yield _view("controller", "prompt[parallel mode on]", "The controller's prompt while the owner's parallel mode is on",
                "the runner's standard input, every round of a job whose owner switched parallel mode on: the guide, "
                "its paragraphs on that mode, then the round's context on one line",
                effort_runner.as_sent(controller._prompt(parallel)), main=False)
    yield _view("controller", "other processes", "What follows the isolation notice in a job of a local pair",
                _OTHER_PROCESSES, effort_runner.as_sent("", beside=True)[len(effort_runner.as_sent("")):], main=False)
    yield _view("controller", "context.json[scope_references]",
                "What the context adds when the original's files of two scopes of one layer refer to each other",
                "scope_references in the round's context of a job whose manifest was bound to a structure index, once "
                "the contract is sealed and only when there is such a pair; here two scopes of the first layer that "
                "refer to each other",
                _json({"note": prompts.text("controller.scope_references"), "pairs": [
                    {"layer": 1, "from": "scope-1", "to": "scope-2", "references": 3, "file_pairs": 2, "mutual": True,
                     "evidence": ["import_table", "index"]},
                    {"layer": 1, "from": "scope-2", "to": "scope-1", "references": 1, "file_pairs": 1, "mutual": True,
                     "evidence": ["import_table"]}]}), main=False)
    yield _view("controller", "correction", "What follows the prompt when an answer was refused before any call ran",
                "the runner's standard input of the round's second and last answer: the same prompt, then this line",
                prompts.render("controller.correction", errors=controller._line(
                    ["call 1 (run_agent): parameter instructions: Result string length is outside the permitted range "
                     "(4527 characters; at most 4000)"])))
    # By name here: a round lists them in the order they were registered, which is the order the
    # process first imported their modules in, and a view must not depend on that.
    yield _view("controller", "tools", "The job tools as every round's context names them",
                "tools in the round's context, there in registration order and each with whether it is blocked now; "
                "the guide says what each does. This is a job its owner does not attend (the default); an attended "
                "job's questions carry no note. The tools a controller does not see are left out",
                _json([controller._definition(spec, controller.DEFAULTS["owner_attends"])
                       for spec in sorted(controller.visible_tools(), key=lambda spec: spec.name)
                       if job_tools.offered(spec, None)]))
    # A tool only some jobs have (job_tools.Tool.available) is in no other job's context.
    yield _view("controller", "tools[performance]", "The tool a job with performance acceptance has beside those",
                "tools in the round's context of a job whose owner turned performance acceptance on: the tools "
                "above and this one",
                _json([controller._definition(spec, controller.DEFAULTS["owner_attends"])
                       for spec in sorted(controller.visible_tools({"performance": {}}),
                                          key=lambda spec: spec.name)
                       if not job_tools.offered(spec, None) and job_tools.offered(spec, {"performance": {}})]), main=False)
    from . import runner_trial
    yield _view("controller", "trial", "The controller's trial prompt",
                "the runner's standard input in the trial call of the controller's runner: the instructions, a "
                "payload line where a round's context stands, the isolation notice",
                effort_runner.as_sent(runner_trial.controller_prompt()))


def _evaluation():
    from . import effort, effort_runner

    sent = effort_runner.as_sent
    where = "the runner's standard input: the instructions, the payload on one line, the isolation notice"
    yield _view("examiner", "prompt", "The examiner's prompt",
                "the runner's standard input when nanolize task-effort-measure has an agent design the tasks: the "
                "instructions, the payload on one line (what was asked for, and the owner's scope note), the "
                "isolation notice",
                sent(effort._design_prompt(["modify", "understand"], 2, "Only what the command line documents.")))
    yield _view("solver", "prompt", "The solver's prompt", where, sent(effort._solver_prompt(TASK)))
    judged = effort._judge_prompt(TASK, {"sample": "the solver's submission"})
    yield _view("judge", "prompt", "The judge's prompt", where, sent(judged))
    yield _view("judge", "prompt[lightweight grading]", "The judge's prompt under lightweight grading", where,
                sent(effort._lightweight(judged)), main=False)


def program_copies():
    """The calls a designed file may not make, as a designer's two check programs say them and as the prompt
    catalog's copy does: {the program, as a workspace and as the package name it: {the copy's entry: (the
    program's text, the catalog's)}}.

    The rules a designed file obeys before it runs are a module that is also a file of a designer's
    workspace (design_static for pytest files, design_static_es for vitest files), where no catalog can be
    read. So what such a module tells a designer stays in it, and stands among the texts in code
    (prompt_texts). Its list of forbidden calls is said by the designer's prompt too, whose slot the catalog
    fills (leaf_test_design._designer_prompt): of that one text the catalog holds a copy, which this function
    reads. The program's text is None where its source holds no such text: a copy, or a program, that was
    changed alone. Where the installation gives no source to read, which hands no program to a designer
    either, there is nothing to compare and the program's text is taken to be the catalog's."""
    import ast

    from . import design_static, design_static_es, prompts

    copies = {design_static: {"test_designer.forbidden_calls": prompts.text("test_designer.forbidden_calls")},
              design_static_es: {
                  "test_designer.vitest.forbidden_calls": prompts.text("test_designer.vitest.forbidden_calls")}}
    found = {}
    for module, texts in copies.items():
        try:
            held = {node.value for node in ast.walk(ast.parse(module.script())) if isinstance(node, ast.Constant)}
        except OSError:
            held = None
        found[module.SCRIPT + " (" + module.__name__.rpartition(".")[2] + ".py)"] = {
            entry: (text if held is None or text in held else None, text) for entry, text in texts.items()}
    return found


def _test_design():
    from . import effort_runner, leaf_test_design as design
    from .leaf_test_validity import DEFAULT_POLICY

    def sent(prompt):
        return effort_runner.as_sent(design._with_payload(prompt, PAYLOAD))

    where = "the runner's standard input: the instructions, the payload on one line, the isolation notice"
    yield _view("test_designer", "prompt", "The test designer's prompt", where,
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"])))
    yield _view("test_designer", "prompt[graph-contract manifest]",
                "The test designer's prompt for a graph-contract manifest",
                where + "; the payload then also holds leaf_external_names, external_names and "
                "external_names_file (and leaf_programs for a leaf whose contract lists programs), and the "
                "workspace that file",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], True)), main=False)
    yield _view("test_designer", "prompt[scenarios]", "The test designer's prompt where scenario files are offered",
                where + "; the payload then also holds wanted",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], scenarios=True)), main=False)
    yield _view("test_designer", "prompt[migration]", "The test designer's prompt for a leaf with original tests to migrate",
                where + "; the payload then also holds migration",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], migration=True)), main=False)
    yield _view("test_designer", "prompt[earlier files]",
                "The test designer's prompt for a session that starts from refused files of its leaf's earlier answers",
                where + "; the payload then also holds earlier_files, and the workspace those files",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], earlier=True)), main=False)
    yield _view("test_designer", "prompt[revision]",
                "The test designer's prompt for a session that only corrects the files a review vetoed",
                where + "; the payload then also holds wanted and revise, and the workspace the vetoed files",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], revision=True)), main=False)
    yield _view("test_designer", "prompt[extension]",
                "The test designer's prompt for a leaf that is knocked out through a built extension module",
                where + "; the payload then also holds knockout (extension) and extension_modules",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"])
                     + design._edition_told({"knockout": "extension", "extension_modules": []})), main=False)
    yield _view("test_designer", "prompt[edition]",
                "The test designer's prompt in a job whose edition leaves capabilities out or keeps files of the leaf",
                where + "; the payload then also holds left_out_capabilities, kept_files or both, and the designer reads "
                "the paragraph of each field it holds",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"])
                     + design._edition_told({"left_out_capabilities": {"labels": [], "ids": [], "more": 0},
                                             "kept_files": []})), main=False)
    yield _view("test_designer", "prompt[a benchmark file beside]",
                "The test designer's prompt for a session that is not asked for performance files while its leaf has a "
                "benchmark file or may get one in this round",
                where,
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"])
                     + design._benchmark_files_told(False, "leaf", {"leaf"}, [])), main=False)
    yield _view("test_designer", "prompt[vitest files]",
                "The test designer's prompt in a design whose command for one test file starts vitest: its files are vitest files",
                where + "; the workspace then holds no check_design.py",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node")), main=False)
    yield _view("test_designer", "prompt[vitest files, graph-contract manifest]",
                "The test designer's prompt in a design of vitest files on a graph-contract manifest",
                where + "; the payload then also holds leaf_external_names, external_names and external_names_file",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], True, kind="node")), main=False)
    yield _view("test_designer", "prompt[vitest files, benchmark files of ES modules]",
                "The test designer's prompt in a design of vitest files for a session that is not asked for performance "
                "files of a leaf whose benchmark files are ES modules",
                where + "; the workspace then holds no check_design.py",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node")
                     + design._benchmark_files_told(False, "leaf", set(), [], True)), main=False)
    yield _view("test_designer", "prompt[jest files]", "The designer's prompt in a design of Jest files",
                "the runner's standard input, in a design whose command for one test file starts Jest (a Node project "
                "with Jest and no vitest): the instructions, then what differs for a Jest file",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node", runner="jest")), main=False)
    yield _view("test_designer", "prompt[jest files, graph-contract manifest]",
                "The test designer's prompt in a design of Jest files on a graph-contract manifest",
                where + "; the payload then also holds leaf_external_names, external_names and external_names_file",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], True, kind="node", runner="jest")), main=False)
    # The designer of a leaf of a compiled language, whatever the one command of the design runs: the instructions,
    # how a file of its language is written, what differs for every compiled language, what a scenario file is.
    for language, said in (("cpp", "C and C++"), ("rust", "Rust"), ("go", "Go")):
        yield _view("test_designer", "prompt[" + said + " files]",
                    "The test designer's prompt for a leaf whose own source is " + said + ": its files are of that language",
                    where + "; the payload's test_environment then also holds language, build_shell and draft_command, and "
                    "the workspace " + design.COMPILED_SCRIPT + " and no check_design.py",
                    sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind=language, scenarios=True)), main=False)
    from . import performance
    yield _view("test_designer", "prompt[performance]",
                "The test designer's prompt in a job that measures every selected leaf (performance scope leaves), for a "
                "session asked for performance files",
                where + "; the payload then also holds performance",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], performance=performance.normalize(True))),
                main=False)
    yield _view("test_designer", "prompt[performance, declared claims]",
                "The test designer's prompt in a job that measures what the project itself declares (performance scope "
                "declared, the default), for a session asked for the benchmark files of its capability's claims",
                where + "; the payload then also holds performance, with the capability's claims",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], performance=performance.normalize(True),
                                             declared=True)), main=False)
    # The same two for a leaf of a compiled language: what a benchmark file of such a language is and what
    # the harness holds it to, then how one of the leaf's language is written.
    for language, said in (("cpp", "C and C++"), ("rust", "Rust"), ("go", "Go")):
        yield _view("test_designer", "prompt[" + said + " files, performance]",
                    "The test designer's prompt for a leaf whose own source is " + said + ", in a job that measures "
                    "every selected leaf, for a session asked for performance files",
                    where + "; the payload's performance then also holds language, file and draft_command",
                    sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind=language,
                                                 performance=performance.normalize(True))), main=False)
        yield _view("test_designer", "prompt[" + said + " files, performance, declared claims]",
                    "The test designer's prompt for a leaf whose own source is " + said + ", in a job that measures "
                    "what the project itself declares, for a session asked for the benchmark files of its claims",
                    where + "; the payload's performance then also holds language, file and draft_command beside the "
                    "capability's claims",
                    sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind=language,
                                                 performance=performance.normalize(True), declared=True)), main=False)
    # A design of vitest or Jest files whose session is asked for the benchmark files of a leaf of JavaScript or
    # TypeScript: what such a file is and what the harness holds it to, then how one is written under the design's
    # test runner.
    yield _view("test_designer", "prompt[vitest files, performance]",
                "The test designer's prompt in a design of vitest files, in a job that measures every selected leaf, for a "
                "session asked for performance files",
                where + "; the payload's performance then also holds language, file and runner",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node", benchmarks="node",
                                             performance=performance.normalize(True))), main=False)
    yield _view("test_designer", "prompt[vitest files, performance, declared claims]",
                "The test designer's prompt in a design of vitest files, in a job that measures what the project itself "
                "declares, for a session asked for the benchmark files of its claims",
                where + "; the payload's performance then also holds language, file and runner beside the capability's claims",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node", benchmarks="node",
                                             performance=performance.normalize(True), declared=True)), main=False)
    yield _view("test_designer", "prompt[jest files, performance]",
                "The test designer's prompt in a design of Jest files, in a job that measures every selected leaf, for a "
                "session asked for performance files",
                where + "; the payload's performance then also holds language, file and runner",
                sent(design._designer_prompt(DEFAULT_POLICY["light_seconds"], kind="node", runner="jest", benchmarks="node",
                                             performance=performance.normalize(True))), main=False)
    for program, texts in program_copies().items():
        for entry, (said, copy) in texts.items():
            if said != copy:
                raise ValueError("The prompt catalog's copy " + entry + " is not what " + program + " says. That "
                                 "program is a file of a designer's workspace and keeps its texts: change a text "
                                 "there and its copy in the catalog together")
    yield _view("test_reviewer", "prompt", "The test reviewer's prompt", where, sent(design._reviewer_prompt()))
    yield _view("test_reviewer", "prompt[graph-contract manifest]",
                "The test reviewer's prompt for a graph-contract manifest",
                where + "; the payload then also holds external_names_file, and the workspace that file",
                sent(design._reviewer_prompt(graph=True)), main=False)
    yield _view("test_reviewer", "prompt[migration]", "The test reviewer's prompt when a file stands for original tests",
                where, sent(design._reviewer_prompt(migration=True)), main=False)
    yield _view("test_reviewer", "prompt[extension]",
                "The test reviewer's prompt when a file was knocked out through a built extension module",
                where, sent(design._reviewer_prompt() + design._extension_told(True)), main=False)
    yield _view("test_reviewer", "prompt[scenarios]", "The test reviewer's prompt when a scenario file is among the files",
                where, sent(design._reviewer_prompt(True)), main=False)
    yield _view("test_reviewer", "prompt[performance]", "The test reviewer's prompt when a performance file is among the files",
                where, sent(design._reviewer_prompt(performance=True)), main=False)
    yield _view("test_reviewer", "prompt[performance, declared claims]",
                "The test reviewer's prompt when a benchmark file of the project's own performance claims is among the files",
                where + "; the payload's entry of such a file then also holds claims",
                sent(design._reviewer_prompt(performance=True, declared=True)), main=False)
    yield _view("test_reviewer", "prompt[files of a compiled language, performance, declared claims]",
                "The test reviewer's prompt when a benchmark file of a compiled language is among the files",
                where + "; the payload's entry of such a file then also holds language",
                sent(design._reviewer_prompt(performance=True, declared=True, language="cpp")), main=False)
    yield _view("test_reviewer", "prompt[performance, a benchmark file of vitest or Jest]",
                "The test reviewer's prompt when a benchmark file of a design of vitest or Jest files is among the files",
                where + "; the payload's entry of such a file then also holds language",
                sent(design._reviewer_prompt(performance=True, benchmarks="node")), main=False)
    yield _view("test_reviewer", "prompt[after a veto]",
                "The test reviewer's prompt in the review after a veto went back to a designer",
                where + "; the payload's entry of a file that answers a veto of the first review then also holds "
                "earlier_vetoes", sent(design._reviewer_prompt(earlier=True)), main=False)
    yield _view("test_reviewer", "prompt[vitest files]",
                "The test reviewer's prompt in a design whose command for one test file starts vitest: its files are vitest files",
                where, sent(design._reviewer_prompt(kind="node")), main=False)
    yield _view("test_reviewer", "prompt[vitest files, graph-contract manifest]",
                "The test reviewer's prompt in a design of vitest files on a graph-contract manifest",
                where + "; the payload then also holds external_names_file, and the workspace that file",
                sent(design._reviewer_prompt(graph=True, kind="node")), main=False)
    yield _view("test_reviewer", "prompt[vitest files, after a veto]",
                "The test reviewer's prompt in the review of vitest files after a veto went back to a designer",
                where + "; the payload's entry of a file that answers a veto of the first review then also holds "
                "earlier_vetoes", sent(design._reviewer_prompt(earlier=True, kind="node")), main=False)
    yield _view("test_reviewer", "prompt[jest files]",
                "The test reviewer's prompt in a design whose command for one test file starts Jest: its files are Jest files",
                where, sent(design._reviewer_prompt(kind="node", runner="jest")), main=False)
    yield _view("test_reviewer", "prompt[jest files, graph-contract manifest]",
                "The test reviewer's prompt in a design of Jest files on a graph-contract manifest",
                where + "; the payload then also holds external_names_file, and the workspace that file",
                sent(design._reviewer_prompt(graph=True, kind="node", runner="jest")), main=False)
    yield _view("test_reviewer", "prompt[jest files, after a veto]",
                "The test reviewer's prompt in the review of Jest files after a veto went back to a designer",
                where + "; the payload's entry of a file that answers a veto of the first review then also holds "
                "earlier_vetoes", sent(design._reviewer_prompt(earlier=True, kind="node", runner="jest")), main=False)
    yield _view("test_reviewer", "prompt[files of a compiled language]",
                "The test reviewer's prompt when the files are of a compiled language (C/C++, Rust, Go)",
                where + "; such files have a review of their own, each entry of the payload then also holds language, "
                "and test_environment holds language and build_shell in the place of packages",
                sent(design._reviewer_prompt(True, language="cpp")), main=False)
    # The view above is of C and C++ files. The review of Rust files and the one of Go files read the same
    # instructions, and in the place of the paragraphs on a C++ file what the harness refused of a file of that
    # language before it ran it, in the words its designer read.
    for language, said in (("rust", "Rust"), ("go", "Go")):
        yield _view("test_reviewer", "prompt[" + said + " files]",
                    "The test reviewer's prompt when the files are " + said + " files",
                    where + "; as for the files of a compiled language above, which are C and C++ files, with what "
                    "the harness refuses of a " + said + " file before it runs it in the place of what it refuses "
                    "of a C++ file",
                    sent(design._reviewer_prompt(True, language=language)), main=False)
    yield _view("test_reviewer", "prompt[files of a compiled language, after a veto]",
                "The test reviewer's prompt in the review of files of a compiled language after a veto went back to "
                "a designer",
                where + "; the payload's entry of a file that answers a veto of the first review then also holds "
                "earlier_vetoes", sent(design._reviewer_prompt(True, earlier=True, language="cpp")), main=False)
    yield _view("test_reviewer", "exclusions", "The test reviewer's prompt for the original tests a designer left out whole",
                where + "; one session for a leaf's exclusions, after the review of the files",
                sent(design._exclusion_reviewer_prompt()), main=False)
    yield _view("test_reviewer", "exclusions[graph-contract manifest]",
                "The test reviewer's prompt for the tests a designer left out whole, for a graph-contract manifest",
                where + "; the payload then also holds external_names_file, and the workspace that file",
                sent(design._exclusion_reviewer_prompt(True)), main=False)
    # What a designer reads of a file that its trial refused. No prompt holds these sentences, and three of
    # the entries they are made of are words that stand in other texts of the role too (the name of pytest's
    # fixture, "found no", "and N more"), so that no listing showed them: a sample that reaches each of them.
    from . import ecosystems, failure_digest
    # What a designer of vitest or Jest files reads after the knockout of its leaf, by what the knockout showed: the
    # notes are the same for both runners (which places cost a file its cases differs by runner, and the calls
    # named are the ones of the design's runner).
    yield _view("test_designer", "feedback after a knockout[vitest or Jest files]",
                "What a designer of vitest or Jest files is told after the knockout of its leaf",
                "the reasons of a refused file in the feedback of its leaf's next request (designed-tests.json "
                "rejected[].reasons), after the code: for a file that lost its cases and calls the project where a "
                "knocked-out function throws before a test ran, for a leaf whose files all failed before a test ran, and "
                "for a file that passed the knockout and calls the project outside the callbacks of its tests; here a "
                "file that calls double() outside its tests",
                _json({code: list(design._knockout_notes(code, {}, loaded, (), ecosystems.NODE, late=late))
                       for code, loaded, late in (("import_only_knockout_failure", (), ["double()"]),
                                                  ("knockout_breaks_import", (), ()),
                                                  ("no_behavioral_knockout_failure", ["double()"], ()))}), main=False)
    yield _view("test_designer", "feedback after a trial", "What a designer is told of a file that its trial refused",
                "the reasons of a refused file in the feedback of its leaf's next request (designed-tests.json "
                "rejected[].reasons): after not_passing_on_original what the run on the original reported, and after "
                "leaves_files what the test left in the project, for a pytest file and for a vitest file, and after "
                "not_repeated_identically what makes a vitest file and a Jest file differ between two runs; here a "
                "run that reported three kinds of error, six more errors and two cases that passed",
                _json({"not_passing_on_original": list(design._failure_note({"errors": [
                           {"type": "ImportError", "missing": "pkg.fast", "cases": 3},
                           {"type": "AttributeError", "origin": sorted(failure_digest.OWN)[0], "missing": "pkg.Reader.rows",
                            "cases": 2},
                           {"type": "FileNotFoundError", "missing_file": "data/table.json", "cases": 1}],
                           "more": 6, "passed": 2})),
                       "leaves_files": design._left_note(["cache/out.json"])[1],
                       "leaves_files (a vitest file)": design._left_note(["cache/out.json"], ecosystems.NODE)[1],
                       "not_repeated_identically (a vitest file)": design._unstable_note(
                           "not_repeated_identically", {}, {}, ecosystems.NODE, "vitest", True)[0],
                       "not_repeated_identically (a Jest file)": design._unstable_note(
                           "not_repeated_identically", {}, {}, ecosystems.NODE, "jest", True)[0]}))
    from . import runner_trial
    yield _view("test_designer", "trial", "The trial prompt of the test designers' runner",
                "the runner's standard input in the trial call of that runner: the instructions, a payload line, "
                "the isolation notice",
                effort_runner.as_sent(runner_trial.role_prompt()), main=False)
    for role in ("test_designer", "test_reviewer"):
        yield _view(role, "other processes", "What follows the isolation notice in a job of a local pair",
                    _OTHER_PROCESSES, effort_runner.as_sent("", beside=True)[len(effort_runner.as_sent("")):], main=False)


def _review_chat():
    from . import effort_runner, review_chat

    yield _view("review_chat", "prompt", "The review chat's prompt",
                "the runner's standard input: the instructions, the review on one line, the isolation notice",
                effort_runner.as_sent(review_chat._prompt(json.dumps(PAYLOAD, ensure_ascii=False))))
    yield _view("review_chat", "advice", "The prompt of the review's advice",
                "the runner's standard input: the instructions, the review on one line, the isolation notice",
                effort_runner.as_sent(review_chat._advice_prompt(json.dumps(PAYLOAD, ensure_ascii=False))), main=False)


def _host():
    from . import job_tools
    from .operations import operation_catalog

    catalog = operation_catalog()
    from .mcp_server import server
    yield _view("host", "mcp/instructions", "The MCP server's instructions",
                "sent to the host agent when the server starts", server.instructions)
    # A docstring's indentation differs by Python version (3.13 removes it when compiling); the
    # words do not, and they are what this view pins.
    yield _view("host", "mcp/tools", "The MCP tools' descriptions",
                "each tool's description in the server's tool list (its docstring in mcp_server.py)",
                "\n\n".join("## " + tool["name"] + "\n" + inspect.cleandoc(tool["description"] or "") for tool in catalog),
                main=False)
    yield _view("host", "job-tools", "The job tools' summaries",
                "the job tool catalog (nanolize job-tools, the job_state operation); a controller is not sent them",
                "\n".join(item["name"] + " (" + item["stage"] + "): " + item["summary"]
                          for item in sorted(job_tools.catalog(), key=lambda item: item["name"])),
                main=False)


def views(role=None):
    """Every view, in reading order; ``role`` keeps one role's."""
    if role is not None and role not in ROLES:
        raise ValueError("No such role: " + str(role) + " (the roles are " + ", ".join(ROLES) + ")")
    found = [view for group in (_author, _controller, _evaluation, _test_design, _review_chat, _host)
             for view in group() if role is None or view["role"] == role]
    keys = [view["key"] for view in found]
    if len(set(keys)) != len(keys):
        raise RuntimeError("Two prompt views share a key")
    return found


def digests():
    """key -> SHA-256 of the view's text (UTF-8), for every view."""
    return {view["key"]: hashlib.sha256(view["text"].encode("utf-8")).hexdigest() for view in views()}
