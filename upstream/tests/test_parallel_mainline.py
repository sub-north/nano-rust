# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The parallel mainline (implementation plan P6; controller-tools-design 16.4.5 and 16.4.6).

advice.step takes a controller job's first implementation of several scopes in the layers of scopes.layers: a layer
of two or more scopes is one run_parallel_agents split (more than 20 in calls of at most 20, about even), a layer of
one is run_agent for its scope and the save of its drafts, and the requests of a split whose files its merge does not
hold (rerun: they lost a path; or their drafts were not saved) are written again one by one, each saved, before the
next layer; then the comparison follows. An author that failed (a non-zero exit) ends the layers and the reruns, and
what was saved is compared (the owner's decision 58); so does a split that merged nothing. The layers are every
controller job's (job_tools.layering): no controller round comes before the first full comparison, so nobody but the
mainline would cut the selection into scopes. Before, they were written only while the owner's parallel mode was on
(job_tools.parallel_mode), which these tests' jobs have on.

What stays the mode's: a repair whose failures are in several scopes is one split with a repair request for each
scope and its issue ids; failures in one scope are today's one repair call. The mainline never speculates. Off, or
without the setting, every other step is the one it was (tests/test_fixed_parity.py and
tests/test_flexible_mainline.py hold that for every other state too), and so is the first implementation of a
selection of fewer than two scopes, of a job whose attempt limit cannot pay for the layers, and of a fixed job.

The groups are plan P5's run_parallel_agents with offline authors, the mode switched on in the owner's
controller_policy (not widened), as tests/test_parallel_agents.py runs them.
"""
import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_job_tools as tools
import test_next_candidates as candidates
import test_next_loop as loop
import test_parallel_agents as agents
from test_execution import Crash
from test_next_loop import MAINLINE, rounds

from nanolize import controller_memory, execution, job_tools, prompts, run_flow, scopes
from nanolize.job_tools import JobState, begin_session, freeze, invoke, ledger, read_state, workspaces
from nanolize.strategies import DONE, Step, Stop, advice, controller, fixed

GOOD, BAD = candidates.GOOD, candidates.BAD
EXTRA = "def export(value):\n    return str(value)\n"
# A check of the second capability that owns a file, so that what fails can be in two scopes.
EXPORT = {"name": "export-contract", "argv": [sys.executable, "-B", "-c", "from extra import export; print(export(7))"],
          "capabilities": ["extra"], "compare": "output"}
# The author, of the job and of a group's workspaces: the words of the controller's instructions are what it writes
# (default: both modules, correct), and an author for a scope also writes a module of its own. Files in the flags
# directory steer the next author for a scope: refuse-<scope> ends it without output, fail-<scope> exits 7 once it
# has written (also a module, as a session cut off halfway leaves one), same-<scope> writes only the two modules (no
# file of a later layer's base changes); share (kept) has every author for a scope also write shared.py, the same
# path with other bytes. Each call keeps the feedback it saw.
RUNNER = """from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
counter = control / 'count'; n = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(n))
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
(control / ('seen-' + str(n) + '.json')).write_text(json.dumps(feedback))
scope, flags = (feedback.get('scope_brief') or {}).get('scope'), Path(FLAGS_DIR)
def flag(name):
    found = flags / (name + '-' + str(scope))
    if not found.exists(): return False
    found.unlink(); return True
if flag('refuse'): sys.exit(1)
failing, same = flag('fail'), flag('same')
actions = ((feedback.get('controller_request') or {}).get('instructions') or 'good extra').split()
(root / 'core.py').write_text(BAD_BODY if 'bad' in actions else GOOD_BODY)
if 'extra' in actions: (root / 'extra.py').write_text(EXTRA_BODY)
if scope and not same: (root / (scope.replace('-', '_') + '.py')).write_text('SCOPE = ' + repr(scope) + '\\n')
if scope and (flags / 'share').exists(): (root / 'shared.py').write_text('OWNER = ' + repr(scope) + '\\n')
if failing: (root / ('unfinished_' + str(n) + '.py')).write_text('DONE = False\\n'); sys.exit(7)
""".replace("BAD_BODY", repr(BAD)).replace("GOOD_BODY", repr(GOOD)).replace("EXTRA_BODY", repr(EXTRA))
ON = {**controller.PARALLEL, "enabled": True}  # the owner's setting as normalize_policy keeps a mode switched on
OFF = dict(controller.PARALLEL)
# The tests' jobs: their concurrency settings are not widened, and their mainline keeps the dependency layers
# (the mode's ``layers``), which these scenarios follow; GroupTests has the mainline of the mode's default.
SWITCHED_ON = {"enabled": True, "widen": False, "layers": True}
TODAY = ["run_agent", "save_candidate", "compare_behavior", "select_candidate", "deliver"]  # the mainline without it


def scoped(*after):
    """Scopes of the plan's partition, made up: scope-n builds on the scopes whose numbers after[n - 1] lists. Their
    capabilities alternate core and extra, the selected capabilities that own files."""
    return [{"id": "scope-" + str(number), "capabilities": ["core" if number % 2 else "extra"], "tokens": 1,
             "files": ["part_" + str(number) + ".py"], "after": ["scope-" + str(other) for other in names]}
            for number, names in enumerate(after, 1)]


def mode(config, setting):
    """``config`` with the owner's parallel setting ``setting`` (strategy.parallel); None: without one."""
    strategy = {key: value for key, value in config["strategy"].items() if key != "parallel"}
    return {**config, "strategy": {**strategy, **({"parallel": setting} if setting is not None else {})}}


def short(step):
    """A step as the scenarios list it: a split by its scopes, an author call by its role and scope, else the tool."""
    if step.tool == "run_parallel_agents":
        return ("split", [request["scope"] for request in step.params["requests"]])
    if step.tool == "run_agent":
        return ("run_agent", step.params.get("role"), step.params.get("scope"))
    return step.tool


def implement(*names):
    """The steps of a layer written by one author call each: run_agent for the scope, then the save of its drafts."""
    return [step for name in names for step in (("run_agent", "implement", name), "save_candidate")]


class Job(candidates.NextJob):
    """A frozen controller job whose selection keeps core and extra, each with a check of its own, and whose owner
    switched the parallel mode on."""

    def selection(self, controller, percent=50):
        return {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": percent,
                "locked": [], "excluded": []}

    def author(self):
        """The offline author (RUNNER) and the directory of its flags (self.flag)."""
        self.flags = self.base / "flags"
        self.flags.mkdir()
        self.manifest["checks"].append(EXPORT)
        self.runner.write_text(RUNNER.replace("FLAGS_DIR", repr(str(self.flags))))

    def flag(self, name, scope=None):
        (self.flags / (name + ("-" + scope if scope else ""))).write_text("")

    def begin(self, shape=None, **options):
        """Freeze the job. ``shape``: the plan's partition (scoped); None for its own, in which core and extra are a
        scope each and extra's builds on core's (scope-2 after scope-1)."""
        self.author()
        if shape is None:
            self.enterContext(patch.object(scopes, "MAX_TOKENS", 1))
        else:
            self.enterContext(patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(shape)))
        policy = {"runner_argv": [sys.executable, "-c", "pass"], "parallel": SWITCHED_ON, **options.pop("policy", {})}
        _, self.config = self.direct_job(self.controller(strategy="controller", controller_policy=policy, **options))
        self.job_dir = Path(self.config["job_dir"])
        self.on = self.config
        self.assertEqual(self.on["strategy"]["parallel"], {**ON, **policy["parallel"]})
        self.off = [mode(self.config, None), mode(self.config, OFF)]  # without the setting (as kept when off), and off
        begin_session(self.job_dir, "test")
        for name in freeze.NEXT_ORDER:
            self.assertNotEqual(self.call(name)["outcome"], "blocked", name)

    def step(self, config=None):
        return advice.step(read_state(config or self.on))

    def walk_one(self):
        """Run the mainline's next step (the mode on); returns its result."""
        chosen = self.step()
        return invoke(self.on, chosen.tool, chosen.params, caller=chosen.caller)

    def walk(self, config=None):
        """Take advice.step until the job is delivered or stopped: the steps taken (short), each run as the worker runs
        the step of a controller nobody answers."""
        config, taken = config or self.on, []
        for _ in range(40):
            chosen = advice.step(read_state(config))
            if chosen == DONE:
                return taken
            if isinstance(chosen, Stop):
                return taken + [("stop", type(chosen.error).__name__)]
            self.assertEqual(chosen.caller, fixed.CALLER)
            taken.append(short(chosen))
            result = invoke(config, chosen.tool, chosen.params, caller=chosen.caller)
            self.assertNotEqual(result.get("outcome"), "blocked", (chosen, result))  # the mainline never is
        self.fail("The mainline never ended the job: " + repr(taken[-10:]))

    def todays(self, layers=None):
        """What the layers left as it was, on the job as it is (nothing written yet), with the mode and without it
        (off, or no setting): one author call for the whole selection where it has fewer than two scopes, where
        the owner's attempt limit leaves fewer author calls than the ``layers`` calls the layers take (None: one
        call writes them all, so no limit is too low), and in a fixed job, which has no layers at all."""
        whole = Step("run_agent", {"role": "implement"}, caller=fixed.CALLER)
        for config in (self.on, *self.off):
            with patch.object(scopes, "_scopes", lambda plan, max_tokens=None: scoped(())):
                self.assertEqual(self.step(config), whole)
            if layers:
                self.assertEqual(self.step({**config, "max_attempts": layers - 1}), whole)
                self.assertNotEqual(self.step({**config, "max_attempts": layers}), whole)
        unlayered = {**self.on, "strategy": {"name": "fixed"}}  # a fixed job's strategy, as strategies.normalize keeps it
        self.assertIsNone(job_tools.layering(unlayered))
        self.assertEqual(self.step(unlayered), whole)

    def counted(self):
        """The author calls the job counted, and the advice's count of them (advice.replay)."""
        state = read_state(self.on)
        return state.progress["author_attempts"], advice.policy_progress(state)["author_attempts"]

    def groups(self):
        """The result of every run_parallel_agents call of the job, in order."""
        return [op["result"] for op in read_state(self.on).history if op["tool"] == "run_parallel_agents"]


class AcrossLayersTests(Job, unittest.TestCase):
    """Scopes of more than one dependency layer written at the same time. The index of the files an author is lent
    names text to copy for every lent file, also for a file of a scope it builds on (source_reference). Written
    layer by layer, that scope's files are in the author's workspace by then; written in one group, they are not,
    and the author was told to copy text for which it has no object. Each author of a first draft in such a group is
    now told that the call which writes the file copies it (author.scope.concurrent.layers); a repair is not. The mainline's layers never make such
    a group, with the mode or without it: their authors read what they always did."""
    SENTENCE = "author.scope.concurrent.layers"

    def briefs(self, split):
        """The scope brief each request's author of the group ``split`` read, and everything it read as text."""
        seen = [(self.job_dir / "implementation-workspaces" / entry["workspace_id"] / "authoring" / ".nanolize-rewrite"
                 / "seen-1.json").read_text() for entry in split["requests"]]
        return [json.loads(text)["scope_brief"] for text in seen], "".join(seen)

    def split(self, *numbers, role="implement"):
        return self.call("run_parallel_agents", group="split", reason="The controller's own cut", requests=[
            {"role": role, "scope": "scope-" + str(number)} for number in numbers])

    def test_a_split_of_scopes_of_two_layers_tells_each_author_whose_it_is_to_copy_a_lent_files_text(self):
        self.begin(scoped((), (1,), (1,)))  # scope-2 and scope-3 build on scope-1
        sentence, concurrent = prompts.text(self.SENTENCE), prompts.text("author.scope.concurrent")
        self.assertEqual(scopes.layers(scopes.partition({})), [["scope-1"], ["scope-2", "scope-3"]])
        # What the planning round of the mode allows: one group for every scope that is left.
        split = self.split(1, 2, 3)
        self.assertIn(split["outcome"], {"done", "partial"}, split)
        briefs, _ = self.briefs(split)
        self.assertEqual([(brief["scope"], brief["concurrent"], brief.get("concurrent_layers")) for brief in briefs],
                         [("scope-" + str(number), concurrent, sentence) for number in (1, 2, 3)])
        self.assertEqual(list(briefs[1])[list(briefs[1]).index("concurrent") + 1], "concurrent_layers")  # beside it
        # A repair group for scopes of two layers, which the mainline of the mode makes where what fails lies in
        # several scopes, reads what it always did: each repair starts from a candidate that holds every scope's
        # files, and what it has to restore may lie in a file that no other call of the group writes, so the
        # sentence ("the call that writes that file copies it: do not write that file") could be false there.
        self.assertIn(self.call("compare_behavior")["outcome"], {"checks_passed", "regressed"})
        repairs, read = self.briefs(self.split(1, 3, role="repair"))
        self.assertEqual([(brief["scope"], "concurrent" in brief, "concurrent_layers" in brief) for brief in repairs],
                         [("scope-1", True, False), ("scope-3", True, False)])
        self.assertNotIn(sentence, read)

    def test_a_split_of_scopes_of_one_layer_reads_what_it_always_did(self):
        self.begin(scoped((), (1,), (1,)))
        self.assertEqual(self.call("run_agent", scope="scope-1")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="The first layer")["outcome"], "done")
        briefs, read = self.briefs(self.split(2, 3))  # the second layer, cut by the controller as the mainline cuts it
        self.assertEqual([(brief["scope"], "concurrent" in brief, "concurrent_layers" in brief) for brief in briefs],
                         [("scope-2", True, False), ("scope-3", True, False)])
        self.assertNotIn(prompts.text(self.SENTENCE), read)
        # A group in which one scope is named, beside a request by capabilities, spans no layers either.
        mixed = self.call("run_parallel_agents", group="split", reason="One scope and a request without one", requests=[
            {"role": "repair", "scope": "scope-3"}, {"role": "repair", "capabilities": ["core"]}])
        briefs, read = self.briefs(mixed)
        self.assertEqual(["concurrent_layers" in brief for brief in briefs], [False, False])
        self.assertNotIn(prompts.text(self.SENTENCE), read)

    def test_without_the_mode_the_mainlines_layers_read_what_they_always_did(self):
        self.begin(scoped((), (1,), (1,), (2, 3)))
        # Without the mode (the job's own configuration, saved without the setting): scope-1, the split of the
        # second layer, scope-4. No author of the job reads the sentence, in a workspace or in the job's own.
        self.assertEqual(self.walk(self.off[0]), [*implement("scope-1"), ("split", ["scope-2", "scope-3"]),
                                                  *implement("scope-4"), *TODAY[2:]])
        (split,) = self.groups()
        briefs, _ = self.briefs(split)
        self.assertEqual([(brief["scope"], "concurrent" in brief, "concurrent_layers" in brief) for brief in briefs],
                         [("scope-2", True, False), ("scope-3", True, False)])
        read = [path.read_text() for path in self.job_dir.rglob("seen-*.json")]
        self.assertEqual((len(read), [text for text in read if prompts.text(self.SENTENCE) in text
                                      or "concurrent_layers" in text]), (4, []))
        # The mainline of the mode cuts the same layers (LayerTests), and a layer is never across layers.
        self.assertEqual([scopes.across_layers({}, layer) for layer in scopes.layers(scopes.partition({}))],
                         [False, False, False])


# core and extra as one group of capabilities that is too large for one session, cut by its files into two
# parts (scope-1: core.py, scope-2: extra.py), and with OTHER a third scope that builds on the first part only.
PARTS = [{"id": "scope-1", "capabilities": ["core", "extra"], "tokens": 1, "files": ["core.py"], "part": 1, "parts": 2,
          "after": []},
         {"id": "scope-2", "capabilities": ["core", "extra"], "tokens": 1, "files": ["extra.py"], "part": 2, "parts": 2,
          "after": ["scope-1"]}]
OTHER = {"id": "scope-3", "capabilities": ["extra"], "tokens": 1, "files": ["other.py"], "after": ["scope-1"]}
# What the author of the first part may leave at the second part's path in the place of its code.
STAND_INS = {"none": "def export(value):\n    return None\n",
             "empty": "def export(value):\n    return []\n",
             "todo": "def export(value):\n    # TODO: the call for part 2 writes this\n    return value\n",
             "notimplemented": "def export(value):\n    raise NotImplementedError\n"}
# The author of one part: it writes its part's file and keeps what it was told. A file in the flags directory steers
# the author of the first part: whole (it writes the second part's file as well, as the original defines it),
# stub-<kind> (it writes STAND_INS[kind] there), moved (it writes the second part's function into its own file).
# A call that is no implement call for a scope (a repair, a review) writes both modules as they should be.
PART_RUNNER = """from pathlib import Path
import json, sys
root, control = map(Path, sys.argv[1:3]); sys.stdin.read()
path = control / 'feedback.json'
feedback = json.loads(path.read_text()) if path.exists() else {}
brief, flags = feedback.get('scope_brief') or {}, Path(FLAGS_DIR)
scope, role = brief.get('scope'), (feedback.get('controller_request') or {}).get('role')
index = control / 'reference.json'
lent = json.loads(index.read_text()) if index.exists() else {}
with (control / 'calls.jsonl').open('a') as stream:
    stream.write(json.dumps({'scope': scope, 'role': role, 'rule': brief.get('rule'), 'part': lent.get('part'),
                             'lent': lent.get('files'), 'present': brief.get('present'),
                             'found': sorted(p.name for p in root.glob('*.py'))}) + '\\n')
def on(name): return (flags / name).exists()
if role != 'implement' or scope is None:
    (root / 'core.py').write_text(GOOD_BODY); (root / 'extra.py').write_text(EXTRA_BODY); sys.exit(0)
if scope == 'scope-1':
    (root / 'core.py').write_text(GOOD_BODY + (EXTRA_BODY if on('moved') else ''))
    if on('whole'): (root / 'extra.py').write_text(EXTRA_BODY)
    for kind, body in STAND_INS_BODY.items():
        if on('stub-' + kind): (root / 'extra.py').write_text(body)
if scope == 'scope-2': (root / 'extra.py').write_text(EXTRA_BODY)
if scope == 'scope-3': (root / 'other.py').write_text('OTHER = 1\\n')
""".replace("GOOD_BODY", repr(GOOD)).replace("EXTRA_BODY", repr(EXTRA)).replace("STAND_INS_BODY", repr(STAND_INS))


class PartTests(Job, unittest.TestCase):
    """A capability group cut into parts: every part gets its author call, whatever an earlier part's author
    wrote, and each author is told which original files are its part and what is at their paths already."""

    def author(self):
        Job.author(self)
        self.runner.write_text(PART_RUNNER.replace("FLAGS_DIR", repr(str(self.flags))))

    def first_part(self, flag=None, shape=PARTS):
        """Freeze the job, write and save the first part (its author as ``flag`` says); returns the save's result."""
        self.begin(shape=shape)
        if flag:
            self.flag(flag)
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-1"))
        self.assertEqual(self.walk_one()["outcome"], "completed")
        self.assertEqual(short(self.step()), "save_candidate")
        return self.walk_one()

    def calls(self, root=None):
        return [json.loads(line) for line in ((root or self.job_dir / "authoring") / ".nanolize-rewrite" / "calls.jsonl")
                .read_text().splitlines()]

    def test_every_part_gets_its_author_call_whatever_an_earlier_call_wrote(self):
        # The first part's author wrote its own file alone; or the second part's file too, as the original has it;
        # or something that stands in for it; or the second part's function into its own file. Whether what is
        # there is the part's finished code cannot be read from the files with the certainty that leaving out the
        # call would need: a job that left the call out delivered ``return []`` in the place of a part. So the
        # mainline calls the second part's author each time, as it did before parts were told their files.
        for flag in (None, "whole", *("stub-" + kind for kind in STAND_INS), "moved"):
            with self.subTest(flag):
                self.setUp()
                saved = self.first_part(flag)
                self.assertEqual((saved["outcome"], "written_parts" in saved), ("done", False))  # a save names no part
                state = read_state(self.on)
                self.assertEqual(advice._authored(state)["written"], {"scope-1"})
                self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))
                # A draft job, which only writes the first implementation, goes on with the second part as well.
                self.assertEqual(short(advice._draft(state, advice.advise(state))), ("run_agent", "implement", "scope-2"))
                self.assertEqual(self.walk_one()["outcome"], "completed")
                self.assertEqual([(call["scope"], call["role"]) for call in self.calls()],
                                 [("scope-1", "implement"), ("scope-2", "implement")])
                self.assertEqual((self.job_dir / "authoring" / "extra.py").read_text(), EXTRA)

    def test_a_job_whose_first_author_wrote_every_part_calls_each_parts_author_and_delivers(self):
        self.begin(shape=PARTS)
        self.flag("whole")
        taken = self.walk()
        self.assertEqual(taken[:5], [*implement("scope-1"), *implement("scope-2"), "compare_behavior"])
        self.assertEqual(taken[-1], "deliver")
        self.assertEqual(self.counted(), (2, 2))
        state = read_state(self.on)
        self.assertFalse([op["tool"] for op in state.history if "written_parts" in (op.get("result") or {})])
        self.assertFalse([event for event in execution._read(self.job_dir / "public.json")["events"]
                          if "part_already_written" in (event.get("codes") or [])])
        from nanolize import run_dashboard
        layers = run_dashboard._layers(self.job_dir, self.on, state.history, state.progress)
        self.assertEqual([(layer["scopes"], layer["state"], [call["tool"] for call in layer["calls"]]) for layer in layers],
                         [(["scope-1"], "done", ["run_agent"]), (["scope-2"], "done", ["run_agent"])])

    def test_a_part_whose_files_an_earlier_call_wrote_is_told_so_as_a_fact_and_what_its_work_then_is(self):
        # The workspace of the second part's call holds a file at the path of its part's original file: its
        # brief says how many such files there are, and that its work is to check them against the original and
        # write what is missing or wrong. Nothing judges them: a stand-in is told in the same words as the code.
        note = prompts.text("author.scope.part_rule.present")
        for flag, there in ((None, None), ("whole", 1), ("stub-empty", 1), ("moved", None)):
            with self.subTest(flag):
                self.setUp()
                self.first_part(flag)
                self.walk_one()
                first, second = self.calls()
                self.assertIsNone(first["present"])  # the first part starts in an empty workspace
                self.assertEqual(second["present"], there and {"files": there, "of": 1, "note": note})
                self.assertEqual("extra.py" in second["found"], bool(there))
        for said in ("already have a file at the same path", "check what is there against", "missing or wrong",
                     "Nothing has judged"):
            self.assertIn(said, note)

    def test_each_parts_author_is_told_which_original_files_are_its_part_and_that_the_rest_is_another_calls(self):
        self.first_part()
        self.walk_one()  # the call for the second part
        first, second = self.calls()
        # Both are lent the whole group's files: a part is written against the others.
        self.assertEqual((first["lent"], second["lent"]), (["core.py", "extra.py"], ["core.py", "extra.py"]))
        self.assertEqual([{key: call["part"][key] for key in ("part", "parts", "files")} for call in (first, second)],
                         [{"part": 1, "parts": 2, "files": ["core.py"]}, {"part": 2, "parts": 2, "files": ["extra.py"]}])
        for call in (first, second):
            self.assertIn("the original files that .nanolize-rewrite/reference.json names under part", call["rule"])
            self.assertIn("the calls for the other parts write what those implement", call["rule"])
        # A repair or a review that a controller calls for a part's scope is for the scope's capabilities, in
        # whichever file: it reads the rule of any call for capabilities, and its index divides nothing. Before,
        # it read that what the other parts' files implement was not its to write.
        self.assertEqual(self.call("save_candidate", reason="The second part")["outcome"], "done")
        for role in ("repair", "reviewer"):
            self.assertIn(self.call("run_agent", role=role, scope="scope-2")["outcome"], ("completed", "rejected"))
        for call in self.calls()[2:]:
            self.assertEqual((call["scope"], call["rule"], call["part"], call["lent"], call["present"]),
                             ("scope-2", prompts.text("author.scope.rule"), None, ["core.py", "extra.py"], None))

    def test_a_part_shares_its_layer_with_another_scope_whatever_an_earlier_call_wrote(self):
        # Parallel mode: the second part and a third scope build on the first part alone, so they are one split,
        # also when the first part's author wrote the second part's file. Each request's workspace starts from
        # the candidate, so the second part's author finds that file there and is told so.
        for flag in ("whole", None):
            with self.subTest(flag):
                self.setUp()
                self.first_part(flag, shape=[*PARTS, OTHER])
                self.assertEqual(short(self.step()), ("split", ["scope-2", "scope-3"]))
                split = self.walk_one()
                self.assertEqual([entry["status"] for entry in split["requests"]], ["completed"] * 2)
                self.assertNotIn("written_parts", split)
                self.assertNotIn("written_parts", split["merge"])
                told = {call["scope"]: call for entry in split["requests"] for call in self.calls(
                    self.job_dir / "implementation-workspaces" / entry["workspace_id"] / "authoring")}
                self.assertEqual(sorted(told), ["scope-2", "scope-3"])
                self.assertEqual(bool(told["scope-2"]["present"]), flag == "whole")
                self.assertIsNone(told["scope-3"]["present"])  # no part of a larger group
                if flag is None:
                    self.assertEqual(split["outcome"], "done")
                    self.assertEqual(advice._authored(read_state(self.on))["written"], {"scope-1", "scope-2", "scope-3"})
                    self.assertEqual(short(self.step()), "compare_behavior")
                else:
                    # This author found its file as the original has it and changed nothing. What a split does with
                    # a request whose author changed no file is the split's own rule, as it was: its drafts are not
                    # saved, and the mainline writes that request again by itself.
                    self.assertIn("changed no file", split["requests"][0]["not_saved"])
                    self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))


class HelperTests(unittest.TestCase):
    def test_a_layer_of_more_than_twenty_is_cut_in_groups_as_even_as_they_can_be(self):
        def sizes(count):
            return [len(group) for group in advice._groups(list(range(count)))]
        self.assertEqual([sizes(count) for count in (0, 1, 2, 20, 21, 25, 40, 41)],
                         [[], [1], [2], [20], [11, 10], [13, 12], [20, 20], [14, 14, 13]])
        self.assertEqual([item for group in advice._groups(list(range(41))) for item in group], list(range(41)))

    def test_the_mode_is_off_by_default_and_a_controller_jobs_alone(self):
        controlled = {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller"}}
        self.assertFalse(advice._parallel(tools.state("frozen", 0, config=controlled)))
        for setting, on in ((None, False), ({}, False), (OFF, False), ({"enabled": True}, True), (ON, True),
                            ({"enabled": "yes"}, False)):
            config = mode(controlled, setting)
            self.assertEqual(advice._parallel(tools.state("frozen", 0, config=config)), on, setting)
        fixed_job = {**controlled, "strategy": {"name": "fixed", "parallel": ON}}
        self.assertFalse(advice._parallel(tools.state("frozen", 0, config=fixed_job)))
        # What normalize_policy keeps: the mode switched on, whole; one left off is not kept at all.
        policy = controller.normalize_policy({"runner_argv": ["agent"], "parallel": {"enabled": True}})
        self.assertEqual(policy["parallel"], ON)
        self.assertTrue(advice._parallel(tools.state("frozen", 0, config={**controlled, "strategy": {
            "name": "controller", **policy}})))
        self.assertNotIn("parallel", controller.normalize_policy({"runner_argv": ["agent"], "parallel": OFF}))

    def test_a_request_is_what_run_agent_takes_and_a_split_names_its_requests_from_one(self):
        self.assertEqual(advice._request({}), {"role": "implement"})
        self.assertEqual(advice._request({"role": "repair", "scope": "scope-2", "capabilities": ["extra"],
                                          "issue_ids": ["verification-x"], "instructions": None}),
                         {"role": "repair", "scope": "scope-2", "issue_ids": ["verification-x"]})
        self.assertEqual(advice._request({"capabilities": ["core"], "instructions": "Keep it short"}),
                         {"role": "implement", "capabilities": ["core"], "instructions": "Keep it short"})
        # rerun and the requests' entries name request numbers from 1: written again are those that lost a path
        # and those whose drafts were not saved, as indexes of the split's requests.
        saved = [{"request": number, "candidate_id": "candidate-" + str(number)} for number in (1, 2, 3)]
        self.assertEqual(advice._again({"rerun": [3, 0, 3, 4, -1, "1", True], "requests": saved}, 3), [2])
        self.assertEqual(advice._again({"rerun": [], "requests": [*saved[:1], {"request": 2, "candidate_id": None},
                                                                    saved[2]]}, 3), [1])
        self.assertEqual(advice._again({}, 3), [])

    def test_a_scope_is_written_once_a_save_takes_the_drafts_its_call_left(self):
        """advice._authored on journal lines: a save takes the drafts of every author call since the last one (a call
        works on the drafts no save took yet), and a refused call leaves them as the calls before it made them. Before,
        a save took only the newest call's scope: two calls for scopes saved together, or a call for a scope followed by
        a refused one, left a scope the candidate holds to be written again."""
        def op(tool, outcome="completed", status="ok", **params):
            return {"tool": tool, "status": status, "outcome": outcome, "params": params}

        def walked(*ops):
            return advice._authored(SimpleNamespace(history=ops, job_dir=Path("/nonexistent")))
        one, two, saved = op("run_agent", scope="scope-1"), op("run_agent", scope="scope-2"), op("save_candidate", "done")
        self.assertEqual(walked(one, two, saved)["written"], {"scope-1", "scope-2"})
        self.assertEqual(walked(one, op("run_agent", "rejected", scope="scope-2"), saved)["written"], {"scope-1"})
        self.assertEqual(walked(one, op("run_agent", role="repair"), saved)["written"], {"scope-1"})
        # Nothing a refused save took, nor drafts another call put back before the save; a workspace's call (whose
        # author writes elsewhere) leaves the job's own drafts waiting.
        for between in (op("save_candidate", "rejected"), op("restore_candidate", "done")):
            self.assertEqual(walked(one, between, saved)["written"], set(), between["tool"])
        self.assertEqual(walked(one, op("run_workspace_agents", "done"), saved)["written"], {"scope-1"})
        # A call that ended without a result counts for a save right after it only: its line cannot say whether its
        # author started, and one that never did left nothing for the next call's save.
        stopped = op("run_agent", "stopped", "stopped", scope="scope-1")
        self.assertEqual(walked(stopped, saved)["written"], {"scope-1"})
        self.assertEqual(walked(stopped, two, saved)["written"], {"scope-2"})

    def test_a_request_written_again_whose_call_or_save_was_refused_is_retried_and_an_empty_group_is_named(self):
        def op(tool, outcome="completed", status="ok", **fields):
            return {"tool": tool, "status": status, "outcome": outcome, **fields}

        def walked(*ops):
            return advice._authored(SimpleNamespace(history=ops, job_dir=Path("/nonexistent")))
        requests = [{"role": "repair", "scope": "scope-" + str(number), "issue_ids": ["i-" + str(number)]}
                    for number in (1, 2, 3)]
        split = op("run_parallel_agents", "partial", params={"group": "split", "requests": requests}, result={
            "candidate_id": "candidate-4", "rerun": [2, 3], "requests": [
                {"request": number, "status": "completed", "candidate_id": "candidate-" + str(number)}
                for number in (1, 2, 3)]})
        again, saved = op("run_agent", params=requests[1]), op("save_candidate", "done")
        self.assertEqual({key: walked(split)[key] for key in ("reruns", "retry")}, {"reruns": requests[1:], "retry": False})
        self.assertEqual(walked(split, op("run_agent", "rejected", params=requests[1]))["retry"], True)
        self.assertEqual(walked(split, again, op("save_candidate", "rejected"))["retry"], True)
        self.assertEqual({key: walked(split, again, saved)[key] for key in ("reruns", "retry")},
                         {"reruns": requests[2:], "retry": False})
        self.assertEqual(walked(split, op("run_agent", "rejected", params=requests[1]), again)["retry"], False)
        self.assertEqual(walked(split, op("run_agent", "rejected", params={"role": "repair"}))["retry"], False)
        # A request written again by a call of its role and scope (else capabilities) whatever its instructions or issue
        # ids, as the run page tells one (run_flow.reruns, decision 65): the guide has the controller name the paths a
        # request lost. A request that names neither is the same only as it was.
        own = op("run_agent", params={**requests[1], "instructions": "Write shared.py too", "issue_ids": ["i-9"]})
        self.assertEqual(walked(split, own, saved)["reruns"], requests[2:])
        self.assertEqual(walked(split, op("run_agent", params={"role": "implement", "scope": "scope-2"}))["reruns"], [])
        self.assertTrue(advice._same({"role": "repair", "capabilities": ["b", "a"]},
                                     {"role": "repair", "capabilities": ["a", "b"], "instructions": "x"}))
        self.assertFalse(advice._same({"role": "repair", "issue_ids": ["i-1"]}, {"role": "repair", "issue_ids": ["i-2"]}))
        self.assertFalse(advice._same({"role": "repair"}, {"role": "repair", "instructions": "x"}))
        # The controller may write them again in any order: the one it wrote comes first (the one retried when it is
        # refused), and a save takes every one its calls wrote again; a call that writes none of them ends them.
        third = op("run_agent", params={**requests[2], "instructions": "Write shared.py too"})
        self.assertEqual(walked(split, third, saved)["reruns"], [requests[1]])
        self.assertEqual({key: walked(split, op("run_agent", "rejected", params=requests[2]))[key]
                          for key in ("reruns", "retry")}, {"reruns": [requests[2], requests[1]], "retry": True})
        self.assertEqual({key: walked(split, third, op("save_candidate", "rejected"))[key] for key in ("reruns", "retry")},
                         {"reruns": [requests[2], requests[1]], "retry": True})
        self.assertEqual(walked(split, third, again, saved)["reruns"], [])
        self.assertEqual(walked(split, op("run_agent", params={"role": "repair", "scope": "scope-9"}))["reruns"], [])
        # empty: the newest author call is a group that saved nothing.
        nothing = op("run_parallel_agents", "no_candidate", params={"group": "split", "requests": requests},
                     result={"candidate_id": None, "requests": []})
        self.assertEqual([walked(*ops)["empty"] for ops in ((nothing,), (nothing, op("compare_behavior", "regressed")),
                                                             (nothing, op("run_agent", params={"role": "repair"})),
                                                             (split,))], [True, True, False, False])


class LayerTests(Job, unittest.TestCase):
    def test_one_scope_is_todays_first_implementation(self):
        self.begin(scoped(()))
        self.assertEqual(self.step(), Step("run_agent", {"role": "implement"}, caller=fixed.CALLER))
        self.assertEqual(self.walk(), [("run_agent", "implement", None), *TODAY[1:]])

    def test_two_scopes_that_build_on_no_other_are_one_split(self):
        self.begin(scoped((), ()))
        chosen = self.step()
        self.assertEqual(chosen, Step("run_parallel_agents", {
            "group": "split", "requests": [{"role": "implement", "scope": "scope-1"},
                                           {"role": "implement", "scope": "scope-2"}],
            "reason": "The first implementation by scope, layer 1 of 1: its scopes written at the same time"},
            caller=fixed.CALLER))
        self.assertEqual(advice.mainline(read_state(self.on))[1], "initial")  # what a delegation reads: no decision
        # The same state without the mode is the same split: the layers of a first implementation are every
        # controller job's (job_tools.layering). Before: one author call for the whole selection.
        for config in self.off:
            self.assertEqual(self.step(config), chosen)
            self.assertEqual(job_tools.layering(config), job_tools.LAYERS)
        self.todays()
        # The split runs without the mode (the tool waives its requirement for a layer), as one author call.
        self.assertEqual(self.walk(self.off[0]), [("split", ["scope-1", "scope-2"]), *TODAY[2:]])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], split["mode"], split["rerun"], [entry["status"] for entry in split["requests"]]),
                         ("done", "initial", [], ["completed", "completed"]))
        self.assertEqual(self.counted(), (1, 1))

    def test_after_the_split_the_comparison_follows_and_the_group_is_one_author_call(self):
        self.begin(scoped((), ()))
        self.assertEqual(self.walk(), [("split", ["scope-1", "scope-2"]), "compare_behavior", "select_candidate",
                                       "deliver"])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], split["mode"], split["rerun"], [entry["status"] for entry in split["requests"]]),
                         ("done", "initial", [], ["completed", "completed"]))
        self.assertEqual(self.counted(), (1, 1))
        made = {item["id"]: (item["made"]["by"], item["made"]["mode"])
                for item in ledger.candidates(read_state(self.on))}
        self.assertEqual(made[split["candidate_id"]], ("merge", "initial"))
        self.assertEqual(sorted(made.values()), [("merge", "initial"), ("workspace", "initial"), ("workspace", "initial")])

    def test_a_chain_is_written_one_scope_after_the_other(self):
        self.begin(scoped((), (1,)))
        self.assertEqual(self.walk(), [*implement("scope-1", "scope-2"), *TODAY[2:]])
        # Each author was told its scope, and the second started from what the first wrote (its save).
        briefs = [json.loads((self.job_dir / "authoring/.nanolize-rewrite" / ("seen-%d.json" % n)).read_text())
                  ["scope_brief"]["scope"] for n in (1, 2)]
        self.assertEqual(briefs, ["scope-1", "scope-2"])
        self.assertEqual(self.counted(), (2, 2))

    def test_a_diamond_splits_its_middle_layer(self):
        self.begin(scoped((), (1,), (1,), (2, 3)))
        self.assertEqual(self.walk(), [*implement("scope-1"), ("split", ["scope-2", "scope-3"]), *implement("scope-4"),
                                       *TODAY[2:]])
        self.assertEqual([entry["scope"] for entry in self.groups()[0]["requests"]], ["scope-2", "scope-3"])
        self.assertEqual(self.counted(), (3, 3))

    def test_the_same_states_without_the_mode_are_written_in_the_same_layers(self):
        # Before (test_the_same_states_without_the_mode_take_todays_steps): without the mode one author call wrote
        # the whole selection. No controller round comes before the first comparison now, so the mainline cuts the
        # selection into its scopes in every controller job.
        self.begin(scoped((), (1,), (1,), (2, 3)))
        for config in self.off:
            self.assertEqual(self.step(config), Step("run_agent", {"role": "implement", "scope": "scope-1"},
                                                     caller=fixed.CALLER))
        self.todays(layers=3)  # scope-1, the split of scope-2 and scope-3, scope-4
        self.assertEqual(self.walk(self.off[0]), [*implement("scope-1"), ("split", ["scope-2", "scope-3"]),
                                                  *implement("scope-4"), *TODAY[2:]])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], split["mode"], split["base"], [entry["scope"] for entry in split["requests"]]),
                         ("done", "initial", "candidate-1", ["scope-2", "scope-3"]))
        self.assertEqual(self.counted(), (3, 3))
        # Only a layer runs without the mode. A repair in one group stays the mode's: the tool is blocked for it,
        # with its own reason (workspaces._layer_call; the delivered job takes no author call, hence the patch).
        state, spec = read_state(self.off[0]), job_tools.lookup("run_parallel_agents")
        layer, repairs = ({"group": "split", "reason": "r", "requests": [{"role": role, "scope": "scope-2"},
                                                                         {"role": role, "scope": "scope-3"}]}
                          for role in ("implement", "repair"))
        with patch.object(workspaces, "authorable", return_value=None):
            self.assertEqual((spec.waived(state, layer), spec.waived(state, repairs)), (True, False))
        self.assertIn("The parallel mode is not on", spec.requires(state))

    def test_more_than_twenty_scopes_in_a_layer_take_several_calls_of_at_most_twenty(self):
        self.begin(scoped(*[()] * 21))
        names = ["scope-" + str(number) for number in range(1, 22)]
        self.assertEqual(self.walk(), [("split", names[:11]), ("split", names[11:]), *TODAY[2:]])
        self.assertEqual(self.counted(), (2, 2))

    def test_the_requests_a_merge_dropped_are_written_again_one_by_one_before_the_next_layer(self):
        self.begin(scoped((), (), (), (1, 2, 3)))
        self.flag("share")  # every author also writes shared.py: the second and the third lose it to the first
        self.assertEqual(self.walk(), [("split", ["scope-1", "scope-2", "scope-3"]),
                                       *implement("scope-2", "scope-3", "scope-4"), *TODAY[2:]])
        (split,) = self.groups()
        # A partial split whose authors all completed is no failure: what it lost is written again.
        self.assertEqual((split["outcome"], split["rerun"], [entry["status"] for entry in split["requests"]]),
                         ("partial", [2, 3], ["completed"] * 3))
        self.assertEqual(self.counted(), (4, 4))

    def test_a_request_the_controller_writes_again_with_other_instructions_is_one_and_the_rest_follow_one_by_one(self):
        # The guide has the controller write a request that lost a path again, naming that path in its instructions.
        # Before, the mainline then dropped the other requests to write again and wrote scope-3 and scope-4 in a new
        # split, where they lost shared.py again; the run page meanwhile marked the controller's call as the rerun.
        self.begin(scoped((), (), (), ()))
        self.flag("share")
        self.walk_one()
        self.assertEqual(self.groups()[0]["rerun"], [2, 3, 4])
        self.assertEqual(self.call("run_agent", scope="scope-2", instructions="good extra")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Request 2 again, with shared.py")["outcome"], "done")
        self.assertEqual(self.walk(), [*implement("scope-3", "scope-4"), *TODAY[2:]])
        self.assertEqual(len(self.groups()), 1)

    def test_the_requests_the_controller_writes_again_out_of_order_leave_the_others_to_be_written_one_by_one(self):
        # The guide has the controller write a request a merge dropped again, and the run page marks such a call as that
        # request written again whichever it is (run_flow.reruns). Before, a call for any request but the first ended
        # the reruns: here scope-2 and scope-4 were written in a new split, where scope-4 lost shared.py again (and a
        # repair split's other requests were never written again).
        self.begin(scoped((), (), (), ()))
        self.flag("share")
        self.walk_one()
        (split,) = [op for op in read_state(self.on).history if op["tool"] == "run_parallel_agents"]
        self.assertEqual(split["result"]["rerun"], [2, 3, 4])
        self.assertEqual(self.call("run_agent", scope="scope-3", instructions="good extra")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Request 3 again, with shared.py")["outcome"], "done")
        self.assertEqual([(item["request"], item["tool"]) for item in run_flow.reruns(read_state(self.on).history)],
                         [(3, "run_agent")])
        self.assertEqual(self.walk(), [*implement("scope-2", "scope-4"), *TODAY[2:]])
        self.assertEqual(len(self.groups()), 1)

    def test_a_rerun_waits_for_its_save_and_a_refused_one_is_made_again(self):
        self.begin(scoped((), (), (1, 2)))
        self.flag("share")
        self.assertEqual(short(self.step()), ("split", ["scope-1", "scope-2"]))
        self.walk_one()
        self.assertEqual(self.step(), Step("run_agent", {"role": "implement", "scope": "scope-2"}, caller=fixed.CALLER))
        self.assertEqual(advice.mainline(read_state(self.on))[1], "verify")  # no decision: a delegation takes it
        self.flag("refuse", "scope-2")
        self.assertEqual(self.walk_one()["outcome"], "rejected")  # the runner wrote nothing: no drafts to save
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))
        self.assertEqual(self.walk_one()["outcome"], "completed")
        self.assertEqual(self.step().tool, "save_candidate")
        self.walk_one()
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-3"))

    def test_a_request_whose_drafts_were_not_saved_is_written_again_by_itself(self):
        self.begin(scoped((), (1,), (1,), (2, 3)))
        self.flag("same", "scope-3")  # its author changes no file of the split's base
        self.assertEqual(self.walk(), [*implement("scope-1"), ("split", ["scope-2", "scope-3"]),
                                       *implement("scope-3", "scope-4"), *TODAY[2:]])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], split["rerun"], [entry["candidate_id"] is None for entry in split["requests"]]),
                         ("partial", [], [False, True]))
        self.assertIn("changed no file", split["requests"][1]["not_saved"])

    def test_a_layer_whose_save_was_stopped_counts_once_the_save_is_made_again(self):
        self.begin(scoped((), (1,)))
        self.walk_one()
        from nanolize import rewrite
        with patch.object(rewrite, "integrate", side_effect=execution.JobStopped("The owner stopped the job")):
            with self.assertRaises(execution.JobStopped):
                self.walk_one()
        self.assertEqual(self.walk(), ["save_candidate", *implement("scope-2"), *TODAY[2:]])

    def test_the_jobs_own_partition_takes_the_layers_scopes_layers_gives(self):
        self.begin()  # core and extra a scope each: extra builds on core (scopes.partition's after)
        found = scopes.partition(execution._read(self.job_dir / "plan.json"))
        self.assertEqual([(scope["capabilities"], scope["after"]) for scope in found],
                         [(["core"], []), (["extra"], ["scope-1"])])
        self.assertEqual(scopes.layers(found), [["scope-1"], ["scope-2"]])
        self.assertEqual(self.walk(), [*implement("scope-1", "scope-2"), *TODAY[2:]])

    def test_a_layer_whose_author_failed_ends_the_layers_and_what_was_saved_is_compared(self):
        # The owner's decision 58: as the fixed pipeline's scope-by-scope call ends at a failed session (before: the
        # next layer was written on top of it).
        self.begin(scoped((), (1,)))
        self.flag("fail", "scope-1")
        called = self.walk_one()
        self.assertEqual((called["outcome"], called["exit_code"]), ("failed", 7))
        self.assertEqual(self.walk(), ["save_candidate", *TODAY[2:]])
        self.assertEqual([op["params"].get("scope") for op in read_state(self.on).history if op["tool"] == "run_agent"],
                         ["scope-1"])

    def test_a_group_one_of_whose_authors_failed_ends_the_layers(self):
        self.begin(scoped((), (1,), (1,), (2, 3)))
        self.flag("fail", "scope-3")
        self.assertEqual(self.walk(), [*implement("scope-1"), ("split", ["scope-2", "scope-3"]), *TODAY[2:]])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], [(entry["status"], entry["exit_code"]) for entry in split["requests"]]),
                         ("partial", [("completed", 0), ("failed", 7)]))

    def test_a_rerun_whose_author_failed_ends_the_reruns_and_the_layers(self):
        self.begin(scoped((), (), (), (1, 2, 3)))
        self.flag("share")
        self.walk_one()
        self.assertEqual(self.groups()[0]["rerun"], [2, 3])
        self.flag("fail", "scope-2")
        self.assertEqual(self.walk(), [*implement("scope-2"), *TODAY[2:]])

    def test_a_refused_layer_is_written_again(self):
        self.begin(scoped((), (1,)))
        self.flag("refuse", "scope-1")
        self.assertEqual(self.walk_one()["outcome"], "rejected")
        self.assertEqual(advice.advise(read_state(self.on))["next"]["action"], "initial")
        self.assertEqual(self.walk(), [*implement("scope-1", "scope-2"), *TODAY[2:]])

    def test_an_attempt_limit_that_cannot_pay_for_every_layer_keeps_one_call_for_the_selection(self):
        self.begin(scoped((), (1,)), max_attempts=1)
        self.assertEqual(self.walk(), [("run_agent", "implement", None), *TODAY[1:]])

    def test_an_attempt_limit_that_pays_for_every_layer_writes_them(self):
        self.begin(scoped((), (1,)), max_attempts=2)
        self.assertEqual(self.walk(), [*implement("scope-1", "scope-2"), *TODAY[2:]])

    def test_when_no_author_call_can_start_what_was_written_is_verified(self):
        self.begin(scoped((), (1,)))
        for _ in range(2):  # scope-1 and its save
            self.walk_one()
        with patch.object(execution, "_author_time_left", return_value=False):
            self.assertEqual(self.step(), Step("compare_behavior", caller=fixed.CALLER))
        with patch.object(execution, "_tokens_left", return_value=False):
            self.assertEqual(self.step(), Step("compare_behavior", caller=fixed.CALLER))
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))

    def test_another_author_call_ends_the_layers_and_a_controllers_own_scope_is_one_of_them(self):
        self.begin(scoped((), (1,)))
        # A controller's calls of the same form: the mainline writes the scope still missing, then compares.
        self.call("run_agent", scope="scope-2")
        self.assertEqual(self.step().tool, "save_candidate")
        self.walk_one()
        self.assertEqual(self.walk(), [*implement("scope-1"), *TODAY[2:]])

    def test_a_call_for_the_whole_selection_ends_the_layers(self):
        self.begin(scoped((), (1,)))
        self.call("run_agent")
        self.walk_one()
        self.assertEqual(self.step(), Step("compare_behavior", caller=fixed.CALLER))

    def killed_layer(self):
        """Run the first layer's split until its merge is sealed, then kill its worker before the group's line, and
        resume: the line says nothing of what the group did (interrupted); the merge's record names the group."""
        chosen = self.step()
        self.assertEqual(short(chosen), ("split", ["scope-1", "scope-2"]))
        killed(self, self.on, chosen.tool, chosen.params, caller=chosen.caller)
        state = read_state(self.on)
        (line,) = [op for op in state.history if op["tool"] == "run_parallel_agents"]
        merged = next(record for record in ledger.candidates(state) if record["made"]["by"] == "merge")
        self.assertEqual((line["status"], ledger.candidate(state)), ("interrupted", merged["id"]))
        self.assertEqual(merged["made"]["group"]["operation"], line["id"])
        return state

    def test_a_layer_whose_worker_died_after_its_merge_is_read_from_the_merges_record(self):
        # The coordinator's D4. Before, the mainline wrote the same layer again (one more author attempt); its authors
        # then changed nothing of the merged candidate (no_candidate), which ended the layers: scope-3 was never written.
        self.begin(scoped((), (), (1, 2)), max_attempts=4)
        state = self.killed_layer()
        self.assertEqual(advice._authored(state)["written"], {"scope-1", "scope-2"})
        self.assertEqual(self.walk(), [*implement("scope-3"), *TODAY[2:]])
        self.assertEqual(self.counted(), (2, 2))

    def test_a_request_that_lost_a_path_in_a_merge_whose_line_was_lost_is_written_again(self):
        # The requests that lost a path follow from the versions' records, as the merge took them.
        self.begin(scoped((), (), (1, 2)))
        self.flag("share")
        state = self.killed_layer()
        self.assertEqual({key: advice._authored(state)[key] for key in ("written", "reruns")},
                         {"written": {"scope-1"}, "reruns": [{"role": "implement", "scope": "scope-2"}]})
        self.assertEqual(self.walk(), [*implement("scope-2", "scope-3"), *TODAY[2:]])

    def test_a_failed_author_of_a_merge_whose_line_was_lost_ends_the_layers(self):
        # Each session's status is its workspace's record's (decision 58: what was merged is compared as it is).
        self.begin(scoped((), (), (1, 2)))
        self.flag("fail", "scope-2")
        state = self.killed_layer()
        self.assertFalse(advice._authored(state)["layered"])
        self.assertEqual(self.walk(), TODAY[2:])

    def test_a_scope_whose_save_was_sealed_before_its_worker_died_is_written(self):
        # As for a split's merge (D4, decision 72): a save seals its candidate before its line, and a worker killed in
        # between leaves the line interrupted. Before, the mainline took the scope as unwritten and wrote it again (one
        # more author attempt on a candidate that holds it), and a rerun likewise; the job without the mode verifies.
        self.begin(scoped((), (1,)))
        self.walk_one()
        chosen = self.step()
        self.assertEqual(chosen.tool, "save_candidate")
        killed(self, self.on, chosen.tool, chosen.params, caller=chosen.caller)
        state = read_state(self.on)
        self.assertEqual(([op["status"] for op in state.history if op["tool"] == "save_candidate"],
                          ledger.candidate(state)), (["interrupted"], "candidate-1"))
        self.assertEqual(advice._sealed_saves(state), {len(state.history) - 1: "candidate-1"})
        self.assertEqual(advice._authored(state)["written"], {"scope-1"})
        self.assertEqual(self.walk(), [*implement("scope-2"), *TODAY[2:]])
        self.assertEqual(self.counted(), (2, 2))

    def test_a_rerun_whose_save_was_sealed_before_its_worker_died_is_not_written_again(self):
        self.begin(scoped((), (), (1, 2)))
        self.flag("share")
        self.walk_one()
        self.assertEqual(self.groups()[0]["rerun"], [2])
        self.assertEqual(short(self.step()), ("run_agent", "implement", "scope-2"))
        self.walk_one()
        chosen = self.step()
        self.assertEqual(chosen.tool, "save_candidate")
        killed(self, self.on, chosen.tool, chosen.params, caller=chosen.caller)
        self.assertEqual({key: advice._authored(read_state(self.on))[key] for key in ("written", "reruns")},
                         {"written": {"scope-1", "scope-2"}, "reruns": []})
        self.assertEqual(self.walk(), [*implement("scope-3"), *TODAY[2:]])
        self.assertEqual(self.counted(), (3, 3))

    def test_a_save_that_sealed_nothing_before_its_worker_died_is_made_again(self):
        # The save stopped before its checkpoint (recovery undoes it): no candidate is sealed, and the drafts wait for
        # the save that is made again.
        self.begin(scoped((), (1,)))
        self.walk_one()
        from nanolize import rewrite
        original = job_tools._append

        def append(job_dir, entry):
            if entry.get("kind") == "op" and entry.get("tool") == "save_candidate":
                raise Crash("killed before the op line")
            return original(job_dir, entry)
        with patch.object(rewrite, "integrate", side_effect=Crash("killed before the seal")), \
                patch.object(job_tools, "_append", append), self.assertRaises(Crash):
            invoke(self.on, "save_candidate", {"reason": "The scope"}, caller=fixed.CALLER)
        execution._recover_checkpoint(self.on)
        begin_session(self.job_dir, "resume")
        state = read_state(self.on)
        self.assertEqual((advice._sealed_saves(state), ledger.candidate(state)), ({}, None))
        self.assertEqual(self.walk(), ["save_candidate", *implement("scope-2"), *TODAY[2:]])

    def test_a_split_from_an_earlier_candidate_holds_what_that_one_held_and_the_rest_is_written(self):
        # The controller builds a split on an earlier candidate (base): base's files go back to the drafts first, as a
        # restore puts them, so the split's candidate holds what base held and what the split wrote, never what a later
        # candidate added. Before, the mainline counted every scope written since: here it compared and delivered a
        # candidate without scope_2.py, which no check of the fixture reads.
        self.begin(scoped((), (), (), ()))
        for name in ("scope-1", "scope-2"):
            self.assertEqual(self.call("run_agent", scope=name)["outcome"], "completed")
            self.assertEqual(self.call("save_candidate", reason=name)["outcome"], "done")
        group = self.call("run_parallel_agents", group="split", base="candidate-1", reason="From the first candidate",
                          requests=[{"scope": "scope-3"}, {"scope": "scope-4"}])
        self.assertEqual((group["outcome"], group["base"]), ("done", "candidate-1"))
        files = next(record for record in ledger.candidates(read_state(self.on))
                     if record["id"] == group["candidate_id"])["archive"]["files"]
        self.assertNotIn("scope_2.py", files)
        self.assertEqual(advice._authored(read_state(self.on))["written"], {"scope-1", "scope-3", "scope-4"})
        self.assertEqual(self.walk(), [*implement("scope-2"), *TODAY[2:]])
        state = read_state(self.on)
        delivered = ledger.head(state.progress)["selected"]["id"]
        self.assertIn("scope_2.py", next(record for record in ledger.candidates(state) if record["id"] == delivered)
                      ["archive"]["files"])

    def test_a_controllers_calls_for_scopes_saved_together_each_count(self):
        # docs/job-tools.md: a scope counts once a candidate holds it. Before, the save counted only the newest call's
        # scope: scope-1, which the candidate holds, was written again.
        self.begin(scoped((), ()))
        for name in ("scope-1", "scope-2"):
            self.assertEqual(self.call("run_agent", scope=name)["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Both scopes")["outcome"], "done")
        self.assertEqual(self.step(), Step("compare_behavior", caller=fixed.CALLER))

    def test_a_refused_call_leaves_the_scope_of_the_call_before_it_to_the_save(self):
        # A refused call puts back the drafts the call before it left: the save holds scope-1, and only scope-2 is
        # written again (before: both, in a split).
        self.begin(scoped((), ()))
        self.assertEqual(self.call("run_agent", scope="scope-1")["outcome"], "completed")
        self.flag("refuse", "scope-2")
        self.assertEqual(self.call("run_agent", scope="scope-2")["outcome"], "rejected")
        self.assertEqual(self.call("save_candidate", reason="The first scope")["outcome"], "done")
        self.assertEqual(self.step(), Step("run_agent", {"role": "implement", "scope": "scope-2"}, caller=fixed.CALLER))
        self.assertEqual(self.walk(), [*implement("scope-2"), *TODAY[2:]])


class GroupTests(Job, unittest.TestCase):
    """The mainline of the mode as its owner switches it on (``layers`` false): the scopes of a first implementation
    in the one group or two that end soonest (scopes.ways), whatever they build on."""

    MODE = {"parallel": {"enabled": True, "widen": False}}

    def test_a_chain_of_scopes_is_one_group_and_without_the_mode_it_is_written_by_layer(self):
        # Before, the mode's mainline wrote by layer too: this chain was two author calls, one after the other.
        self.begin(scoped((), (1,), (2,)), policy=self.MODE)
        names = ["scope-1", "scope-2", "scope-3"]
        self.assertEqual(self.step(), Step("run_parallel_agents", {
            "group": "split", "requests": [{"role": "implement", "scope": name} for name in names],
            "reason": "The first implementation by scope, group 1 of 1: its scopes written at the same time, whatever "
                      "they build on"}, caller=fixed.CALLER))
        state = read_state(self.on)
        self.assertEqual((advice._by_layer(state), advice._waves(state, advice._partition(state))), (False, [names]))
        for config in self.off:  # the layers are every other controller job's
            self.assertEqual(self.step(config), Step("run_agent", {"role": "implement", "scope": "scope-1"},
                                                     caller=fixed.CALLER))
        self.assertEqual(self.walk(), [("split", names), *TODAY[2:]])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], [entry["status"] for entry in split["requests"]]), ("done", ["completed"] * 3))
        self.assertEqual(self.counted(), (1, 1))

    def test_more_scopes_than_authors_are_two_groups_where_two_take_no_longer(self):
        # Two authors at a time for four scopes in a chain: the first two layers, then the others, each group
        # once the one before it is saved. The second group's authors find what the first wrote.
        self.begin(scoped((), (1,), (2,), (3,)), policy={"parallel": {**self.MODE["parallel"], "max_agents": 2}})
        self.assertEqual(self.walk(), [("split", ["scope-1", "scope-2"]), ("split", ["scope-3", "scope-4"]), *TODAY[2:]])
        self.assertEqual([group["base"] for group in self.groups()][1], self.groups()[0]["candidate_id"])
        self.assertEqual(self.counted(), (2, 2))

    def test_an_attempt_limit_is_held_against_the_calls_of_the_groups_and_not_of_the_layers(self):
        # A chain of four scopes and two authors at a time: four layers, which the mainline of the mode writes
        # in two groups, so in two author calls, and the owner's limit of two pays for them. Before, no job of
        # these tests had the mode's default together with an attempt limit (LayerTests' two keep the layers), so
        # nothing noticed a limit held against the layers' calls, four here, which leaves the whole selection to
        # one call.
        self.begin(scoped((), (1,), (2,), (3,)), policy={"parallel": {**self.MODE["parallel"], "max_agents": 2}},
                   max_attempts=2)
        whole = Step("run_agent", {"role": "implement"}, caller=fixed.CALLER)
        self.assertEqual(short(self.step()), ("split", ["scope-1", "scope-2"]))
        # A limit that cannot pay for the two groups keeps one call for the selection, as it does for layers.
        self.assertEqual(self.step({**self.on, "max_attempts": 1}), whole)
        # The same limit of two where the layers are what is written (the owner keeps them, or the mode is off)
        # cannot pay for their four calls, and one of four can.
        for config in (mode(self.on, {**self.on["strategy"]["parallel"], "layers": True}), *self.off):
            self.assertEqual(self.step(config), whole)
            self.assertEqual(short(self.step({**config, "max_attempts": 3})), ("run_agent", "implement", None))
            self.assertEqual(short(self.step({**config, "max_attempts": 4})), ("run_agent", "implement", "scope-1"))
        self.assertEqual(self.walk(), [("split", ["scope-1", "scope-2"]), ("split", ["scope-3", "scope-4"]), *TODAY[2:]])
        self.assertEqual(self.counted(), (2, 2))


class RepairTests(Job, unittest.TestCase):
    """The job's own partition: core in scope-1 and extra in scope-2, each with a check of its own."""

    def regress(self, instructions):
        self.begin()
        self.assertEqual([scope["capabilities"] for scope in scopes.partition(execution._read(self.job_dir / "plan.json"))],
                         [["core"], ["extra"]])
        self.assertEqual(self.call("run_agent", instructions=instructions)["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="The first implementation")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        state = read_state(self.on)
        self.assertEqual(advice.advise(state)["next"]["action"], "behavior_repair")
        return {tuple(issue["capabilities"]): issue["id"] for issue in controller_memory.feedback(self.on, state)["issues"]
                if issue["status"] == "unresolved"}

    def test_failures_in_two_scopes_are_repaired_in_one_split(self):
        failing = self.regress("bad")  # core is wrong and extra is missing: both checks fail
        self.assertEqual(set(failing), {("core",), ("extra",)})
        self.assertEqual(self.step(), Step("run_parallel_agents", {
            "group": "split", "requests": [{"role": "repair", "scope": "scope-1", "issue_ids": [failing[("core",)]]},
                                           {"role": "repair", "scope": "scope-2", "issue_ids": [failing[("extra",)]]}],
            "reason": "The repair of each scope's failures at the same time"}, caller=fixed.CALLER))
        # A repair is the controller's decision: a delegation stops before it (controller.DECISIONS).
        self.assertEqual(advice.mainline(read_state(self.on))[1], "behavior_repair")
        for config in self.off:
            self.assertEqual(self.step(config), Step("run_agent", {"role": "repair"}, caller=fixed.CALLER))
        taken = self.walk()
        self.assertEqual(taken[0], ("split", ["scope-1", "scope-2"]))
        self.assertEqual(set(taken[1:-2]), {"compare_behavior"})  # the repair's screen, then the whole comparison
        self.assertEqual(taken[-2:], ["select_candidate", "deliver"])
        (split,) = self.groups()
        self.assertEqual((split["outcome"], split["mode"]), ("done", "behavior_repair"))
        self.assertEqual(self.counted(), (2, 2))

    def test_a_repair_whose_files_the_merge_dropped_is_made_again_as_it_was_asked(self):
        failing = self.regress("bad")
        self.flag("share")
        self.walk_one()
        self.assertEqual(self.groups()[0]["rerun"], [2])
        self.assertEqual(self.step(), Step("run_agent", {"role": "repair", "scope": "scope-2",
                                                         "issue_ids": [failing[("extra",)]]}, caller=fixed.CALLER))
        # A repair written again is a repair: the controller decides it, a delegation stops before it.
        self.assertEqual(advice.advise(read_state(self.on))["next"]["action"], "verify")
        self.assertEqual(advice.mainline(read_state(self.on))[1], "behavior_repair")
        taken = self.walk()
        self.assertEqual(taken[:2], [("run_agent", "repair", "scope-2"), "save_candidate"])
        self.assertEqual(taken[-2:], ["select_candidate", "deliver"])
        seen = json.loads((self.job_dir / "authoring/.nanolize-rewrite/seen-2.json").read_text())
        self.assertEqual(seen["controller_request"]["issue_ids"], [failing[("extra",)]])

    def test_a_repair_written_again_whose_call_was_refused_is_written_again_once_more(self):
        # As an implement request written again is (LayerTests): the advice retries the refused repair, and what it
        # retries is that request. Before: one repair of the whole selection, on the split's unverified candidate.
        failing = self.regress("bad")
        self.flag("share")
        self.walk_one()
        again = Step("run_agent", {"role": "repair", "scope": "scope-2", "issue_ids": [failing[("extra",)]]},
                     caller=fixed.CALLER)
        self.assertEqual(self.step(), again)
        self.flag("refuse", "scope-2")
        self.assertEqual(self.walk_one()["outcome"], "rejected")
        state = read_state(self.on)
        self.assertEqual(advice.advise(state)["next"]["action"], "behavior_repair")
        self.assertEqual(advice.mainline(state), (again, "behavior_repair"))  # a delegation still stops before it
        taken = self.walk()
        self.assertEqual(taken[:2], [("run_agent", "repair", "scope-2"), "save_candidate"])
        self.assertEqual(taken[-2:], ["select_candidate", "deliver"])

    def test_a_repair_split_that_saved_nothing_is_followed_by_the_one_repair_call(self):
        # Every author of the split ends without writing: nothing is saved, nothing merged, and no refusal is on record,
        # so the pause after refusals in a row would never stop another such split (decision 60 ends a first
        # implementation's layers there). Before: the same split again, as long as the job's time and tokens lasted.
        self.regress("bad")
        self.assertEqual(self.step().tool, "run_parallel_agents")
        for name in ("scope-1", "scope-2"):
            self.flag("refuse", name)
        self.assertEqual(self.walk_one()["outcome"], "no_candidate")
        self.assertEqual(read_state(self.on).progress.get("consecutive_rejections", 0), 0)
        self.assertEqual(advice.mainline(read_state(self.on)),
                         (Step("run_agent", {"role": "repair"}, caller=fixed.CALLER), "behavior_repair"))
        taken = self.walk()
        self.assertEqual(taken[:2], [("run_agent", "repair", None), "save_candidate"])
        self.assertEqual(taken[-2:], ["select_candidate", "deliver"])

    def test_the_versions_of_a_speculate_group_are_one_repair_round_in_the_count_of_stalled_rounds(self):
        # controller-tools-design 16.4.6 and the owner's decision 4: a group is one repair round, for the stall count too
        # (docs/job-tools.md: "so stall counting sees one round"). Before, each version restored and verified was a round
        # of its own, the kept one restored again too: a stalled repair and a group whose versions did no better made
        # four, and the advice stopped repairing (repair_stalled) after two rounds of the job's.
        self.regress("bad")  # core is wrong and extra is missing: two checks fail
        self.assertEqual(self.call("run_agent", role="repair", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="A repair that changes nothing")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(advice.advise(read_state(self.on))["stalled_rounds"], 1)
        group = self.call("run_parallel_agents", group="speculate", reason="Two repairs at once", requests=[
            {"role": "repair", "instructions": "bad", "scope": name} for name in ("scope-1", "scope-2")])
        self.assertEqual((group["outcome"], len(group["candidates"])), ("done", 2))
        for version in group["candidates"]:
            self.assertEqual(self.call("restore_candidate", candidate_id=version, reason="This version")["outcome"], "done")
            self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")  # no better
        # The first version again: what was observed on its files counts for it (evidence reuse), no comparison.
        self.assertEqual(self.call("restore_candidate", candidate_id=group["candidates"][0], reason="Keep it")["outcome"],
                         "done")
        state = read_state(self.on)
        advised = advice.advise(state)
        self.assertEqual((state.progress["repair_attempts"], advised["stalled_rounds"], advised["next"]["action"]),
                         (2, 2, "behavior_repair"))
        # The round after it is a round of its own: the third without progress stops the repairs.
        self.assertEqual(self.call("run_agent", role="repair", instructions="bad")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="Another repair that changes nothing")["outcome"], "done")
        advised = advice.advise(read_state(self.on))
        self.assertEqual((advised["stalled_rounds"], advised["next"]["action"], advised["next"]["stop_reason"]),
                         (3, "restore_best", "repair_stalled"))

    def test_failures_in_one_scope_are_todays_repair(self):
        failing = self.regress("bad extra")  # extra is right: only core's check fails
        self.assertEqual(set(failing), {("core",)})
        for config in [self.on, *self.off]:
            self.assertEqual(self.step(config), Step("run_agent", {"role": "repair"}, caller=fixed.CALLER))

    def test_a_failure_of_more_than_one_scope_or_of_none_is_todays_repair(self):
        failing = self.regress("bad")
        issues = controller_memory.feedback(self.on, read_state(self.on))["issues"]
        for capabilities in (["core", "extra"], ["app"]):  # a check of the whole selection; one of no scope's code
            changed = [{**issue, "capabilities": capabilities} if issue["id"] == failing[("core",)] else issue
                       for issue in issues]
            with patch.object(controller_memory, "feedback", return_value={"issues": changed}):
                self.assertEqual(self.step(), Step("run_agent", {"role": "repair"}, caller=fixed.CALLER), capabilities)


class DelegationTests(unittest.TestCase):
    """controller._stopped on the parallel mainline's steps: a delegation takes them and stops before a repair."""
    CONFIG = {"job_dir": "/nonexistent", "job_id": "a" * 32,
              "strategy": controller.normalize_policy({"runner_argv": ["agent"]})}
    LATEST = {"kind": "decision", "session": 1, "outcome": "applied", "seq": 5,
              "result": {"round": 1, "outcome": "applied", "calls": [], "follow": {"until": "verify", "max_steps": 10}}}
    LAYER = Step("run_parallel_agents", {"group": "split", "requests": [{"role": "implement", "scope": "scope-1"},
                                                                         {"role": "implement", "scope": "scope-2"}],
                                         "reason": "r"})

    def stopped(self, ops, default, action):
        state = JobState(self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                         tuple(ops), tuple(ops), 1, (self.LATEST,))
        return controller._stopped(state, self.LATEST, default, action)

    def ran(self, tool, outcome, number=1):
        return {**tools.op(tool, outcome), "ref": {"round": 1, "follow": number}, "seq": 5 + number,
                "caller": controller.CALLER}

    def test_a_delegation_takes_the_layers_and_stops_before_a_repair_split(self):
        self.assertIsNone(self.stopped([], self.LAYER, "initial"))
        for outcome in ("done", "partial"):  # partial: the requests to write again, or the comparison, follow
            self.assertIsNone(self.stopped([self.ran("run_parallel_agents", outcome)],
                                           Step("run_agent", {"role": "implement", "scope": "scope-3"}), "verify"))
        for outcome in ("rejected", "no_candidate"):  # no candidate: the controller is asked
            self.assertEqual(self.stopped([self.ran("run_parallel_agents", outcome)], Step("compare_behavior"),
                                          "verify"), "run_parallel_agents ended " + outcome)
        repair = Step("run_parallel_agents", {"group": "split", "requests": [
            {"role": "repair", "scope": "scope-1", "issue_ids": ["a"]}, {"role": "repair", "scope": "scope-2",
                                                                           "issue_ids": ["b"]}], "reason": "r"})
        self.assertEqual(self.stopped([], repair, "behavior_repair"), "the advice decides behavior_repair")
        # A delegation up to the freeze ends at the seal: the layers are the stage after it, with none between.
        until_freeze = {**self.LATEST, "result": {**self.LATEST["result"], "follow": {"until": "freeze", "max_steps": None}}}
        state = JobState(self.CONFIG, {"phase": "frozen", "attempt": 0}, {"phase": "initial", "author_attempts": 0},
                         (), (), 1, (until_freeze,))
        self.assertEqual(controller._stopped(state, until_freeze, self.LAYER, "initial"),
                         "run_parallel_agents is of stage rewrite, after freeze")
        self.assertEqual(controller.STAGES[:2], ("freeze", "rewrite"))
        self.assertEqual(controller._follow({"until": "tasks", "max_steps": None}),
                         (None, "follow.until is one of freeze, rewrite, verify, deliver"))

    def test_a_split_that_made_its_candidate_is_a_normal_step(self):
        state = tools.state("edited", 1)
        for outcome in ("done", "partial"):
            self.assertTrue(advice.normal(state, tools.op("run_parallel_agents", outcome)), outcome)
        for outcome in ("rejected", "no_candidate", "blocked"):
            self.assertFalse(advice.normal(state, tools.op("run_parallel_agents", outcome)), outcome)

    def test_a_batch_a_group_ended_takes_no_step_of_its_follow(self):
        # The owner's decision 62 where it meets the groups: a group that ended rejected or no_candidate ends its batch
        # as a rejected save does (controller._made_none), and one that was blocked as any call that changes the job, so
        # the answer's follow takes no step (controller._cut_short); after one that ended done or partial it goes on.
        group = {"tool": "run_parallel_agents", "params": {"group": "split", "reason": "r", "requests": [{}, {}]}}
        latest = {**self.LATEST, "result": {**self.LATEST["result"], "calls": [group]}}
        for outcome, status, cut in (("rejected", "ok", True), ("no_candidate", "ok", True), ("blocked", "blocked", True),
                                     ("done", "ok", False), ("partial", "ok", False)):
            ops = [{**tools.op("run_parallel_agents", outcome, status=status), "ref": {"round": 1, "index": 0}, "seq": 6,
                    "caller": controller.CALLER}]
            state = JobState(self.CONFIG, {"phase": "edited", "attempt": 1}, {"phase": "initial", "author_attempts": 1},
                             tuple(ops), tuple(ops), 1, (latest,))
            self.assertEqual(controller._stopped(state, latest, Step("compare_behavior"), "verify"),
                             "its batch did not run to its end: run_parallel_agents ended " + outcome if cut else None,
                             outcome)


class FollowTests(loop.Loop, unittest.TestCase):
    """A controller that only delegates: the job takes the parallel mainline from the freeze to the delivery."""
    selection = Job.selection
    author = Job.author

    def test_an_answer_that_only_delegates_writes_the_layers_compares_and_delivers(self):
        self.author()
        self.enterContext(patch.object(scopes, "_scopes", lambda plan, max_tokens=None: copy.deepcopy(
            scoped((), (1,), (1,), (2, 3)))))
        answer = {"status": "completed", "usage": {"total_tokens": 10},
                  "result": {"calls": [], "reason": "test", "follow": {"until": "deliver", "max_steps": 20}}}
        result = self.drive(rounds(answer, then=lambda context: self.fail("asked again")),
                            policy={"parallel": SWITCHED_ON})
        self.assertIn(result["status"], {"succeeded", "completed_with_gaps"}, result)
        steps = [entry for entry in self.ops() if "follow" in (entry.get("ref") or {})]
        self.assertEqual([entry["tool"] for entry in steps],
                         [*MAINLINE, "run_agent", "save_candidate", "run_parallel_agents", "run_agent", "save_candidate",
                          "compare_behavior", "select_candidate", "deliver"])
        self.assertEqual([entry["params"].get("scope") for entry in steps if entry["tool"] == "run_agent"],
                         ["scope-1", "scope-4"])
        (split,) = [entry for entry in steps if entry["tool"] == "run_parallel_agents"]
        self.assertEqual((split["params"]["requests"], split["outcome"]),
                         ([{"role": "implement", "scope": "scope-2"}, {"role": "implement", "scope": "scope-3"}], "done"))
        self.assertEqual({entry["caller"] for entry in steps}, {controller.CALLER})
        self.assertEqual(self.outcomes(), ["applied"])  # one round: the steps take none


def killed(case, config, tool, params, caller="owner"):
    """Run ``tool`` until it has sealed its checkpoint, then kill its worker before the call's journal line, and resume
    the job: what the call saved is sealed (the state head names a candidate's record), and no line names it."""
    original = job_tools._append

    def append(job_dir, entry):
        if entry.get("kind") == "op" and entry.get("tool") == tool:
            raise Crash("killed before the op line")
        return original(job_dir, entry)
    with patch.object(job_tools, "_append", append), case.assertRaises(Crash):
        invoke(config, tool, params, caller=caller)
    execution._recover_checkpoint(config)
    begin_session(case.job_dir, "resume")


class UnnamedTests(Job, unittest.TestCase):
    """advice.recorded: a candidate its worker sealed before it died, which no journal line names, is an attempt where its
    number puts it (step 2's code: a job without the parallel mode is the same)."""

    def test_a_later_candidate_stays_the_newest_attempt(self):
        # Before, the candidate no line names counted after every one the journal names and dropped them (an attempt
        # recovery runs again under its number): after a later save the advice still read candidate-1 as the newest
        # attempt and advised its repair, while the job held candidate-2.
        self.begin(scoped(()))
        config = self.off[0]  # without the parallel setting
        self.assertEqual(self.call("run_agent", instructions="bad")["outcome"], "completed")
        killed(self, config, "save_candidate", {"reason": "The first implementation"})
        state = read_state(config)
        self.assertEqual((ledger.candidate(state), advice.advise(state)["next"]["action"]), ("candidate-1", "verify"))
        self.assertEqual(self.call("compare_behavior")["outcome"], "regressed")
        self.assertEqual(self.call("run_agent", role="repair", instructions="good extra")["outcome"], "completed")
        self.assertEqual(self.call("save_candidate", reason="The repair")["outcome"], "done")
        state = read_state(config)
        self.assertEqual([step["candidate"] for step in advice.recorded(state) if "attempt" in step],
                         ["candidate-1", "candidate-2"])
        self.assertEqual({key: advice.advise(state)["next"][key] for key in ("action", "candidate")},
                         {"action": "verify", "candidate": "candidate-2"})
        taken = self.walk(config)  # the repair's screen, then the whole comparison; candidate-2 is delivered
        self.assertEqual((set(taken[:-2]), taken[-2:]), ({"compare_behavior"}, ["select_candidate", "deliver"]))
        self.assertEqual(ledger.head(read_state(config).progress)["selected"]["id"], "candidate-2")


class HoldTests(agents.Job, unittest.TestCase):
    """advice._holds: what a controller job may still deliver without an author call makes the advice's stop (no author
    call left) the agent's to override."""

    def test_a_workspace_of_a_group_that_saved_nothing_is_held(self):
        # A session that could not run pauses the job with nothing saved or merged; the group spent the only attempt.
        # The completed session's workspace holds drafts save_workspace_candidate takes, so the agent may still deliver
        # them: the stop is overridable, as for a workspace the controller made. Before, it was not.
        self.start(max_attempts=1, parallel={"enabled": True})
        with self.assertRaises(execution.RunnerOutputRejected):
            self.group("split", "good", "limit")
        execution._recover_checkpoint(self.config)
        begin_session(self.job_dir, "resume")
        state = read_state(self.config)
        self.assertEqual((state.progress["author_attempts"], ledger.candidates(state)), (1, []))
        stop = advice.step(state)
        self.assertIsInstance(stop, Stop)
        self.assertTrue(stop.overridable)
        self.assertTrue(controller._choice(stop))
        line = [op for op in state.history if op["tool"] == "run_parallel_agents"][-1]
        self.assertEqual(self.call("save_workspace_candidate", workspace_id=line["result"]["requests"][0]["workspace_id"],
                                   reason="The completed request")["outcome"], "saved")

    def test_a_group_that_never_started_holds_nothing(self):
        controlled = {"job_dir": "/nonexistent", "job_id": "a" * 32, "strategy": {"name": "controller", "parallel": ON}}
        for status, held in (("blocked", False), ("skipped", False), ("interrupted", True), ("ok", True)):
            ops = [{**tools.op("run_parallel_agents", status, status=status), "seq": 3}]
            self.assertEqual(advice._holds(tools.state("frozen", 0, ops=ops, config=controlled)), held, status)


if __name__ == "__main__":
    unittest.main()
