# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Step 3, P3: the scopes' dependency layers, and a scope in an implementation workspace's request.

- scopes.partition names, for each scope, the earlier scopes it builds on (after); the scopes,
  their order and their sizes stay as they were. scopes.layers puts scopes in dependency layers.
- A request of run_workspace_agents may name a scope, resolved and refused as run_agent's scope
  is; its author is told that other scopes are written at the same time (author.scope.concurrent).
  A request without a scope, and run_agent's call, are what they were.
- Where the calls made at the same time name scopes of more than one dependency layer
  (scopes.across_layers), each scope's author is told one sentence more
  (author.scope.concurrent.layers, the brief's concurrent_layers): text the index of its lent files
  names in a file of another scope is that scope's call to copy. Calls for scopes of one layer, and
  for one scope, read what they always did.
"""
import copy
import json
import unittest
from unittest.mock import patch

import test_next_candidates as candidates
import test_parallel_mainline as mainline
from test_next_candidates import read
from nanolize import prompts, scopes
from nanolize.job_tools import authoring, invoke, lookup
from nanolize.strategies import Step, controller

STEP = Step("compare_behavior", {})  # the step a round would take unasked


def plan(nodes, tokens=None):
    """nodes: (id, files, what it builds on); the first of those is its parent, the rest its dependencies.
    Each file holds 60 tokens unless ``tokens`` says otherwise."""
    files = {path for _, owned, _ in nodes for path in owned}
    return {"selection": {"kept": [name for name, _, _ in nodes]},
            "capabilities": [{"id": name, "files": list(owned), **({"parent": on[0]} if on else {}),
                              **({"depends_on": list(on[1:])} if len(on) > 1 else {})} for name, owned, on in nodes],
            "size_measurement": {"inventory": {path: {"tokens": (tokens or {}).get(path, 60)} for path in files}}}


def shape(found):
    """A partition as (id, capabilities, after)."""
    return [(scope["id"], scope["capabilities"], scope["after"]) for scope in found]


class AfterTests(unittest.TestCase):
    def test_each_scope_names_the_earlier_scopes_its_capabilities_build_on(self):
        # The order test's plan (test_scopes): C shares a file with A and has the parent B; D depends on C.
        found = scopes.partition(plan([("A", ["x.py"], ()), ("B", ["y.py"], ()), ("C", ["x.py", "z.py"], ("B",)),
                                       ("D", ["w.py"], (None, "C"))]), max_tokens=150)
        self.assertEqual(shape(found), [("scope-1", ["B"], []), ("scope-2", ["A", "C"], ["scope-1"]),
                                        ("scope-3", ["D"], ["scope-2"])])
        # The scopes are those of before: their ids, capabilities, sizes and order; after is all that is new.
        self.assertEqual([{key: value for key, value in scope.items() if key != "after"} for scope in found],
                         [{"id": "scope-1", "capabilities": ["B"], "tokens": 60},
                          {"id": "scope-2", "capabilities": ["A", "C"], "tokens": 120},
                          {"id": "scope-3", "capabilities": ["D"], "tokens": 60}])
        # A diamond: parents and dependencies both count, each scope named once, in the scopes' order.
        whole = plan([("root", ["r.py"], ()), ("left", ["l.py"], ("root",)), ("right", ["g.py"], (None, "root")),
                      ("join", ["j.py"], ("right", "left", "root"))])
        diamond = scopes.partition(whole, max_tokens=60)
        self.assertEqual(shape(diamond), [("scope-1", ["root"], []), ("scope-2", ["left"], ["scope-1"]),
                                          ("scope-3", ["right"], ["scope-1"]),
                                          ("scope-4", ["join"], ["scope-1", "scope-2", "scope-3"])])
        self.assertEqual(scopes.layers(diamond), [["scope-1"], ["scope-2", "scope-3"], ["scope-4"]])
        with patch.object(scopes, "MAX_TOKENS", 60):  # the scope run_agent and the brief look up has it too
            self.assertEqual(scopes.find(whole, "scope-4")["after"], ["scope-1", "scope-2", "scope-3"])

    def test_what_a_scope_builds_on_in_itself_or_outside_the_selection_names_no_scope(self):
        # Capabilities that build on each other in one scope; a parent without files (app) and one not selected.
        whole = plan([("app", [], ()), ("core", ["core.py"], ("app",)), ("extra", ["extra.py"], ("app", "core")),
                      ("other", ["other.py"], ("app", "retired"))])
        whole["capabilities"].append({"id": "retired", "files": ["old.py"]})
        self.assertEqual(shape(scopes.partition(whole)), [("scope-1", ["core", "extra", "other"], [])])
        self.assertEqual(shape(scopes.partition(whole, max_tokens=60)),
                         [("scope-1", ["core"], []), ("scope-2", ["extra"], ["scope-1"]), ("scope-3", ["other"], [])])

    def test_a_scope_that_builds_on_a_group_cut_into_parts_names_every_part_and_each_part_the_one_before(self):
        # The parts test's plan (test_scopes), with boxes building on io and huge on masks: boxes and masks share
        # shared.py and are cut into three parts. Each part's author reads what the earlier parts wrote.
        nodes = [("io", ["io.py"], ()), ("boxes", ["a.py", "b.py", "shared.py"], (None, "io")),
                 ("masks", ["c.py", "d.py", "shared.py"], ()), ("huge", ["huge.py"], (None, "masks"))]
        tokens = {"io.py": 30, "a.py": 60, "b.py": 50, "c.py": 40, "d.py": 70, "shared.py": 20, "huge.py": 400}
        found = scopes.partition(plan(nodes, tokens), max_tokens=100)
        self.assertEqual([(scope["id"], scope.get("part"), scope["after"]) for scope in found], [
            ("scope-1", None, []), ("scope-2", 1, ["scope-1"]), ("scope-3", 2, ["scope-1", "scope-2"]),
            ("scope-4", 3, ["scope-1", "scope-3"]), ("scope-5", None, ["scope-2", "scope-3", "scope-4"])])
        self.assertEqual(scopes.layers(found), [["scope-1"], ["scope-2"], ["scope-3"], ["scope-4"], ["scope-5"]])
        self.assertNotIn("files", json.dumps(found))  # still no original path

    def test_capabilities_that_build_on_each_other_in_a_circle_name_only_earlier_scopes(self):
        # The order test's circle: B depends on D, which depends on C, whose parent is B. The order stays the
        # plan's (test_scopes); what scope-1 builds on in scope-2 is not named, so after makes no circle.
        found = scopes.partition(plan([("A", ["x.py"], ()), ("B", ["y.py"], (None, "D")), ("C", ["x.py", "z.py"], ("B",)),
                                       ("D", ["w.py"], (None, "C"))]), max_tokens=150)
        self.assertEqual(shape(found), [("scope-1", ["A", "C"], []), ("scope-2", ["D", "B"], ["scope-1"])])
        self.assertEqual(scopes.layers(found), [["scope-1"], ["scope-2"]])

    def test_the_brief_an_author_gets_is_as_before(self):
        whole = plan([("core", ["core.py"], ()), ("extra", ["extra.py"], ("core",))])
        with patch.object(scopes, "MAX_TOKENS", 60):
            told = scopes.brief(whole, ["extra"], "scope-2")
            self.assertEqual(set(told), {"capabilities", "knowledge_ids", "scope", "rule"})  # no after, no concurrent
            concurrent = {**told, "concurrent": prompts.text("author.scope.concurrent")}
            self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", concurrent=True), concurrent)
            self.assertNotIn("concurrent", scopes.brief(whole, ["extra"], concurrent=True))  # names no scope
            # The sentence for scopes of several layers written at once is said beside that one and never without
            # it: a call that is no workspace's, or names no scope, reads the brief above whatever its caller found.
            self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", concurrent=True, across=True),
                             {**concurrent, "concurrent_layers": prompts.text("author.scope.concurrent.layers")})
            self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", across=True), told)
            self.assertNotIn("concurrent_layers", scopes.brief(whole, ["extra"], concurrent=True, across=True))
            # Nor is it said to a call that writes no first draft: a repair starts from every scope's files, and
            # what it restores may lie in a file that no other call of its group writes.
            self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", concurrent=True, across=True, drafting=False),
                             concurrent)
            # In a job in parallel mode the tool that makes the calls names the other scopes of the group: a first
            # draft's brief names them after those sentences, and no other call's does, whatever its caller found.
            beside = {"written_beside": {"scopes": ["scope-1"], "note": prompts.text("author.scope.concurrent.scopes")}}
            self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", concurrent=True, beside=["scope-1"]),
                             {**concurrent, **beside})
            told = scopes.brief(whole, ["extra"], "scope-2", concurrent=True, across=True, beside=["scope-1"])
            self.assertEqual(list(told)[-3:], ["concurrent", "concurrent_layers", "written_beside"])
            for other in ({"beside": []}, {"beside": None}, {"beside": ["scope-1"], "drafting": False}):
                self.assertEqual(scopes.brief(whole, ["extra"], "scope-2", concurrent=True, **other), concurrent)
            self.assertNotIn("written_beside", scopes.brief(whole, ["extra"], "scope-2", beside=["scope-1"]))
            self.assertNotIn("written_beside", scopes.brief(whole, ["extra"], concurrent=True, beside=["scope-1"]))
            self.assertIn("lists them under unseen", prompts.text("author.scope.concurrent.scopes"))

    def test_scopes_lie_across_layers_when_they_are_of_more_than_one_layer(self):
        whole = plan([("root", ["r.py"], ()), ("left", ["l.py"], ("root",)), ("right", ["g.py"], (None, "root")),
                      ("join", ["j.py"], ("right", "left", "root"))])
        with patch.object(scopes, "MAX_TOKENS", 60):
            self.assertEqual(scopes.layers(scopes.partition(whole)), [["scope-1"], ["scope-2", "scope-3"], ["scope-4"]])
            across = lambda *names: scopes.across_layers(whole, list(names))
            # One layer, one scope (named once or twice), no scope: what a layer's split and a single call name.
            self.assertEqual([across("scope-2", "scope-3"), across("scope-3"), across("scope-4", "scope-4"), across(),
                              across(None, None)], [False] * 5)
            # A request without a scope and an id the partition has not count for nothing.
            self.assertEqual([across(None, "scope-2"), across("scope-2", "scope-9")], [False, False])
            self.assertEqual([across("scope-1", "scope-2"), across("scope-2", "scope-3", "scope-4"),
                              across("scope-1", None, "scope-4")], [True] * 3)


class LayerTests(unittest.TestCase):
    def layers(self, *items):
        return scopes.layers([{"id": name, "after": list(after)} for name, after in items])

    def test_a_chain_is_one_scope_a_layer(self):
        self.assertEqual(self.layers(("s1", ()), ("s2", ("s1",)), ("s3", ("s2",))), [["s1"], ["s2"], ["s3"]])

    def test_a_diamond_writes_its_two_sides_at_the_same_time(self):
        self.assertEqual(self.layers(("s1", ()), ("s2", ("s1",)), ("s3", ("s1",)), ("s4", ("s2", "s3"))),
                         [["s1"], ["s2", "s3"], ["s4"]])
        # A scope comes one layer after the latest of those it builds on, however early another one is.
        self.assertEqual(self.layers(("s1", ()), ("s2", ("s1",)), ("s3", ("s2",)), ("s4", ("s1", "s3"))),
                         [["s1"], ["s2"], ["s3"], ["s4"]])

    def test_independent_scopes_are_one_layer_in_their_order(self):
        self.assertEqual(self.layers(("s3", ()), ("s1", ()), ("s2", ())), [["s3", "s1", "s2"]])
        self.assertEqual(scopes.layers([{"id": "s1"}, {"id": "s2", "after": None}]), [["s1", "s2"]])  # no after: none
        self.assertEqual(scopes.layers([]), [])
        # The list need not be in an order where each scope follows what it builds on.
        self.assertEqual(self.layers(("b", ("a",)), ("c", ()), ("a", ())), [["c", "a"], ["b"]])

    def test_no_scope_of_a_layer_builds_on_another_of_it(self):
        items = (("s1", ()), ("s2", ("s1",)), ("s3", ()), ("s4", ("s3", "s1")), ("s5", ("s4",)), ("s6", ("s2",)))
        after = dict(items)
        found = self.layers(*items)
        self.assertEqual(found, [["s1", "s3"], ["s2", "s4"], ["s5", "s6"]])
        for layer in found:
            self.assertFalse({other for name in layer for other in after[name]} & set(layer))
        self.assertEqual(sorted(name for layer in found for name in layer), sorted(after))  # each scope once

    def test_a_circle_is_refused(self):
        for items in ([("s1", ("s2",)), ("s2", ("s1",))],                      # two that build on each other
                      [("s1", ()), ("s2", ("s2",))],                           # one that builds on itself
                      [("s1", ()), ("s2", ("s4",)), ("s3", ("s2",)), ("s4", ("s3",)), ("s5", ("s1", "s3"))]):
            with self.assertRaisesRegex(ValueError, "circle"):
                self.layers(*items)

    def test_a_list_it_cannot_read_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not hold: s9"):
            self.layers(("s1", ()), ("s2", ("s9",)))
        with self.assertRaisesRegex(ValueError, "listed twice: s1"):
            self.layers(("s1", ()), ("s1", ()))


class WorkspaceScopeTests(candidates.NextJob, unittest.TestCase):
    """A controller job whose selection keeps core and extra (extra depends on core), each a scope of its own."""

    def selection(self, controller, percent=50):
        return {**candidates.NextJob.selection(self, controller, percent), "excluded": []}

    def setUp(self):
        candidates.NextJob.setUp(self)
        self.enterContext(patch.object(scopes, "MAX_TOKENS", 1))  # every capability that owns files is a scope

    def create(self):
        created = self.call("create_implementation_workspace", reason="One scope of the selection")
        self.assertEqual(created["outcome"], "created", created)
        return created["workspace_id"]

    def told(self, workspace_id, call=1):
        """The feedback a workspace's ``call``-th author call saw."""
        return read(self.job_dir / "implementation-workspaces" / workspace_id / "authoring" / ".nanolize-rewrite"
                    / ("seen-" + str(call) + ".json"))

    def test_the_controller_sees_what_each_scope_builds_on_and_may_name_a_scope_in_a_workspace_request(self):
        self.start(max_attempts=3)
        context = controller._context(self.job_state(), STEP, 1, 900, None)
        self.assertEqual([(scope["id"], scope["capabilities"], scope["after"]) for scope in context["scopes"]],
                         [("scope-1", ["core"], []), ("scope-2", ["extra"], ["scope-1"])])
        listed = controller._definition(lookup("run_workspace_agents"))["params"]["requests"]["items"]["properties"]
        self.assertEqual(listed["scope"], authoring.SCOPE)
        answer = [{"tool": "run_workspace_agents", "request_id": None, "background": None, "when": None,
                   "arguments_json": json.dumps({"requests": [{"workspace_id": "workspace-0123456789ab",
                                                               "scope": "scope-2", "instructions": "util"}]})}]
        runnable, dropped, errors = controller.parse(answer)
        self.assertEqual((len(runnable), dropped, errors), (1, [], []))
        self.assertEqual(runnable[0]["params"]["requests"][0]["scope"], "scope-2")

    def test_a_request_for_a_scope_is_for_its_capabilities_and_its_author_is_told_others_are_written_meanwhile(self):
        self.start(max_attempts=6)
        ids = [self.create() for _ in range(3)]
        batch = self.call("run_workspace_agents", requests=[
            {"workspace_id": ids[0], "scope": "scope-1", "instructions": "good"},
            {"workspace_id": ids[1], "scope": "scope-2", "capabilities": ["extra"], "instructions": "util"},
            {"workspace_id": ids[2], "capabilities": ["extra"], "instructions": "util"}])
        self.assertEqual((batch["outcome"], [call["status"] for call in batch["calls"]]),
                         ("done", ["completed"] * 3), batch)
        self.assertEqual(self.progress()["author_attempts"], 3)  # one attempt each, as before
        sentence, layers = prompts.text("author.scope.concurrent"), prompts.text("author.scope.concurrent.layers")
        for identity, scope, capabilities, words in ((ids[0], "scope-1", ["core"], "good"),
                                                     (ids[1], "scope-2", ["extra"], "util")):
            told = self.told(identity)
            self.assertEqual(told["controller_request"], {"role": "implement", "instructions": words,
                                                          "capabilities": capabilities, "issue_ids": [], "scope": scope})
            self.assertEqual((told["scope_brief"]["capabilities"], told["scope_brief"]["scope"],
                              told["scope_brief"]["concurrent"]), (capabilities, scope, sentence))
            self.assertEqual(told["scope_brief"]["rule"], prompts.text("author.scope.rule"))
            # extra's scope builds on core's and both are written at once, neither in a workspace that holds the
            # other's files: each is told whose it is to copy the text that the index of its lent files names.
            self.assertEqual(told["scope_brief"]["concurrent_layers"], layers)
        # A request without a scope is what it was: no scope in the request, the brief of its capabilities, no word of others.
        plain = self.told(ids[2])
        self.assertEqual(plain["controller_request"], {"role": "implement", "instructions": "util",
                                                       "capabilities": ["extra"], "issue_ids": []})
        self.assertEqual(set(plain["scope_brief"]), {"capabilities", "knowledge_ids", "rule"})
        self.assertNotIn(sentence, json.dumps(plain))
        self.assertNotIn(layers, json.dumps(plain))
        # A batch that names one scope, here twice, is no batch across layers: its authors read what they always did.
        again = self.call("run_workspace_agents", requests=[
            {"workspace_id": ids[1], "scope": "scope-2", "instructions": "util"},
            {"workspace_id": ids[2], "scope": "scope-2", "instructions": "util"}])
        self.assertEqual(again["outcome"], "done", again)
        for identity, call in ((ids[1], 2), (ids[2], 2)):
            brief = self.told(identity, call)["scope_brief"]
            self.assertEqual((brief["scope"], brief["concurrent"], "concurrent_layers" in brief), ("scope-2", sentence, False))
        # The sentence is the workspaces': run_agent's call for a scope is told nothing of others.
        self.assertEqual(self.call("run_agent", instructions="good", scope="scope-1")["outcome"], "completed")
        own = self.seen(1)
        self.assertEqual((own["controller_request"]["scope"], own["scope_brief"]["scope"]), ("scope-1", "scope-1"))
        self.assertNotIn("concurrent", own["scope_brief"])
        self.assertNotIn(sentence, json.dumps(own))
        self.assertNotIn(layers, json.dumps(own))

    def test_a_request_names_a_scope_of_the_job_and_no_other_capabilities_or_the_batch_is_refused_whole(self):
        self.start(max_attempts=3)
        ids = [self.create(), self.create()]
        good = {"workspace_id": ids[0], "scope": "scope-1"}
        for wrong, problem in (({"scope": "scope-9"}, ids[1] + ": scope names no scope of this job"),
                               ({"scope": "scope-2", "capabilities": ["core"]},
                                ids[1] + ": capabilities differ from those of scope-2"),
                               ({"scope": "scope-1", "capabilities": ["retired"]}, "capabilities differ")):
            refused = self.call("run_workspace_agents", requests=[good, {"workspace_id": ids[1], **wrong}])
            self.assertEqual(refused["outcome"], "blocked", wrong)
            self.assertIn(problem, refused["reason"])
        self.assertEqual(self.progress()["author_attempts"], 0)  # nothing spent, no author started
        self.assertFalse(list((self.job_dir / "implementation-workspaces").glob("*/runner.log")))
        # A scope named beside its own capabilities is the scope.
        batch = self.call("run_workspace_agents", requests=[good, {"workspace_id": ids[1], "scope": "scope-2",
                                                                   "capabilities": ["extra", "extra"]}])
        self.assertEqual(batch["outcome"], "done", batch)
        self.assertEqual(self.told(ids[1])["controller_request"]["capabilities"], ["extra"])


class UnseenFilesTests(mainline.Job, unittest.TestCase):
    """A job whose owner switched the parallel mode on (the fixture of the mode's mainline): core and extra are a
    scope each, and the original's extra.py imports core.py, which the plan's import table says."""
    MODE = {"parallel": {"enabled": True, "widen": False}}
    # core and extra as two scopes of ONE dependency layer: a plan whose capabilities declare nothing of each other.
    ONE_LAYER = [{"id": "scope-1", "capabilities": ["core"], "tokens": 1, "files": ["core.py"], "after": []},
                 {"id": "scope-2", "capabilities": ["extra"], "tokens": 1, "files": ["extra.py"], "after": []}]

    def setUp(self):
        candidates.NextJob.setUp(self)
        (self.root / "extra.py").write_text("from core import read\n" + (self.root / "extra.py").read_text())
        self.git("commit", "--quiet", "-am", "extra reads core")
        self.original_head = self.git("rev-parse", "HEAD")
        # What each author call was given, in the order of the calls: the brief of its feedback and the index of its
        # lent files, which is gone when the call has ended.
        from pathlib import Path
        from nanolize import source_reference
        self.given, provide = [], source_reference.provide

        def lent(config, authoring, **options):
            record = provide(config, authoring, **options)
            index, feedback = Path(authoring) / source_reference.INDEX, Path(authoring) / ".nanolize-rewrite" / "feedback.json"
            self.given.append({"own": Path(authoring).parent == self.job_dir,
                               "brief": (read(feedback) if feedback.is_file() else {}).get("scope_brief") or {},
                               "index": read(index) if index.is_file() else {}, "record": record or {}})
            return record
        self.enterContext(patch.object(source_reference, "provide", lent))

    def said(self, first=0, last=None):
        """Of the calls ``first`` to ``last`` (all by default): the scope, the scopes its brief names beside it, and
        its index's lists; by scope, since the calls of a group start at the same time."""
        return sorted(((item["brief"].get("scope"), (item["brief"].get("written_beside") or {}).get("scopes"),
                        {key: value for key, value in (item["index"].get("unseen") or {}).items() if key != "note"} or None)
                       for item in self.given[first:last]), key=lambda found: str(found[0]))

    def test_the_mainline_s_group_of_a_job_in_the_mode_tells_each_author_the_file_it_does_not_see_of_the_other(self):
        self.begin(policy=self.MODE)
        self.assertEqual(read(self.job_dir / "plan.json")["file_imports"], {"extra.py": ["core.py"]})
        steps = self.walk()
        self.assertEqual(steps[0], ("split", ["scope-1", "scope-2"]))
        # core's author: extra's file imports core.py, and extra's author writes at the same time from the
        # original. extra's author: it is lent core.py, which its file imports, and its workspace holds nothing
        # of core's scope.
        self.assertEqual(self.said(0, 2), [("scope-1", ["scope-2"], {"imported_by_them": ["core.py"]}),
                                           ("scope-2", ["scope-1"], {"imported_from_them": ["core.py"]})])
        self.assertEqual([item["index"]["unseen"]["note"] for item in self.given[:2]],
                         [prompts.text("author.source_reference.unseen")] * 2)
        self.assertEqual(sorted(json.dumps(item["record"]["unseen"]) for item in self.given[:2]),
                         ['{"imported_by_them": 1}', '{"imported_from_them": 1}'])
        # No later call of the job is told: none writes a first draft beside another scope.
        self.assertEqual([(beside, lists) for _, beside, lists in self.said(2)], [(None, None)] * (len(self.given) - 2))

    def test_two_scopes_of_one_layer_written_at_once_are_told_as_two_of_two_layers_are(self):
        # The mode writes them in one group, as it writes a chain. Their briefs say nothing of several layers
        # (there are none), and each author is as blind to the other's work: before, only a group across
        # layers was told.
        self.begin(copy.deepcopy(self.ONE_LAYER), policy=self.MODE)
        self.assertEqual(self.walk()[0], ("split", ["scope-1", "scope-2"]))
        self.assertEqual(["concurrent_layers" in item["brief"] for item in self.given[:2]], [False, False])
        self.assertEqual(self.said(0, 2), [("scope-1", ["scope-2"], {"imported_by_them": ["core.py"]}),
                                           ("scope-2", ["scope-1"], {"imported_from_them": ["core.py"]})])

    def test_a_job_without_the_mode_reads_what_it_did_whatever_its_controller_writes_at_once(self):
        # Without the owner's mode the mainline writes by layer, and a controller may still write the two scopes
        # at once: in a batch of workspaces, and in a split of implement requests, which runs without the mode.
        # Both authors are told that scopes of more than one layer are written at the same time, as on main, and
        # nothing new: no scope of a group in their briefs, no list in their indexes, no count in their records.
        self.begin(policy=self.MODE)
        off = self.off[0]
        ids = [invoke(off, "create_implementation_workspace", {"reason": "One scope"})["workspace_id"] for _ in range(2)]
        batch = invoke(off, "run_workspace_agents", {"requests": [
            {"workspace_id": ids[0], "scope": "scope-1"}, {"workspace_id": ids[1], "scope": "scope-2"}]})
        self.assertEqual(batch["outcome"], "done", batch)
        split = invoke(off, "run_parallel_agents", {"group": "split", "reason": "The controller's own cut", "requests": [
            {"role": "implement", "scope": "scope-1"}, {"role": "implement", "scope": "scope-2"}]})
        self.assertEqual(split["outcome"], "done", split)
        self.assertEqual(self.said(), [("scope-1", None, None)] * 2 + [("scope-2", None, None)] * 2)
        self.assertEqual([("concurrent_layers" in item["brief"], "unseen" in item["record"]) for item in self.given],
                         [(True, False)] * 4)
        # The same batch in the mode: told.
        ids = [invoke(self.on, "create_implementation_workspace", {"reason": "One scope"})["workspace_id"] for _ in range(2)]
        batch = invoke(self.on, "run_workspace_agents", {"requests": [
            {"workspace_id": ids[0], "scope": "scope-1"}, {"workspace_id": ids[1], "scope": "scope-2"}]})
        self.assertEqual(batch["outcome"], "done", batch)
        self.assertEqual(self.said(4), [("scope-1", ["scope-2"], {"imported_by_them": ["core.py"]}),
                                        ("scope-2", ["scope-1"], {"imported_from_them": ["core.py"]})])
        # A batch that names one scope, here twice, has no other scope beside it; nor has run_agent's call.
        again = invoke(self.on, "run_workspace_agents", {"requests": [
            {"workspace_id": ids[0], "scope": "scope-2"}, {"workspace_id": ids[1], "scope": "scope-2"}]})
        self.assertEqual(again["outcome"], "done", again)
        self.assertEqual(invoke(self.on, "run_agent", {"role": "implement", "scope": "scope-1"})["outcome"], "completed")
        self.assertEqual(self.said(6), [("scope-1", None, None)] + [("scope-2", None, None)] * 2)


class UnknownRuleTests(mainline.Job, unittest.TestCase):
    """A controller job of two scopes that a version with another rule of the cut froze: its sealed plan states
    rule 3, and the checkpoint holds that plan. (Made the honest way, by freezing while this process's rule is 3;
    a plan edited after the freeze is refused by the checkpoint, whatever is asked of its rule.)"""

    def frozen(self, rule):
        import sys
        from pathlib import Path
        from nanolize.job_tools import begin_session, freeze
        self.author()
        self.enterContext(patch.object(scopes, "MAX_TOKENS", 1))
        policy = {"runner_argv": [sys.executable, "-c", "pass"], "parallel": mainline.SWITCHED_ON}
        with patch.object(scopes, "RULE", rule):
            self.owner = self.controller(strategy="controller", controller_policy=policy)
            self.job, self.config = self.direct_job(self.owner)
            self.job_dir = Path(self.config["job_dir"])
            self.on = self.config
            begin_session(self.job_dir, "test")
            for name in freeze.NEXT_ORDER:
                self.assertNotEqual(self.call(name)["outcome"], "blocked", name)

    def test_a_job_whose_plan_states_another_rule_is_stopped_where_its_plan_is_first_read(self):
        import subprocess
        import sys
        from nanolize import execution as ex
        from nanolize import job_debug, job_runner, mcp_server, run_dashboard
        from nanolize.job_tools import read_state
        self.frozen(3)
        path = self.job_dir / "plan.json"
        self.assertEqual(ex._read(path)["scopes"]["rule"], 3)
        ran = len(read_state(self.config).history)
        # The mainline's step. Before, the refusal was a ValueError, which the mainline reads as "this plan has no
        # scopes": its next step was one call for the whole selection, a cut that is not the plan's, and the words
        # came only when the job next made a plan.
        with self.assertRaises(scopes.UnknownRule) as refused:
            self.step()
        self.assertIn("cut by rule 3", str(refused.exception))
        # What the controller is told of the scopes: not an empty list.
        with self.assertRaises(scopes.UnknownRule):
            authoring.scopes_context(read_state(self.config))
        # A worker that is started for the job refuses it before anything else: no proof of a sandbox, no trial of
        # a runner, no step.
        with patch.object(job_runner, "_run", side_effect=AssertionError("the job was taken up")), \
                self.assertRaises(ex.RuntimeIncompatible) as stopped:
            job_runner.run(self.config)
        for said in ("cut by rule 3", "Nothing of the job was run, and no resume continues it", "Submit the selection again"):
            self.assertIn(said, str(stopped.exception))
        # (The worker's refusal ends the job, so its words name no version that would resume it.)
        self.assertNotIn("Resume it", str(stopped.exception))
        self.assertEqual(len(read_state(self.config).history), ran)
        # The tool that reads a job without running it answers for such a job, with its record and the refusal's
        # words where its next step would stand. Before, it ended as "a fault of nanolize" without the words, and
        # the command with a traceback.
        told = mcp_server._invoke(job_debug.describe, str(self.job_dir))
        self.assertEqual((told["next"]["stop"], told["checkpoint"]["phase"], told["progress"]["author_attempts"]),
                         ("UnknownRule", "frozen", 0))
        self.assertIn("cut by rule 3", told["next"]["reason"])
        done = subprocess.run([sys.executable, "-m", "nanolize", "job-state", str(self.job_dir)], capture_output=True, text=True)
        self.assertEqual((done.returncode, json.loads(done.stdout)["next"]["stop"]), (0, "UnknownRule"), done.stderr[-400:])
        # The same on a fork of the job; and the command that would take the fork's step is refused with the
        # words, as a refusal and with no traceback.
        fork = job_debug.fork(str(self.job_dir), self.base / "forks" / "one")["fork"]
        self.assertEqual(mcp_server._invoke(job_debug.describe, fork)["next"]["stop"], "UnknownRule")
        stepped = subprocess.run([sys.executable, "-m", "nanolize", "job-step", fork, "--allow-execution"],
                                 capture_output=True, text=True)
        self.assertEqual((stepped.returncode, "Traceback" in stepped.stderr), (2, False), stepped.stderr[-600:])
        self.assertIn("nanolize: This plan says that its scopes are cut by rule 3", stepped.stderr)
        # Any other tool that cuts such a plan refuses with the words, as a refusal and no crash.
        with self.assertRaises(mcp_server.ToolError) as error:
            mcp_server._invoke(scopes.partition, ex._read(path))
        self.assertNotIsInstance(error.exception, mcp_server.UnexpectedToolError)
        self.assertIn("UnknownRule: This plan says that its scopes are cut by rule 3", str(error.exception))
        # The run page acts on nothing: it shows such a job without layers.
        self.assertIsNone(run_dashboard._partition(path))
        # A plan whose scopes state no rule at all states none this version has; one that says nothing of its
        # cut, and a directory without a plan, go on.
        self.assertIn("cut by rule None", ex._other_cut(self._with(path, {"max_tokens": 1})))
        self.assertIn("cut by rule None", ex._other_cut(self._with(path, {})))
        self.assertIsNone(ex._other_cut(self._with(path, None)))
        self.assertIsNone(ex._require_known_cut(self.base / "no-job-here"))

    def _with(self, path, block):
        """A copy of the plan at ``path`` whose ``scopes`` is ``block`` (None: without it), in a directory of its own."""
        from nanolize import execution as ex
        place = self.base / ("plan-%d" % len(list(self.base.glob("plan-*"))))
        place.mkdir()
        plan = {key: value for key, value in ex._read(path).items() if key != "scopes"}
        ex._save(place / "plan.json", plan if block is None else {**plan, "scopes": block})
        return place

    def test_a_job_of_other_code_whose_plan_states_another_rule_is_not_taken_onto_this_code(self):
        # How such a plan really reaches this version: the job ran on other nanolize code under the same operation
        # contract, stopped with a checkpoint, and its owner resumes it here with adopt_runtime. Before, that resume
        # was accepted, the job's configuration named this code, the worker refused the job, and its record was
        # failed without a resume: the version that made the plan could not go on with it either, while the words
        # told the owner to do just that.
        import time
        from nanolize import execution as ex
        from nanolize import runtime
        self.frozen(3)
        job_id, path = self.job["job_id"], self.job_dir / "config.json"
        config = ex._read(path)
        other = {**config["runtime"], "version": "9.9.9", "digest": "0" * 64}
        ex._save(path, {**config, "runtime": other})
        self.owner.cancel(job_id)  # no worker runs it: a stopped job with a checkpoint
        deadline = time.monotonic() + 60
        while self.owner.status(job_id)["status"] not in ex.TERMINAL and time.monotonic() < deadline:
            time.sleep(0.1)
        before = self.owner.status(job_id)
        self.assertEqual((before["status"], before.get("adopt_runtime_available")), ("cancelled", True), before)
        stop = self.job_dir / ex.OWNER_STOP
        held = stop.read_bytes()  # the owner's cancel: no visitor resumes the job until its owner has
        with self.assertRaises(ex.RuntimeMismatch) as refused:
            self.owner.resume(job_id, adopt_runtime=True)
        for said in ("cut by rule 3", "adopt_runtime does not continue the job here, and nothing of the job was changed",
                     "Resume it from a session on the version that made the plan"):
            self.assertIn(said, str(refused.exception))
        # Nothing of the job changed: it names the other code still, its record is what it was, no record says
        # that a resume can never succeed, and the owner's stop stands. Before, the stop was lifted before the
        # refusal: the words said that nothing had changed, and a visitor was no longer kept from the job.
        self.assertEqual(ex._read(path)["runtime"], other)
        self.assertEqual(stop.read_bytes(), held)
        after = self.owner.status(job_id)
        self.assertEqual({key: after.get(key) for key in ("status", "error", "resume_available", "adopt_runtime_available")},
                         {key: before.get(key) for key in ("status", "error", "resume_available", "adopt_runtime_available")})
        self.assertFalse((self.job_dir / "resume-refusal.json").exists())
        # In a session of the version that made the plan a visitor is still kept from the job.
        own = patch.object(runtime, "identity", return_value={"version": "9.9.9", "digest": "0" * 64})
        with patch.object(scopes, "RULE", 3), own, self.assertRaises(ex.OwnerStopped):
            self.owner.resume(job_id, visitor=True)
        # A resume that takes the job nowhere is refused where it always was, for the code the job runs on, and
        # lifts the owner's stop as it always did: only the adopting resume asks the plan.
        with self.assertRaises(ex.RuntimeMismatch) as plain:
            self.owner.resume(job_id)
        self.assertNotIn("cut by rule", str(plain.exception))
        self.assertFalse(stop.exists())
        # In a session of the version that made the plan, the job is resumed.
        with patch.object(scopes, "RULE", 3), own, patch.object(self.owner, "_launch") as launched:
            self.assertEqual(self.owner.status(job_id)["resume_available"], True)
            self.owner.resume(job_id)
        self.assertEqual(launched.call_count, 1)
        # A job of this rule is taken onto this code as before.
        with patch.object(scopes, "RULE", 3):
            self.assertIsNone(ex._other_cut(self.job_dir))
        # The plan is asked only of a job of other code: the owner's word changes nothing for a job of this
        # code, whose resume goes on and lifts the stop (a plan of another rule in such a job is the worker's
        # to refuse, the last line).
        self.owner.cancel(job_id)
        deadline = time.monotonic() + 60
        while self.owner.status(job_id)["status"] not in ex.TERMINAL and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(stop.exists())
        with own, patch.object(self.owner, "_launch") as launched:
            self.owner.resume(job_id, adopt_runtime=True)
        self.assertEqual((launched.call_count, stop.exists()), (1, False))


class BesideTests(unittest.TestCase):
    """Which scopes a first draft is told are written in its group (job_tools.workspaces._beside)."""

    def test_only_first_drafts_count_and_only_in_a_job_in_parallel_mode(self):
        from types import SimpleNamespace
        from nanolize.job_tools import workspaces
        on = SimpleNamespace(config={"strategy": {"name": "controller", "parallel": {"enabled": True}}})
        asked = [{"role": "implement", "scope": "scope-3"}, {"role": "repair", "scope": "scope-1"},
                 {"role": "implement", "scope": "scope-2"}, {"role": "implement"}, {"scope": "scope-4"},
                 {"role": "reviewer", "scope": "scope-5"}, {"role": "optimize", "scope": "scope-6"}]
        # A repair, an optimization and a review start from their scope's written files: a first draft beside them
        # reads what is there. Before, every request's scope counted, and a first draft beside a repair of a written
        # scope was told to write against the original of a file its workspace holds rewritten.
        self.assertEqual(workspaces._beside(on, asked), [
            ["scope-2", "scope-4"], None, ["scope-3", "scope-4"], None, ["scope-3", "scope-2"], None, None])
        # The one case the change reached: a first draft beside a repair of a written scope. Neither is told.
        self.assertEqual(workspaces._beside(on, [{"role": "implement", "scope": "scope-3"}, {"role": "repair", "scope": "scope-1"}]),
                         [None, None])
        # One scope named twice has no other scope beside it; a job without the mode names none.
        self.assertEqual(workspaces._beside(on, [{"scope": "scope-2"}, {"scope": "scope-2"}]), [None, None])
        for config in ({"strategy": {"name": "controller"}}, {"strategy": {"name": "controller", "parallel": {"enabled": False}}}, {}):
            self.assertEqual(workspaces._beside(SimpleNamespace(config=config), asked), [None] * len(asked))


if __name__ == "__main__":
    unittest.main()
