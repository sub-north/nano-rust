# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parallel mode (implementation plan, step 3), P8: what a controller reads of it.

- The guide (controller.guide) names run_parallel_agents with its parameters and says that only the
  owner's parallel mode turns it on, the tools table showing it blocked while the mode is off.
- The guide's paragraphs on that mode (controller.parallel) follow the guide in a round's prompt only
  while the mode is on (the round's context then has parallel), before the context, which stays the
  prompt's last line: a job whose owner left the mode off reads the prompt it always did.
- The paragraphs name what the code has: the settings and their ranges, the context's counts, the
  tool's parameters, a request's fields and roles, the two groups, the fields of a split's and a
  speculating group's results and the outcomes.
- They say what the owner's decision 64 settled of a speculating group: no reference of its own answer
  names a version (parse refuses one to its candidate_id), so the controller restores and compares the
  versions in a later round, and restores the one it keeps before it delegates, since the mainline
  neither compares nor chooses among versions that were not restored (it never speculates).
"""
import json
import re
import unittest

import test_next_loop as loop
import test_parallel_agents as agents
from nanolize import prompts
from nanolize.job_tools import lookup, workspaces
from nanolize.strategies import Step, advice, controller, fixed

OFF = "The parallel mode is not on (the owner's strategy.parallel.enabled)"  # the tools table's word, workspaces._parallel


def named(text, word):
    return re.search(r"(?<![\w.])" + re.escape(word) + r"(?![\w])", text) is not None


class PromptTests(unittest.TestCase):
    def test_the_paragraphs_follow_the_guide_only_while_the_context_has_parallel(self):
        guide, paragraphs = prompts.text("controller.guide"), prompts.text("controller.parallel")
        off = {"schema_version": 1, "round": 1, "tools": [], "job": {"phase": "edited"}}
        on = {**off, "parallel": {**controller.PARALLEL, "enabled": True, "groups": 0, "speculate_groups": 0}}
        self.assertEqual(controller._prompt(off), guide + "\n" + controller._line(off))
        self.assertEqual(controller._prompt(on), guide + "\n\n" + paragraphs + "\n" + controller._line(on))
        self.assertNotIn(paragraphs, controller._prompt(off))
        # A context that could not be made is never sent (consult): its prompt is the guide's, as before.
        self.assertEqual(controller._prompt(None), guide + "\nnull")

    def test_the_guide_names_the_tool_and_leaves_the_mode_to_the_paragraphs(self):
        guide, paragraphs = prompts.text("controller.guide"), prompts.text("controller.parallel")
        self.assertIn("run_parallel_agents(requests, group, base, reason, discard_drafts)", guide)
        self.assertIn("it works only in the owner's parallel mode, which no call of yours switches on: while the mode "
                      "is off the tools table shows the tool blocked", guide)
        for word in ("speculate", "rerun", "no_candidate", "max_agents"):  # the groups are the paragraphs' to describe
            self.assertNotIn(word, guide)
            self.assertIn(word, paragraphs)

    def test_the_draft_job_paragraph_says_what_stands_for_a_delivery_where_nothing_is_delivered(self):
        # The guide tells every agent to deliver, in several places: at a count limit to restore the candidate the
        # advice names and deliver it, and for a check that passes and fails on the same code to restore the best
        # candidate and deliver it itself. A draft job delivers nothing and holds rounds only in parallel mode: the
        # paragraphs of that mode, which no other job reads, name the limit on behavior repairs among what ends it
        # and say what stands for the delivery, wherever the guide names one.
        guide, text = prompts.text("controller.guide"), prompts.text("controller.parallel")
        self.assertIn("repair_limit_reached (budget.behavior_repairs_left is 0: the next behavior or delivery repair "
                      "would be refused). Restore the candidate the advice names and deliver it with what it still fails",
                      guide)
        self.assertIn("restore the best candidate (advice.accepted, else advice.best) and deliver it yourself", guide)
        draft = text[text.index("A draft job. "):]
        self.assertIn("and when attempts, behavior repairs, time or tokens are spent (budget.behavior_repairs_left "
                      "counts this job's repairs alone: the main job has the whole limit of its own).", draft)
        self.assertIn("Wherever the guide tells you to deliver, or to restore a candidate and deliver it (at a count "
                      "limit, or for a check that passes and fails on the same code), here make the restore where one "
                      "is named and let the job end: finish_draft stands in the delivery's place.", draft)
        # After the main job's seal the restore before the end is the mainline's, as the end is (advice.forced).
        self.assertIn("once the main job has sealed the mainline makes that restore by itself too, without asking you",
                      draft)
        self.assertNotIn("when attempts, time or tokens are spent", text)
        self.assertNotIn("finish_draft stands in", guide)  # every controller job reads the guide: it is not changed for this

    def test_the_planning_paragraph_says_what_the_repair_it_counts_on_is_charged_to(self):
        # Scopes of several layers in one group are worth it because a repair mends what their authors got wrong
        # between them. That repair is a behavior repair of the owner's limit (tests/test_repair_limit.py), which
        # may be 0: the paragraph names where the agent reads how many are left.
        text = prompts.text("controller.parallel")
        planning = text[text.index("Planning the first implementation. "):text.index("A draft job. ")]
        self.assertIn("the comparison shows it and a repair mends it, which usually costs less time than the layers "
                      "saved, and more when the scopes are closely coupled. Each such repair is one of the job's "
                      "behavior repairs (budget.behavior_repairs_left): where none is left, as under a limit of 0, "
                      "no repair call mends what one group got wrong.", planning)
        self.assertIn("budget.behavior_repairs_left is what remains", prompts.text("controller.guide"))

    def test_the_paragraphs_name_the_settings_the_tool_its_requests_and_its_groups(self):
        text = prompts.text("controller.parallel")
        for word in ("controller_policy parallel", "nanolize review --parallel", "parallel=on"):  # the owner's switches
            self.assertIn(word, text)
        for key, (low, high) in controller.PARALLEL_RANGES.items():
            self.assertIn(key + " (" + str(low) + " to " + str(high) + ")", text)
        self.assertTrue(named(text, "widen"))
        spec = lookup("run_parallel_agents")
        self.assertIn("run_parallel_agents(" + ", ".join(spec.params["properties"]) + ")", text)
        requests = spec.params["properties"]["requests"]
        self.assertIn(str(requests["minItems"]) + " to " + str(requests["maxItems"]) + " requests", text)
        for name in workspaces.GROUP_REQUEST:
            self.assertTrue(named(text, name), name)
        self.assertEqual(workspaces.GROUP_REQUEST["role"]["enum"], ["implement", "repair", "optimize"])
        self.assertIn("implement, repair or optimize (no reviewer", text)
        for group in workspaces.GROUPS:
            self.assertIn("group " + group, text)
        for outcome in ("done", "partial", "rejected", "no_candidate"):
            self.assertTrue(named(text, outcome), outcome)

    def test_the_paragraphs_say_a_speculating_groups_versions_are_restored_later_and_before_a_delegation(self):
        text = prompts.text("controller.parallel")
        self.assertIn("A speculate group returns no candidate_id, so no later call of the same answer can name a "
                      "version: a reference to its candidate_id is refused. In a later round, read candidates, then "
                      "restore and compare each version yourself (restore_candidate, compare_behavior)", text)
        self.assertIn("The mainline never speculates: a speculate group is only ever your choice, and the mainline "
                      "neither compares nor chooses among the versions you have not restored. So restore the version "
                      "you keep before you delegate: the mainline then takes it up as any new candidate, verifying it "
                      "unless what was observed on the same files counts for it", text)
        # What parse answers such a reference: the refusal says where the versions are and when to restore one.
        calls = [{"tool": "run_parallel_agents", "arguments_json": json.dumps(
                     {"group": "speculate", "reason": "r", "requests": [{}, {}]})},
                 {"tool": "restore_candidate", "arguments_json": json.dumps({"candidate_id": "$1.candidate_id",
                                                                            "reason": "r"})}]
        (error,) = controller.parse(calls)[2]
        self.assertIn("is a speculate group, which returns no candidate_id: its versions are its result's candidates, "
                      "so restore the one to try (restore_candidate) in a later round", error)


class RoundTests(loop.Loop, unittest.TestCase):
    """Jobs driven in-process whose agent takes advice.step every round: what each round's prompt holds."""

    def sent(self, policy):
        result = self.drive(loop.follow, policy=policy)
        self.assertEqual(result["status"], "completed_with_gaps", result.get("error"))
        sent = [prompt for _, run, prompt in self.asked if run == "run"]  # no round needed a correction
        self.assertEqual(len(sent), len(self.contexts))
        self.assertGreater(len(sent), 5)
        return zip(sent, self.contexts)

    def test_every_round_of_a_job_in_parallel_mode_reads_the_paragraphs_before_its_context(self):
        guide, paragraphs = prompts.text("controller.guide"), prompts.text("controller.parallel")
        for prompt, context in self.sent({"parallel": {"enabled": True, "widen": False}}):
            self.assertEqual(prompt, guide + "\n\n" + paragraphs + "\n" + prompt.rsplit("\n", 1)[1])
            self.assertEqual(json.loads(prompt.rsplit("\n", 1)[1]), context)
            # The paragraphs name every count the context's parallel has beside the owner's settings.
            for key in set(context["parallel"]) - set(controller.PARALLEL):
                self.assertTrue(named(paragraphs, key), key)
            blocked = next(item["blocked"] for item in context["tools"] if item["name"] == "run_parallel_agents")
            self.assertNotEqual(blocked, OFF)

    def test_no_round_of_a_job_whose_owner_left_the_mode_off_reads_them(self):
        guide, paragraphs = prompts.text("controller.guide"), prompts.text("controller.parallel")
        for prompt, context in self.sent({"parallel": {"enabled": False, "max_agents": 6}}):
            self.assertEqual(prompt, guide + "\n" + prompt.rsplit("\n", 1)[1])
            self.assertNotIn(paragraphs, prompt)
            self.assertNotIn("parallel", context)
            # What the guide says of the tool while the mode is off: the tools table shows it blocked.
            self.assertEqual(next(item["blocked"] for item in context["tools"] if item["name"] == "run_parallel_agents"),
                             OFF)


class ResultTests(agents.Job, unittest.TestCase):
    def test_the_paragraphs_name_what_a_split_and_a_speculating_group_return(self):
        text = prompts.text("controller.parallel")
        self.start(max_attempts=4, parallel={"enabled": True})
        # Before the first candidate: two requests write core.py, the first one's stays; the third writes nothing.
        split = self.group("split", "good", "bad util", "nothing")
        self.assertEqual((split["outcome"], split["rerun"], split["requests"][2]["candidate_id"]), ("partial", [2], None))
        # Two versions of a repair of the split's candidate (core.py good, util.py the helper), each changing it.
        versions = self.group("speculate", "bad", "bad dropu", role="repair")
        self.assertEqual((versions["outcome"], len(versions["candidates"])), ("done", 2))
        # Every field of the two results, but the outcome and the authors' mode every author call's result has.
        for result in (split, versions):
            for field in set(result) - {"outcome", "mode"}:
                self.assertTrue(named(text, field), field)
        self.assertTrue(named(text, "merge.reason"))
        fields = {key for result in (split, versions) for entry in result["requests"] for key in entry}
        for field in ("request", "workspace_id", "status", "exit_code", "changes", "candidate_id", "not_saved"):
            self.assertIn(field, fields)
            self.assertTrue(named(text, field), field)

    def test_the_mainline_takes_up_a_version_of_a_speculating_group_only_once_it_is_restored(self):
        # The paragraphs: the mainline neither compares nor chooses among versions that were not restored, and
        # verifies a restored one as it verifies any new candidate.
        self.start(max_attempts=3, parallel={"enabled": True})
        versions = self.group("speculate", "good", "good util")
        self.assertEqual(versions["outcome"], "done")
        self.assertEqual(advice.step(self.job_state()), Step("run_agent", {"role": "implement"}, caller=fixed.CALLER))
        self.assertEqual(self.call("restore_candidate", candidate_id=versions["candidates"][1],
                                   reason="The version with the helper")["outcome"], "done")
        self.assertEqual(advice.step(self.job_state()), Step("compare_behavior", caller=fixed.CALLER))
        # Each version compared on a restore of it, the kept one restored again before a delegation: what was observed on
        # the same files counts for it, so the mainline goes on from that comparison instead of making one again (before,
        # the paragraphs said its next step would be to verify it).
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("restore_candidate", candidate_id=versions["candidates"][0],
                                   reason="The other version")["outcome"], "done")
        self.assertEqual(self.call("compare_behavior")["outcome"], "checks_passed")
        self.assertEqual(self.call("restore_candidate", candidate_id=versions["candidates"][1],
                                   reason="The version to keep")["outcome"], "done")
        self.assertEqual(advice.step(self.job_state()).tool, "select_candidate")

    def test_the_paragraphs_say_what_the_mainline_writes_again_and_when_a_repair_is_one_call(self):
        # tests/test_parallel_mainline.py holds the behavior: a request whose drafts were not saved is written again
        # like one that lost a path, a refused one (a repair request's too) again, and a repair group that saved
        # nothing is followed by one repair call.
        text = prompts.text("controller.parallel")
        self.assertIn("The requests whose work a split's candidate lacks, those its rerun names and those that saved "
                      "nothing (not_saved), are written again one by one", text)
        self.assertIn("one whose call or save is refused is written again", text)
        self.assertIn("a call of yours with a request's role and its scope or capabilities writes that request again, "
                      "whatever its instructions say, and the mainline goes on with the next one", text)
        self.assertIn("any other repair is one call, and so is the repair right after a group that saved nothing "
                      "(no_candidate)", text)
        self.assertIn("count as scopes written once a candidate holds what they wrote", text)


if __name__ == "__main__":
    unittest.main()
