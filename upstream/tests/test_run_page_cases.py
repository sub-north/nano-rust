# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The page of the run page under pair and parallel, on and off (scripts/run_page_cases.py).

Its timelines are written by hand (four under pair and parallel, on and off, and a fifth of a pair
on one machine with the records of kept and left-out code); what the page draws of each moment is
made by the page's own model (run_dashboard.stage_model, run_flow.build, run_flow.draft_flow).
These tests hold the timelines to what they are meant to show, so that a change of the model that
the page's own tests let through still shows on the page a reader compares the cases on."""
import base64
import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_page_cases as cases  # noqa: E402
import run_page_demo as demo  # noqa: E402

from nanolize import run_dashboard, run_flow  # noqa: E402


def tools(steps, state=None):
    return [step["tool"] for step in steps if step["kind"] == "tool" and (state is None or step["state"] == state)]


class TimelineTests(unittest.TestCase):
    def test_every_case_runs_from_the_host_agents_stages_to_a_delivery(self):
        for name in cases.CASES:
            frames = cases.recording(name)["frames"]
            first, last = frames[0]["view"], frames[-1]["view"]
            self.assertIsNone(first["job"], name)
            self.assertEqual((first["flow"]["focus"]["actor"], first["model"]["current"]), ("host", 0), name)
            self.assertEqual((last["job"]["status"], last["flow"]["focus"]["state"], last["model"]["terminal"]), ("succeeded", "ended", True), name)
            self.assertTrue(all(item["reached"] for item in last["flow"]["milestones"]), name)
            for frame in frames:  # every moment is a view of the stages that ship, with a flow of its own
                self.assertEqual(tuple(stage["id"] for stage in frame["view"]["model"]["stages"]), tuple(run_dashboard.STAGE_IDS))
                self.assertEqual(frame["view"]["flow"]["schema_version"], run_flow.SCHEMA_VERSION)

    def test_a_design_runs_one_session_a_leaf_whatever_the_two_switches_say(self):
        for name in cases.CASES:
            view, _ = cases.frame(name, 650)  # eleven minutes in: the first round's designers are at work, one has ended
            [design] = [step for step in view["flow"]["steps"] if step.get("tool") == "design_leaf_tests"]
            self.assertEqual(design["state"], "active", name)
            self.assertEqual(sorted(item["leaf"] for item in design["detail"]["designers"]), sorted(cases.DESIGNED), name)
            self.assertEqual({item["state"] for item in design["detail"]["designers"]}, {"running", "ended"}, name)

    def test_one_job_writes_each_layer_in_a_group_and_parallel_mode_has_its_controller_choose_them(self):
        single, parallel = (cases.recording(name)["frames"][-1]["view"]["flow"]["steps"] for name in ("single", "parallel"))
        groups = lambda steps: [(step["by"], step["round"], step["detail"]["group"], [author["scope"] for author in step["detail"]["authors"]])
                                for step in steps if step.get("tool") == "run_parallel_agents"]
        self.assertEqual(groups(single), [("policy", None, "split", ["scope-1", "scope-2"]), ("policy", None, "split", ["scope-3", "scope-4"])])
        self.assertEqual(groups(parallel), [("controller", 1, "split", ["scope-1", "scope-2"]), ("controller", 2, "split", ["scope-3", "scope-4"]),
                                            ("controller", 3, "speculate", ["scope-3", "scope-3"])])
        for steps in (single, parallel):  # each author says what it writes, which the function graph frames
            for step in steps:
                for author in (step.get("detail") or {}).get("authors", []):
                    self.assertEqual(author, {"scope": author["scope"], "state": "ended", "status": "completed",
                                              "capabilities": cases.SCOPES[author["scope"]]})

    def test_a_job_in_parallel_mode_records_that_it_writes_in_groups_as_a_new_job_of_the_mode_does(self):
        # A job that is submitted with the mode on keeps no layers unless its owner says so, and the page's record of
        # it says that its first implementation is written in groups (run_dashboard._ledger): the page then heads the
        # layers as what they are there. Before, the example jobs in the mode had a setting without ``layers`` and
        # no such word, so this page showed for "parallel on" the heading that no new job of the mode shows.
        written = {name: cases.recording(name)["frames"][-1]["view"]["progress"]["ledger"] for name in cases.CASES}
        self.assertEqual({name: ledger.get("first_in_groups") for name, ledger in written.items()},
                         {"single": None, "parallel": True, "pair": None, "pair-par": True, "local-pair": None})
        self.assertTrue(all(len(ledger["layers"]) == 2 for ledger in written.values()))  # the rows are every job's
        for name, (_, course, _) in cases.CASES.items():
            mode = cases.config(course())["strategy"].get("parallel")
            self.assertEqual(mode and mode["layers"], False if written[name].get("first_in_groups") else None, name)

    def test_a_comparison_that_runs_counts_its_checks_one_at_a_time_or_sixteen_at_once(self):
        # Sixteen, the check workers of a job in parallel mode (before: eight, which they had been).
        from nanolize import execution
        self.assertEqual(execution.WIDE_CHECK_WORKERS, 16)
        about = " ".join(text for pair in cases.ABOUT for text in pair)
        self.assertIn("one at a time with parallel off, up to sixteen with it on.", about)
        self.assertIn("parallel 关时一次一项，开时最多 %d 项。" % execution.WIDE_CHECK_WORKERS, about)
        for name, at_once in (("single", 1), ("parallel", execution.WIDE_CHECK_WORKERS)):
            course = cases.CASES[name][1]()
            compare = next(item for item in course["ops"] if item["tool"] == "compare_behavior")
            middle = (compare["start"] + compare["end"]) // 2
            view, _ = cases.frame(name, middle)
            self.assertEqual(view["job"]["step_progress"], {"tool": "compare_behavior", "stage": "checks",
                                                            "checks": {"total": 10, "done": 5, "at_once": at_once}}, name)
            # Only while it runs: the step that follows says nothing of checks.
            after, _ = cases.frame(name, compare["end"] + 1)
            self.assertNotIn("step_progress", after["job"], name)
            # And the timeline stops at it a few times on its way.
            self.assertGreaterEqual(sum(compare["start"] < t < compare["end"] for t in cases.moments(name)), 4, name)

    def test_a_pairs_draft_job_writes_while_its_main_job_freezes(self):
        for name, compares in (("pair", False), ("pair-par", True)):
            view, _ = cases.frame(name, 600)
            self.assertEqual(tools(view["flow"]["steps"], "active"), ["design_leaf_tests"], name)
            draft = view["draft"]
            self.assertEqual((draft["status"], tools(draft["steps"], "active")), ("running", ["run_parallel_agents"]), name)
            self.assertEqual([visit["stage"] for visit in draft["visits"]], ["freeze", "rewrite"], name)
            # The main job never calls an author for the first implementation: it imports the draft job's.
            last = cases.recording(name)["frames"][-1]["view"]
            done = tools(last["flow"]["steps"])
            self.assertIn("import_draft", done, name)
            self.assertEqual("run_parallel_agents" in done, False, name)
            self.assertEqual(last["draft"]["status"], "draft_ready", name)
            # Only in parallel mode does a draft job go on to compare and repair what it wrote.
            self.assertEqual("compare_behavior" in tools(last["draft"]["steps"]), compares, name)
        # And there the main job, sealed, waits at the import while the draft job's repair ends.
        waiting, _ = cases.frame("pair-par", 1500)
        self.assertEqual((tools(waiting["flow"]["steps"], "active"), tools(waiting["draft"]["steps"], "active")), (["import_draft"], ["run_agent"]))

    def test_a_single_job_has_no_draft_job(self):
        for name in ("single", "parallel"):
            self.assertTrue(all("draft" not in frame["view"] for frame in cases.recording(name)["frames"]), name)

    def test_the_fifth_case_is_a_pair_on_one_machine_with_the_records_of_kept_and_left_out_code(self):
        # What the page shows of a pair on one machine, of kept code, of what an edition leaves out and of the
        # size's parts has no data in the four cases of the two switches: the fifth is the course of ``pair``
        # with those records, in the shapes a job writes them (tests/run-dashboard-kept.test.cjs holds the page
        # to this timeline).
        frames = [frame["view"] for frame in cases.recording("local-pair")["frames"]]
        first, last = next(view for view in frames if view["job"]), frames[-1]
        # From its first event on the job says where its two jobs run and how their processes are kept apart,
        # in its public pair record and in the codes of its events.
        self.assertEqual({key: first["job"]["pair"][key] for key in ("role", "place", "processes")},
                         {"role": "main", "place": "here", "processes": "by_instruction"})
        self.assertEqual(first["job"]["events"][1]["codes"], ["pair_started", "local_pair", "processes_by_instruction"])
        told = [code for event in last["job"]["events"] for code in event.get("codes", [])]
        for code in ("check_rerun_after_signal", "beside_draft_job", "untested_capabilities_dropped", "session_commands_read"):
            self.assertIn(code, told)
        self.assertEqual([event["time"] for event in last["job"]["events"]], sorted(event["time"] for event in last["job"]["events"]))
        # Its course is the pair's: the same steps, a draft job beside it, a delivery that succeeded.
        self.assertEqual(tools(last["flow"]["steps"]), tools(cases.recording("pair")["frames"][-1]["view"]["flow"]["steps"]))
        self.assertEqual((last["job"]["status"], last["draft"]["status"]), ("succeeded", "draft_ready"))
        # The delivery's result holds every record the page's blocks read, and its numbers add up: the job's own
        # original is what was rewritten and what was left out, and the repository's adds the kept files on both sides.
        result = last["job"]["result"]
        for field in ("size", "repository_size", "size_parts", "carried_files", "untested_capabilities", "dropped_capabilities",
                      "carry_candidates", "carry_suggestions", "carried_joins", "lacks", "pair"):
            self.assertIn(field, result)
        parts, size, whole = result["size_parts"], result["size"], result["repository_size"]
        self.assertEqual(parts["rewritten"]["original_tokens"] + parts["dropped"]["tokens"], size["baseline_tokens"])
        self.assertEqual(parts["rewritten"]["delivered_tokens"], size["total_tokens"])
        self.assertEqual((size["baseline_tokens"] + parts["carried"]["tokens"], size["total_tokens"] + parts["carried"]["tokens"]),
                         (whole["baseline_tokens"], whole["total_tokens"]))
        self.assertEqual(sum(entry["tokens"] for entry in result["dropped_capabilities"]), parts["dropped"]["tokens"])
        self.assertEqual(result["pair"]["place"], "here")
        # No frame before the delivery has a result, and none of the four other cases has any of these records.
        self.assertTrue(all("result" not in view["job"] for view in frames[:-1] if view["job"]))
        for name in ("single", "parallel", "pair", "pair-par"):
            other = cases.recording(name)["frames"][-1]["view"]["job"]
            self.assertEqual(sorted(other["result"]), ["summary", "verification_status"], name)
            self.assertFalse(any("codes" in event for event in other["events"]), name)
            self.assertNotIn("place", other.get("pair") or {}, name)


class PageTests(unittest.TestCase):
    def test_the_page_is_the_run_page_with_its_cases(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            built = cases.build(Path(tmp) / "cases.html")
            self.assertEqual(built["scenarios"], list(cases.CASES))
            page = (Path(tmp) / "cases.html").read_text(encoding="utf-8")
            held = json.loads(demo.DATA.search(page).group(1))
            self.assertEqual([(item["id"], item["title"]) for item in held["scenarios"]], [(name, title) for name, (title, _, _) in cases.CASES.items()])
            # Each case says in both languages what it is, and that nobody recorded it.
            self.assertEqual(set(cases.CHINESE), set(cases.CASES))
            for item in held["scenarios"]:
                self.assertTrue(item["note"].endswith(cases.HAND) and item["note_zh"].endswith(cases.HAND_ZH) and item["title_zh"], item["id"])
            self.assertEqual(held["catalog"], json.loads(json.dumps(run_flow.catalog())))
            frames = json.loads(gzip.decompress(base64.b64decode(held["scenarios"][2]["data"])))
            self.assertEqual(len(frames["frames"]), len(cases.moments("pair")))
            self.assertTrue(frames["graphs"])
            # It is refreshed like the page of real runs, by the same command.
            self.assertFalse(demo.refresh(Path(tmp) / "cases.html", check=True)["changed"])
            # And it says what it is, under a title of its own.
            self.assertIn("<title>nanolize run page · pair and parallel, on and off</title>", page)
            self.assertNotIn(demo.TITLE, page.split("<script>")[0])

    def test_the_committed_page_shows_the_run_page_that_ships(self):
        committed = ROOT / "docs" / "run-page-cases.html"
        if not committed.exists():
            self.skipTest("docs/run-page-cases.html is not built (python scripts/run_page_cases.py build)")
        self.assertFalse(demo.refresh(committed, check=True)["changed"],
                         "run python scripts/run_page_demo.py refresh docs/run-page-cases.html after changing an asset of the run page")


if __name__ == "__main__":
    unittest.main()
